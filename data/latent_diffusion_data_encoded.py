# direct load encoded image data from .h5 file

import pytorch_lightning as pl
import h5py
import torch
from torch.utils.data import DataLoader, Dataset, random_split
import numpy as np

class LDMDatasetH5py(Dataset):
    def __init__(self,
                 data_dict,
                 tc_labels=None,
                 next_point=6):
        self.data_dict = data_dict # {'0': arr, '1': arr: ...}
        self.next_point = next_point
        print(f'next point is {next_point}!')

        if tc_labels is not None:
            self.tc_labels = tc_labels # array
            assert len(tc_labels) == len(self.data_dict), f'tc_labels: {len(tc_labels)}, data: {len(data_info[0][0])}'

            cnt = 0
            self.datasetIdx_2_originIdx = {}
            for i in range(len(tc_labels)):
                if tc_labels[i] == 1 and \
                        i+next_point < len(tc_labels) and \
                        tc_labels[i + next_point] == 1:
                   self.datasetIdx_2_originIdx[cnt] = i
                   cnt += 1
            print(f'New dataset size is {cnt}')
    def __len__(self):
        if hasattr(self, 'datasetIdx_2_originIdx'):
            return len(self.datasetIdx_2_originIdx)
        else:
            return len(self.data_dict) - self.next_point

    def __getitem__(self, idx):
        if hasattr(self, 'datasetIdx_2_originIdx'):
            assert hasattr(self, 'tc_labels')
            idx = self.datasetIdx_2_originIdx[idx]

        return self.data_dict[str(idx)], self.data_dict[str(idx + self.next_point)]

class LDMH5pyDataModule(pl.LightningDataModule):
    def __init__(self,
                 h5py_path,
                 tc_label_path=None,
                 batch_size: int = 64,
                 num_workers: int = 4,
                 next_point: int = 1):
        super().__init__()
        self.h5py_path = h5py_path
        self.tc_label_path = tc_label_path
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.next_point = next_point

    def setup(self, stage=None):
        data_dict = {}
        with h5py.File(self.h5py_path, 'r') as h5f:
            for key in h5f.keys():
                data_dict[key] = np.array(h5f[key], dtype=np.float32)

        tc_labels = None
        if self.tc_label_path is not None:
            with open(self.tc_label_path, 'r', encoding='utf-8') as f:
                tc_labels = np.array([int(l.strip()) for l in f.readlines()])
                print(f'tc ratio: {np.mean(tc_labels)}', flush=True)
                assert len(tc_labels) == len(data_dict)

        dataset_full = LDMDatasetH5py(data_dict, tc_labels=tc_labels, next_point=self.next_point)
        print(f'dataset len: {len(dataset_full)}', flush=True)

        num_train = int(len(dataset_full) * 0.8)
        num_val = len(dataset_full) - num_train
        self.dataset_train, self.dataset_val = \
            random_split(dataset_full, [num_train, num_val],
                         generator=torch.Generator().manual_seed(42))

    def train_dataloader(self):
        return DataLoader(self.dataset_train,
                          batch_size=self.batch_size,
                          num_workers=self.num_workers,
                          shuffle=True,
                          pin_memory=True)

    def val_dataloader(self):
        return DataLoader(self.dataset_val,
                          batch_size=self.batch_size,
                          num_workers=self.num_workers,
                          shuffle=False,
                          pin_memory=True)