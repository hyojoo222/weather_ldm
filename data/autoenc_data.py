import pytorch_lightning as pl
import torch
from torch.utils.data import DataLoader, Dataset, random_split
import numpy as np

class AutoencDataset(Dataset):
    def __init__(self, data_full, location_weights=None):
        self.data_full = data_full
        print(f'data_full size is {self.data_full.shape}')
        self.location_weights = location_weights

    def __len__(self):
        return len(self.data_full)

    def __getitem__(self, idx):
        if self.location_weights is None:
            return self.data_full[idx], self.data_full[idx]
        else:
            return self.data_full[idx], self.data_full[idx], self.location_weights[idx]


class AutoencDatasetOnDisk(Dataset):
    def __init__(self, data_info, tc_labels=None):
        self.data_info = data_info

        if tc_labels is not None:
            self.tc_labels = tc_labels
            assert len(tc_labels) == len(data_info[0][0]), f'tc_labels: {len(tc_labels)}, data: {len(data_info[0][0])}'
            self.tc_idxes = np.where(tc_labels == 1)[0]

    def __len__(self):
        if hasattr(self, 'tc_idxes'):
            return len(self.tc_idxes)
        else:
            return len(self.data_info[0][0])

    def __getitem__(self, idx):
        if hasattr(self, 'tc_idxes'):
            assert hasattr(self, 'tc_labels')
            idx = self.tc_idxes[idx]

        all_vars = []
        for (arrs, mean, std) in self.data_info:
            arr = torch.from_numpy(arrs[idx]) # (H, W)
            arr = (arr - mean) / std
            all_vars.append(arr)
        all_vars = torch.stack(all_vars, dim=0) # (C, H, W)
        return all_vars, all_vars


class AutoencDataModule(pl.LightningDataModule):

    def __init__(self,
                 mslp_path,
                 u10_path,
                 v10_path,
                 u850_path,
                 v850_path,
                 u500_path,
                 v500_path,
                 u200_path,
                 v200_path,
                 temp_path,
                 tc_label_path=None,
                 tc_location_path: str = None,
                 batch_size: int = 64,
                 num_workers: int = 4):
        super().__init__()
        self.mslp_path = mslp_path
        self.u10_path = u10_path
        self.v10_path = v10_path
        self.u850_path = u850_path
        self.v850_path = v850_path
        self.u500_path = u500_path
        self.v500_path = v500_path
        self.u200_path = u200_path
        self.v200_path = v200_path
        self.temp_path = temp_path

        self.tc_label_path = tc_label_path
        self.tc_location_path = tc_location_path
        self.batch_size = batch_size
        self.num_workers = num_workers

    @staticmethod
    def normalize_data(data_full):
        '''
        :param data_full: numpy array (num, channel, height, width)
        :return:
        '''
        assert len(data_full.shape) == 4, f'bad data hape: {data_full.shape}'
        means, stds = (), ()
        for c in range(data_full.shape[1]):
            data_channel = data_full[:, c]
            mean = np.mean(data_channel)
            std = np.std(data_channel)
            data_full[:, c] = (data_full[:, c] - mean) / std

            means += (mean,)
            stds += (std,)

        return means, stds

    def setup(self, stage=None):
        mslp_full = np.load(self.mslp_path, mmap_mode='c')
        u10_full = np.load(self.u10_path, mmap_mode='c')
        v10_full = np.load(self.v10_path, mmap_mode='c')
        u850_full = np.load(self.u850_path, mmap_mode='c')
        v850_full = np.load(self.v850_path, mmap_mode='c') # do not load to memory
        u500_full = np.load(self.u500_path, mmap_mode='c')
        v500_full = np.load(self.v500_path, mmap_mode='c')
        u200_full = np.load(self.u200_path, mmap_mode='c')
        v200_full = np.load(self.v200_path, mmap_mode='c')
        temp_full = np.load(self.temp_path, mmap_mode='c')

        assert len(mslp_full) == len(u10_full), f'len mslp is {len(mslp_full)}, but len u10 is {len(u10_full)}'
        assert len(mslp_full) == len(u850_full), f'len mslp is {len(mslp_full)}, but len u850 is {len(u850_full)}'
        assert len(mslp_full) == len(u500_full), f'len mslp is {len(mslp_full)}, but len u500 is {len(u500_full)}'
        assert len(mslp_full) == len(u200_full), f'len mslp is {len(mslp_full)}, but len u200 is {len(u200_full)}'
        assert len(mslp_full) == len(temp_full), f'len mslp is {len(mslp_full)}, but len temp is {len(temp_full)}'

        '''
        data_full = np.stack([mslp_full, u10_full, v10_full, u850_full, v850_full], axis=1) # (num, c, h, w)

        if self.tc_label_path is not None:
            with open(self.tc_label_path, 'r', encoding='utf-8') as f:
                labels = np.array([int(l.strip()) for l in f.readlines()])
                print(f'tc ratio: {np.mean(labels)}', flush=True)
                assert len(labels) == len(data_full)
                data_full = data_full[labels == 1]

        data_means, data_stds = self.normalize_data(data_full)
        print(f'mean: {data_means}, stds: {data_stds}')

        dataset_full = AutoencDataset(data_full, location_weights=self.loc_weight)
        '''

        tc_labels = None
        if self.tc_label_path is not None:
            with open(self.tc_label_path, 'r', encoding='utf-8') as f:
                tc_labels = np.array([int(l.strip()) for l in f.readlines()])
                print(f'tc ratio: {np.mean(tc_labels)}', flush=True)
                assert len(tc_labels) == len(mslp_full)

        dataset_info = [(mslp_full, 101409.8203125, 682.011962890625),
                        (u10_full, -1.4656656980514526, 4.465822696685791),
                        (v10_full, -0.7085483074188232, 4.392946720123291),
                        (u850_full, 0.05784905329346657, 6.779245853424072),
                        (v850_full, 0.2412830889225006, 5.234875202178955),
                        (u500_full, 8.469968795776367, 13.316180229187012),
                        (v500_full, 0.7788823246955872, 6.145995616912842),
                        (u200_full, 19.247886657714844, 26.166500091552734),
                        (v200_full, 1.3144831657409668, 10.538509368896484),
                        (temp_full, 265.612060546875, 6.668544769287109)]
        for (arrs, mean, std) in dataset_info:
            print(f'{arrs.shape}: {mean}±{std}')
        dataset_full = AutoencDatasetOnDisk(dataset_info, tc_labels)
        print(f'len dataset is {len(dataset_full)}')

        num_train = int(len(dataset_full) * 0.8)
        num_val = len(dataset_full) - num_train
        self.dataset_train, self.dataset_val = \
            random_split(dataset_full, [num_train,num_val],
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
