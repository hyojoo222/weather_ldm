import numpy as np
import os
from collections import defaultdict
from tqdm import trange

target_dir = '/home/nfs03/panmz/result_10var/ensemble'
target_time = '24h'
tar_typhoons = ['MAWAR','GUCHOL','TALIM','DOKSURI:DORA','KHANUN','SAOLA','HAIKUI','YUN-YEUNG','KOINU']

typhoon2res = defaultdict(list)
for seed in trange(50):
    path = os.path.join(target_dir, f'stft-ft-16-10_dit-S_vit-S_{target_time}_100s_seed={seed}')
    for typ in tar_typhoons:
        npy_path = os.path.join(path, typ, 'single_model_pred.npy')
        typhoon2res[typ].append(np.load(npy_path))

for typ in typhoon2res:
    saved_path = os.path.join(target_dir, f'stft-ft-16-10_dit-S_vit-S_{target_time}_100s_merged_50', typ)
    os.makedirs(saved_path, exist_ok=True)

    merged_res = np.mean(
        np.stack(typhoon2res[typ], axis=0),
        axis=0
    )
    np.save(os.path.join(saved_path, 'single_model_pred.npy'), merged_res)

