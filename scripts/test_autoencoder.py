import os

import h5py
from data import autoenc_data
from scripts.train_autoencoder import setup_model
from utils import set_seed

import copy
import matplotlib
matplotlib.use('agg')
import matplotlib.pyplot as plt
from tqdm import trange

import numpy as np
import torch

# means: (101324.305,), stds: (725.5125,)
def compute_pred():
    checkpoint = torch.load('/home/nfs03/panmz/weather_ckpts/vae1_mixsample-epoch=15-val_rec_loss=0.1368.ckpt',
                            map_location='cpu')['state_dict']

    (model, _) = setup_model()
    model.load_state_dict(checkpoint)
    model.eval()
    model.cuda()

    data_full = np.load('/home/nlper_data/panmz/mslp_pangu2023/mslp2023_128.npy')  # (num, h, w)
    data_full_cp = copy.deepcopy(data_full)
    data_full_cp = data_full_cp[:, None, :, :]  # (num, 1, h, w)
    mean, std = autoenc_data.AutoencDataModule.normalize_data(data_full_cp)
    print(f'mean: {mean}, stds: {std}')
    data_full_cp = torch.tensor(data_full_cp).cuda()

    with torch.no_grad():
        reconstruction, _ = model(data_full_cp)

    reconstruction_loss = (data_full_cp - reconstruction).abs().mean(dim=[1,2,3])
    print(reconstruction_loss)

    real_construct = reconstruction.squeeze(1).cpu().numpy() * std + mean
    visualize_result(data_full, real_construct)


def visualize_result(real, pred):
    min_val = min(np.min(real), np.min(pred))
    max_val = max(np.max(real), np.max(pred))

    save_dir = './tmp'
    os.makedirs(save_dir, exist_ok=True)

    for i in range(len(real)):
        plt.subplot(1, 2, 1)
        plt.imshow(real[i], cmap='jet', vmin=min_val, vmax=max_val)
        plt.colorbar()

        plt.subplot(1, 2, 2)
        plt.imshow(pred[i], cmap='jet', vmin=min_val, vmax=max_val)
        plt.colorbar()
        plt.savefig(os.path.join(save_dir, f'{i}.jpg'))
        plt.clf()

# test the reconstruction ability of vae 10var
def test_directly_10var(autoenc_ckpt,
                        vae_type: str,
                        mslp_path: str,
                        u10_path: str,
                        v10_path: str,
                        u850_path: str,
                        v850_path: str,
                        u500_path: str,
                        v500_path: str,
                        u200_path: str,
                        v200_path: str,
                        temp_path: str,
                        save_dir:str):
    os.makedirs(save_dir, exist_ok=True)
    checkpoint = torch.load(autoenc_ckpt, map_location='cpu')['state_dict']

    (model, _) = setup_model(in_channels=10, z_channels=10, save_prefix=vae_type)
    model.load_state_dict(checkpoint)
    model.eval()
    model.cuda()

    mslp_full = np.load(mslp_path, mmap_mode='c')
    u10_full = np.load(u10_path, mmap_mode='c')
    v10_full = np.load(v10_path, mmap_mode='c')
    u850_full = np.load(u850_path, mmap_mode='c')
    v850_full = np.load(v850_path, mmap_mode='c')  # do not load to memory
    u500_full = np.load(u500_path, mmap_mode='c')
    v500_full = np.load(v500_path, mmap_mode='c')
    u200_full = np.load(u200_path, mmap_mode='c')
    v200_full = np.load(v200_path, mmap_mode='c')
    temp_full = np.load(temp_path, mmap_mode='c')

    data_full = np.stack([mslp_full, u10_full, v10_full, u850_full, v850_full,
                          u500_full, v500_full, u200_full, v200_full, temp_full], axis=1)  # (num, 10, h, w)
    data_full_cp = copy.deepcopy(data_full)

    # mean, std = autoenc_data.AutoencDataModule.normalize_data(data_full) # bad choice
    mean, std = (101409.8203125,
                 -1.4656656980514526,
                 -0.7085483074188232,
                 0.05784905329346657,
                 0.2412830889225006,
                 8.469968795776367,
                 0.7788823246955872,
                 19.247886657714844,
                 1.3144831657409668,
                 265.612060546875), \
        (682.011962890625,
         4.465822696685791,
         4.392946720123291,
         6.779245853424072,
         5.234875202178955,
         13.316180229187012,
         6.145995616912842,
         26.166500091552734,
         10.538509368896484,
         6.668544769287109)
    for i in range(10):
        data_full[:, i] = (data_full[:, i] - mean[i]) / std[i]
    data_full = torch.tensor(data_full).cuda() # (num, 10, h, w)

    reconstruct = []
    for idx in range(len(data_full)):
        cur_data = data_full[idx:idx+1]
        with torch.no_grad():
            recon, _ = model(cur_data) ## (1, 5, h, w)
            reconstruct.append(recon)
    reconstruct = torch.concat(reconstruct, dim=0).cpu().numpy() # (N, 5, H, W)

    for i, name in enumerate(['mslp', 'u10', 'v10', 'u850', 'v850',
                              'u500', 'v500', 'u200', 'v200', 'temp']):# draw variables one by one
        reconstruct[:, i] = reconstruct[:, i] * std[i] + mean[i]
    reconstruction_loss = np.mean(np.abs(reconstruct - data_full_cp))
    np.savez(f'{save_dir}/reconstruction_mae={reconstruction_loss}.npz', recon=reconstruct, real=data_full_cp)

def sample_latent_space_5var(autoenc_ckpt,
                       mslp_path:str,
                       u10_path:str,
                       v10_path:str,
                       u850_path: str,
                       v850_path: str):
    mslp_full = np.load(mslp_path)
    u10_full = np.load(u10_path)
    v10_full = np.load(v10_path)
    u850_full = np.load(u850_path)
    v850_full = np.load(v850_path)

    min_mslp, max_mslp = np.min(mslp_full), np.max(mslp_full)
    min_u10, max_u10 = np.min(u10_full), np.max(u10_full)
    min_v10, max_v10 = np.min(v10_full), np.max(v10_full)
    min_u850, max_u850 = np.min(u850_full), np.max(u850_full)
    min_v850, max_v850 = np.min(v850_full), np.max(v850_full)

    data_full = np.stack([mslp_full, u10_full, v10_full, u850_full, v850_full], axis=1)  # (num, 3, h, w)
    mean, std = autoenc_data.AutoencDataModule.normalize_data(data_full)
    print(f'mean: {mean}, stds: {std}')

    checkpoint = torch.load(autoenc_ckpt, map_location='cpu')['state_dict']
    (model, _) = setup_model()
    model.load_state_dict(checkpoint)
    model.eval()
    model.cuda()

    latent = torch.randn((4, 1, 8, 8), device='cuda', requires_grad=False)
    reconstruct = model.decode(latent).detach().cpu().numpy() # (b,5,128,128)
    save_dir = './tmp_sample'
    os.makedirs(save_dir, exist_ok=True)
    for i in range(5):
        reconstruct_var = reconstruct[:, i] * std[i] + mean[i]
        if i == 0:
            name = 'mslp'
            min_val, max_val = min_mslp, max_mslp
        elif i == 1:
            name = 'u10'
            min_val, max_val = min_u10, max_u10
        elif i == 2:
            name = 'v10'
            min_val, max_val = min_v10, max_v10
        elif i == 3:
            name = 'u850'
            min_val, max_val = min_u850, max_u850
        else:
            name = 'v850'
            min_val, max_val = min_v850, max_v850

        for j, rec in enumerate(reconstruct_var):
            plt.imshow(rec, cmap='jet', vmin=min_val, vmax=max_val)
            plt.colorbar()
            plt.savefig(os.path.join(save_dir, f'{name}_{j}.jpg'))
            plt.clf()

def main():
    set_seed()
    root_dir = '/home/nlper_data/panmz/typhoon_variables/TC_2023/'
    tar_typhoons = ['MAWAR','GUCHOL','TALIM','DOKSURI:DORA','KHANUN','SAOLA','HAIKUI','YUN-YEUNG','KOINU']
    for i, sub_dir in enumerate(tar_typhoons):
        print(f'==================== {sub_dir} =============================')
        data_dir = os.path.join(root_dir, sub_dir)
        test_directly_10var(autoenc_ckpt='/home/nfs04/panmz/weather_ckpt_10var_1h-data/stftVAE-d=10-downsample=8-ft-epoch=93-val_loss=-121.5574.ckpt',
                           vae_type='stftVAE-xxx',
                           mslp_path=os.path.join(data_dir, f'{sub_dir}_msl.npy'),
                           u10_path=os.path.join(data_dir, f'{sub_dir}_u10.npy'),
                           v10_path=os.path.join(data_dir, f'{sub_dir}_v10.npy'),
                           u850_path=os.path.join(data_dir, f'{sub_dir}_u850.npy'),
                           v850_path=os.path.join(data_dir, f'{sub_dir}_v850.npy'),
                            u500_path=os.path.join(data_dir, f'{sub_dir}_u500.npy'),
                            v500_path=os.path.join(data_dir, f'{sub_dir}_v500.npy'),
                            u200_path=os.path.join(data_dir, f'{sub_dir}_u200.npy'),
                            v200_path=os.path.join(data_dir, f'{sub_dir}_v200.npy'),
                            temp_path=os.path.join(data_dir, f'{sub_dir}_t500.npy'),
                           save_dir=f'/home/nfs04/panmz/vae_result/stftvae-ft-downsample=8-10-res/{sub_dir}')


# pre-compute the latent reps of the training data by vae.encode
def encode_10vars(ckpt_path: str):
    print('building autoencoder ...')
    (autoenc, _) = setup_model(z_channels=10, in_channels=10, save_prefix='VAE-XXX')
    autoenc_ckpt = torch.load(ckpt_path, map_location='cpu')['state_dict']
    autoenc.load_state_dict(autoenc_ckpt)
    autoenc = autoenc.cuda()
    torch.set_grad_enabled(False)

    # all vars data
    mslp_path = '/home/nlper_data/panmz/download_variable_1h_final/merged_variables/mslp_19792022_1h_128.npy'
    u10_path = '/home/nlper_data/panmz/download_variable_1h_final/merged_variables/10m_u_component_of_wind_19792022_1h_128.npy'
    v10_path = '/home/nlper_data/panmz/download_variable_1h_final/merged_variables/10m_v_component_of_wind_19792022_1h_128.npy'
    u850_path = '/home/nlper_data/panmz/download_variable_1h_final/merged_variables/u_component_of_wind_19792022_1h_128.npy'
    v850_path = '/home/nlper_data/panmz/download_variable_1h_final/merged_variables/v_component_of_wind_19792022_1h_128.npy'
    u500_path = '/home/nlper_data/panmz/download_variable_1h_final/merged_variables/u_component_of_wind_500hPa_19792022_1h_128.npy'
    v500_path = '/home/nlper_data/panmz/download_variable_1h_final/merged_variables/v_component_of_wind_500hPa_19792022_1h_128.npy'
    u200_path = '/home/nlper_data/panmz/download_variable_1h_final/merged_variables/u_component_of_wind_200hPa_19792022_1h_128.npy'
    v200_path = '/home/nlper_data/panmz/download_variable_1h_final/merged_variables/v_component_of_wind_200hPa_19792022_1h_128.npy'
    temp_path = '/home/nlper_data/panmz/download_variable_1h_final/merged_variables/temperature_500hPa_19792022_1h_128.npy'

    mslp_full = np.load(mslp_path, mmap_mode='c')
    u10_full = np.load(u10_path, mmap_mode='c')
    v10_full = np.load(v10_path, mmap_mode='c')
    u850_full = np.load(u850_path, mmap_mode='c')
    v850_full = np.load(v850_path, mmap_mode='c')  # do not load to memory
    u500_full = np.load(u500_path, mmap_mode='c')
    v500_full = np.load(v500_path, mmap_mode='c')
    u200_full = np.load(u200_path, mmap_mode='c')
    v200_full = np.load(v200_path, mmap_mode='c')
    temp_full = np.load(temp_path, mmap_mode='c')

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

    BS=32
    with h5py.File('/home/nfs03/panmz/result_10var/org-vae_enc-repr.h5', 'w') as h5f:
        for idx in trange(0, len(mslp_full), BS):
            all_vars = []
            for (arrs, mean, std) in dataset_info:
                arr = torch.from_numpy(arrs[idx:idx+BS]) # (BS, H, W)
                arr = (arr - mean) / std
                all_vars.append(arr)

            all_vars = torch.stack(all_vars, dim=1).cuda()  # (BS, C, H, W)
            enc_repr = autoenc.encode(all_vars).mode().cpu().numpy() # (BS, C, H', W')
            if idx == 0:
                print(f'enc_repr: {enc_repr.shape}', flush=True)

            for i in range(len(enc_repr)):
                h5f.create_dataset(str(idx + i), data=enc_repr[i]) # (C, H', W')

# load pre-computed latent reps and visualize it
def draw_latent():
    with h5py.File('/home/nfs04/panmz/result_10var/stft-ft_enc-repr.h5', 'r') as h5f:
        for key in ['0', '6']:
            var = np.array(h5f[key], dtype=np.float32)

            noise = np.random.randn(*var.shape)
            noise_var = var + noise
            for c in range(var.shape[0]):
                var_c = noise_var[c]
                plt.imshow(var_c, cmap='jet')
                plt.xticks([])
                plt.yticks([])
                plt.tight_layout()
                plt.savefig(f'noise_var_{key}_channel_{c}.pdf', bbox_inches='tight', pad_inches=0)
                plt.savefig(f'noise_var_{key}_channel_{c}.png', bbox_inches='tight', pad_inches=0)
                plt.clf()

# load pre-computed latent reps and decode it to original variables
@torch.no_grad()
def draw_reconstruct():
    vae_ckpt = '/home/nfs04/panmz/weather_ckpt_10var_1h-data/stftVAE-d=10-downsample=8-epoch=94-val_loss=-113.3689.ckpt'
    vae, _ = setup_model(z_channels=10, in_channels=10)
    vae.load_state_dict(torch.load(vae_ckpt, map_location='cpu')['state_dict'])
    vae = vae.cuda()

    all_vars = ['mslp', 'u10', 'v10',
                'u850', 'v850',
                'u500', 'v500',
                'u200', 'v200', 'temp']

    with h5py.File('/home/nfs04/panmz/result_10var/stft-ft_enc-repr.h5', 'r') as h5f:
        for key in ['0']:
            var = np.array(h5f[key], dtype=np.float32) # (10, 16, 16)
            var = torch.from_numpy(var).unsqueeze(0).cuda() # (1, 10, 16, 16)

            decode_var = vae.decode(var)[0].cpu().numpy()
            for c in range(decode_var.shape[0]):
                if c == 1:
                    plt.imshow(decode_var[c], cmap='jet',
                               vmin=np.min(decode_var[c, 10:, 10:]),
                               vmax=np.max(decode_var[c, 10:, 10:]))
                else:
                    plt.imshow(decode_var[c], cmap='jet')
                plt.xticks([])
                plt.yticks([])
                plt.tight_layout()
                plt.savefig(f'decode_var_{key}_{all_vars[c]}.pdf', bbox_inches='tight', pad_inches=0)
                plt.savefig(f'decode_var_{key}_{all_vars[c]}.png', bbox_inches='tight', pad_inches=0)
                plt.clf()

# draw training variables
def draw_origin():
    # all vars data
    mslp_path = '/home/nlper_data/panmz/download_variable_1h_final/merged_variables/mslp_19792022_1h_128.npy'
    u10_path = '/home/nlper_data/panmz/download_variable_1h_final/merged_variables/10m_u_component_of_wind_19792022_1h_128.npy'
    v10_path = '/home/nlper_data/panmz/download_variable_1h_final/merged_variables/10m_v_component_of_wind_19792022_1h_128.npy'
    u850_path = '/home/nlper_data/panmz/download_variable_1h_final/merged_variables/u_component_of_wind_19792022_1h_128.npy'
    v850_path = '/home/nlper_data/panmz/download_variable_1h_final/merged_variables/v_component_of_wind_19792022_1h_128.npy'
    u500_path = '/home/nlper_data/panmz/download_variable_1h_final/merged_variables/u_component_of_wind_500hPa_19792022_1h_128.npy'
    v500_path = '/home/nlper_data/panmz/download_variable_1h_final/merged_variables/v_component_of_wind_500hPa_19792022_1h_128.npy'
    u200_path = '/home/nlper_data/panmz/download_variable_1h_final/merged_variables/u_component_of_wind_200hPa_19792022_1h_128.npy'
    v200_path = '/home/nlper_data/panmz/download_variable_1h_final/merged_variables/v_component_of_wind_200hPa_19792022_1h_128.npy'
    temp_path = '/home/nlper_data/panmz/download_variable_1h_final/merged_variables/temperature_500hPa_19792022_1h_128.npy'

    mslp_full = np.load(mslp_path, mmap_mode='c')
    u10_full = np.load(u10_path, mmap_mode='c')
    v10_full = np.load(v10_path, mmap_mode='c')
    u850_full = np.load(u850_path, mmap_mode='c')
    v850_full = np.load(v850_path, mmap_mode='c')  # do not load to memory
    u500_full = np.load(u500_path, mmap_mode='c')
    v500_full = np.load(v500_path, mmap_mode='c')
    u200_full = np.load(u200_path, mmap_mode='c')
    v200_full = np.load(v200_path, mmap_mode='c')
    temp_full = np.load(temp_path, mmap_mode='c')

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

    all_vars = ['mslp', 'u10', 'v10',
                'u850', 'v850',
                'u500', 'v500',
                'u200', 'v200', 'temp']

    for i, name in enumerate(all_vars):
        for time in [0, 6]:
            var = dataset_info[i][0][time]
            plt.imshow(var, cmap='jet')
            plt.xticks([])
            plt.yticks([])
            plt.tight_layout()
            plt.savefig(f'var_{time}_{name}.pdf', bbox_inches='tight', pad_inches=0)
            plt.savefig(f'vae_{time}_{name}.jpg', bbox_inches='tight', pad_inches=0)
            plt.clf()


if __name__ == '__main__':
    # encode_10vars(ckpt_path='/home/nfs04/panmz/weather_ckpt_10var_1h-data/stftVAE-d=10-downsample=8-ft-epoch=93-val_loss=-121.5574.ckpt')
    # encode_10vars(ckpt_path='/home/nfs04/panmz/weather_ckpt_10var_1h-data/VAE-d=10-downsample=8-epoch=35-val_loss=0.1813.ckpt')
    # draw_latent()
    # draw_origin()
    main()