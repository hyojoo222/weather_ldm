import torch
import argparse
import numpy as np
import matplotlib
matplotlib.use('agg')
import matplotlib.pyplot as plt
import os
from functools import partial

from models.latent_diffusion import sampling
from scripts import train_diffusion_wo_autoenc
from scripts import train_autoencoder
from utils import set_seed

def test_5var(ldm,
              vae,
              mslp_path:str,
              u10_path:str,
              v10_path:str,
              u850_path: str,
              v850_path: str,
              u500_path: str,
              v500_path: str,
              u200_path: str,
              v200_path: str,
              temp_path: str,
              save_dir:str,
              sample_iters:int,
              next_point:int=1,
              ):
    if not os.path.exists(f'{save_dir}/single_model_pred.npy'):
        os.makedirs(save_dir, exist_ok=True)

        fc = sampling.Forecast(diffusion_model=ldm, vae_model=vae)

        all_vars = ['mslp', 'u10', 'v10',
                    'u850', 'v850',
                    'u500', 'v500',
                    'u200', 'v200', 'temp']
        mslp_full = np.load(mslp_path)
        u10_full = np.load(u10_path)
        v10_full = np.load(v10_path)
        u850_full = np.load(u850_path)
        v850_full = np.load(v850_path)
        u500_full = np.load(u500_path)
        v500_full = np.load(v500_path)
        u200_full = np.load(u200_path)
        v200_full = np.load(v200_path)
        temp_full = np.load(temp_path)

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
        assert len(dataset_info) == len(all_vars)

        org_dataset = np.stack([data[0] for data in dataset_info], axis=1) # (num, C, h, w)
        norm_dataset = np.stack([(data[0] - data[1]) / data[2]
                                 for data in dataset_info], axis=1)
        enc_dataset = vae.encode(torch.from_numpy(norm_dataset).cuda()).mode()  # (num, C', h', w')

        rmses = []
        all_preds = []
        for begin_idx in range(0, len(enc_dataset) - next_point):
            past_points = enc_dataset[begin_idx: begin_idx + 1]  # (1, C', W', H')
            cur_point = org_dataset[begin_idx + next_point]  # (C, W, H)

            with torch.no_grad():
                cur_pred = fc(past_points.cuda(), num_diffusion_iters=sample_iters) # (batch_size, C, H', W')
                cur_pred = cur_pred.squeeze(0).cpu().numpy()  # (C, h, w)
                for c in range(len(dataset_info)):
                    cur_pred[c] = cur_pred[c] * dataset_info[c][2] + dataset_info[c][1]

                all_preds.append(cur_pred)
                rmse = np.sqrt(np.mean((cur_point - cur_pred) ** 2))
                rmses.append(rmse)

                # draw !
                '''
                for c, name in enumerate(all_vars):
                    min_val = np.min(org_dataset[:,c])
                    max_val = np.max(org_dataset[:,c])

                    plt.subplot(1, 2, 1)
                    plt.imshow(cur_point[c], cmap='jet', vmin=min_val, vmax=max_val)
                    plt.colorbar()

                    plt.subplot(1, 2, 2)
                    plt.imshow(cur_pred[c], cmap='jet', vmin=min_val, vmax=max_val)
                    plt.colorbar()

                    plt.savefig(f'{save_dir}/{name}_{begin_idx + next_point}.jpg')
                    plt.clf()
                '''

        print(rmses)
        all_preds = np.stack(all_preds, axis=0)
        np.save(f'{save_dir}/single_model_pred.npy', all_preds)

def test_5var_ensemble(ldm,
              vae,
              mslp_path:str,
              u10_path:str,
              v10_path:str,
              u850_path: str,
              v850_path: str,
              u500_path: str,
              v500_path: str,
              u200_path: str,
              v200_path: str,
              temp_path: str,
              save_dir:str,
              next_point:int=1,
              num_ensembles:int=4):
    if not os.path.exists(f'{save_dir}/single_model_pred.npy'):
        os.makedirs(save_dir, exist_ok=True)

        fc = sampling.Forecast(diffusion_model=ldm, vae_model=vae)

        all_vars = ['mslp', 'u10', 'v10',
                    'u850', 'v850',
                    'u500', 'v500',
                    'u200', 'v200', 'temp']
        mslp_full = np.load(mslp_path)
        u10_full = np.load(u10_path)
        v10_full = np.load(v10_path)
        u850_full = np.load(u850_path)
        v850_full = np.load(v850_path)
        u500_full = np.load(u500_path)
        v500_full = np.load(v500_path)
        u200_full = np.load(u200_path)
        v200_full = np.load(v200_path)
        temp_full = np.load(temp_path)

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
        assert len(dataset_info) == len(all_vars)

        org_dataset = np.stack([data[0] for data in dataset_info], axis=1) # (num, C, h, w)
        norm_dataset = np.stack([(data[0] - data[1]) / data[2]
                                 for data in dataset_info], axis=1)
        enc_dataset = vae.encode(torch.from_numpy(norm_dataset).cuda()).mode()  # (num, C', h', w')

        rmses = []
        all_preds = []
        for begin_idx in range(0, len(enc_dataset) - next_point):
            past_points = enc_dataset[begin_idx: begin_idx + 1]  # (1, C', W', H')
            cur_point = org_dataset[begin_idx + next_point]  # (C, W, H)

            with torch.no_grad():
                cur_pred = []
                for seed in range(num_ensembles):
                    set_seed(seed)
                    cur_pred_tmp = fc(past_points.cuda(), num_diffusion_iters=100) # (batch_size, C, H', W')
                    cur_pred_tmp = cur_pred_tmp.squeeze(0).cpu().numpy()  # (C, h, w)
                    for c in range(len(dataset_info)):
                        cur_pred_tmp[c] = cur_pred_tmp[c] * dataset_info[c][2] + dataset_info[c][1]
                    cur_pred.append(cur_pred_tmp)
                cur_pred = np.mean(np.stack(cur_pred, axis=0), axis=0)

                all_preds.append(cur_pred)
                rmse = np.sqrt(np.mean((cur_point - cur_pred) ** 2))
                rmses.append(rmse)

                # draw !
                for c, name in enumerate(all_vars):
                    min_val = np.min(org_dataset[:,c])
                    max_val = np.max(org_dataset[:,c])

                    plt.subplot(1, 2, 1)
                    plt.imshow(cur_point[c], cmap='jet', vmin=min_val, vmax=max_val)
                    plt.colorbar()

                    plt.subplot(1, 2, 2)
                    plt.imshow(cur_pred[c], cmap='jet', vmin=min_val, vmax=max_val)
                    plt.colorbar()

                    plt.savefig(f'{save_dir}/{name}_{begin_idx + next_point}.jpg')
                    plt.clf()

        print(rmses)
        all_preds = np.stack(all_preds, axis=0)
        np.save(f'{save_dir}/single_model_pred.npy', all_preds)

def test_func(sub_dir: str,
              ldm,
              vae,
              root_dir,
              save_parent_dir,
              sample_iters,
              next_point): # sub_dir is a typhon name
    mslp_path = os.path.join(os.path.join(root_dir, sub_dir), f'{sub_dir}_msl.npy')
    u10_path = os.path.join(os.path.join(root_dir, sub_dir), f'{sub_dir}_u10.npy')
    v10_path = os.path.join(os.path.join(root_dir, sub_dir), f'{sub_dir}_v10.npy')
    u850_path = os.path.join(os.path.join(root_dir, sub_dir), f'{sub_dir}_u850.npy')
    v850_path = os.path.join(os.path.join(root_dir, sub_dir), f'{sub_dir}_v850.npy')
    u500_path = os.path.join(os.path.join(root_dir, sub_dir), f'{sub_dir}_u500.npy')
    v500_path = os.path.join(os.path.join(root_dir, sub_dir), f'{sub_dir}_v500.npy')
    u200_path = os.path.join(os.path.join(root_dir, sub_dir), f'{sub_dir}_u200.npy')
    v200_path = os.path.join(os.path.join(root_dir, sub_dir), f'{sub_dir}_v200.npy')
    temp_path = os.path.join(os.path.join(root_dir, sub_dir), f'{sub_dir}_t500.npy')

    save_dir = os.path.join(save_parent_dir, sub_dir)
    test_5var(ldm=ldm,
              vae=vae,
              mslp_path=mslp_path,
              u10_path=u10_path,
              v10_path=v10_path,
              u850_path=u850_path,
              v850_path=v850_path,
              u500_path=u500_path,
              v500_path=v500_path,
              u200_path=u200_path,
              v200_path=v200_path,
              temp_path=temp_path,
              save_dir=save_dir,
              sample_iters=sample_iters,
              next_point=next_point)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--vae-type', type=str, default='stftVAE-XXX')
    parser.add_argument('--vae-ckpt', type=str,
                        default='/home/nfs04/panmz/weather_ckpt_10var_1h-data/stftVAE-d=10-downsample=8-ft-epoch=93-val_loss=-121.5574.ckpt')

    parser.add_argument('--use-dit', action='store_true')
    parser.add_argument('--ldm-ckpt', type=str, required=True)
    parser.add_argument('--sample-iters', type=int, default=100)
    parser.add_argument('--next-point', type=int, required=True, choices=[1,2,3,4])
    parser.add_argument('--save-root', type=str, default='/home/nfs03/panmz/result_10var/ensemble/')
    parser.add_argument('--save-dir', type=str, required=True)
    args = parser.parse_args()

    vae, _ = train_autoencoder.setup_model(z_channels=10, in_channels=10, save_prefix=args.vae_type)
    vae.load_state_dict(torch.load(args.vae_ckpt, map_location='cpu')['state_dict'])
    print(f'load vae: {args.vae_ckpt}', flush=True)

    ldm, _ = train_diffusion_wo_autoenc.setup_model(
        model_dir='./',
        channels=10,
        use_dit=args.use_dit
    )
    ldm.load_state_dict(torch.load(args.ldm_ckpt, map_location='cpu')['state_dict'])
    print(f'load ldm: {args.ldm_ckpt}', flush=True)

    root_dir = '/home/nlper_data/panmz/typhoon_variables/TC_2023/'
    # typhon_sub_dirs = sorted(os.listdir(root_dir))
    typhon_sub_dirs = ['MAWAR', 'GUCHOL', 'TALIM', 'DOKSURI:DORA', 'KHANUN', 'SAOLA', 'HAIKUI', 'YUN-YEUNG', 'KOINU']

    for seed in [42]:
        set_seed(seed)
        print(f'========= seed: {seed} ==========', flush=True)
        partial_func = partial(
            test_func,
            ldm=ldm,
            vae=vae,
            root_dir=root_dir,
            sample_iters=args.sample_iters,
            next_point=args.next_point,
            save_parent_dir=os.path.join(args.save_root, f'{args.save_dir}_seed={seed}')
        )  # stft-ft-16-10_dit-S_vit-S_24h_100s

        for sub_dir in typhon_sub_dirs:
            partial_func(sub_dir)

if __name__ == '__main__':
    main()