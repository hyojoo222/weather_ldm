
import numpy as np
import matplotlib.pyplot as plt

stft_data = np.load('/home/nfs04/panmz/vae_result/stftvae-downsample=8-10-res/HAIKUI/reconstruction_mae=7.579054355621338.npz')
ft_sftf_data = np.load('/home/nfs04/panmz/vae_result/stftvae-ft-downsample=8-10-res/HAIKUI/reconstruction_mae=5.496400833129883.npz')
vae_data = np.load('/home/nfs04/panmz/vae_result/vae-downsample=8-10-res/HAIKUI/reconstruction_mae=4.228229522705078.npz')

real = stft_data['real']
stft = stft_data['recon']
ft_stft = ft_sftf_data['recon']
vae = vae_data['recon']

for i in range(len(real)):
    real_mslp = real[i, 0]
    stft_mslp = stft[i, 0]
    ft_stft_mslp = ft_stft[i, 0]
    vae_mslp = vae[i, 0]

    max_val = np.max(real_mslp)
    min_val = np.min(real_mslp)

    plt.subplot(1, 4, 1)
    plt.imshow(real_mslp, cmap='jet', vmin=min_val, vmax=max_val)
    # 生成刻度的列表(可以根据需要调整刻度间隔)
    x_ticks = np.arange(0,128,16)
    y_ticks = np.arange(0,128,16)
    x_labels = [f'{x_tick * 0.25 + 110:.2f}°' for x_tick in x_ticks]
    y_labels = [f'{39.75 - y_tick * 0.25:.2f}' for y_tick in y_ticks]
    plt.xticks(x_ticks, x_labels, rotation=45, fontsize=5)  # 设置X轴刻度和标签
    plt.yticks(y_ticks, y_labels, fontsize=5)

    plt.subplot(1, 4, 2)
    plt.imshow(vae_mslp, cmap='jet', vmin=min_val, vmax=max_val)
    x_ticks = np.arange(0,128,16)
    x_labels = [f'{x_tick * 0.25 + 110:.2f}°' for x_tick in x_ticks]
    plt.xticks(x_ticks, x_labels, rotation=45, fontsize=5)  # 设置X轴刻度和标签
    plt.yticks([])

    plt.subplot(1, 4, 3)
    plt.imshow(stft_mslp, cmap='jet', vmin=min_val, vmax=max_val)
    x_ticks = np.arange(0,128,16)
    x_labels = [f'{x_tick * 0.25 + 110:.2f}°' for x_tick in x_ticks]
    plt.xticks(x_ticks, x_labels, rotation=45, fontsize=5)  # 设置X轴刻度和标签
    plt.yticks([])

    plt.subplot(1, 4, 4)
    plt.imshow(ft_stft_mslp, cmap='jet', vmin=min_val, vmax=max_val)
    x_ticks = np.arange(0,128,16)
    x_labels = [f'{x_tick * 0.25 + 110:.2f}°' for x_tick in x_ticks]
    plt.xticks(x_ticks, x_labels, rotation=45, fontsize=5)  # 设置X轴刻度和标签
    plt.yticks([])

    plt.savefig(f'../vae_result/HAIKUI_mslp_{i}.png', bbox_inches='tight', dpi=900)
    plt.savefig(f'../vae_result/HAIKUI_mslp_{i}.svg', bbox_inches='tight', dpi=900)
    plt.clf()