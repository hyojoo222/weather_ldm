# [基于潜空间扩散模型的台风路径与强度预报模型研究](https://jns.nju.edu.cn/CN/10.13232/j.cnki.jnju.2025.03.003#4)
## 代码架构
```
├── data
│   ├── autoenc_data.py                   # autoencoder训练的数据模块
│   └── latent_diffusion_data_encoded.py  # LDM训练的数据模块
├── draw.py
├── merge_ensemble_res.py
├── models
│   ├── autoencoder                       # VAE模型文件
│   │   ├── autoencoder.py                # 原始VAE模型
│   │   ├── encoder.py          
│   │   ├── stft_vae.py                   # 改进VAE模型
│   │   └── training.py
│   ├── blocks                            # 各种模型所需的基本模块
│   │   ├── afno.py
│   │   ├── attention.py
│   │   ├── resnet.py
│   ├── forecaster_wo_autoenc             # 条件编码网络
│   │   ├── cnn_nowcast.py                
│   │   └── vit_nowcast.py                
│   ├── latent_diffusion                  # LDM框架（包含VAE，基于原始变量训练，比较heavy）
│   │   ├── ddim.py                       # DDIM采样器
│   │   ├── diffusion.py                  # diffusion训练模块（包含autoencoder模块）
│   │   ├── DiT                           # DiT模型
│   │   │   ├── attn_layers.py
│   │   │   ├── dit_model.py
│   │   │   ├── embedders.py
│   │   │   ├── __init__.py
│   │   │   ├── norm_layers.py
│   │   │   ├── pos_embedding.py
│   │   ├── dpm_solver                    # DMP系列采样器
│   │   │   ├── dpm_solver.py
│   │   │   ├── __init__.py
│   │   │   └── sampler.py
│   │   ├── ema.py
│   │   ├── plms.py                       # PLMs采样器（默认）
│   │   ├── sampling.py
│   │   ├── training.py
│   │   ├── unet_afno.py
│   │   └── utils.py
│   └── ldm_wo_autoenc                    # LDM框架（w/o VAE，接受VAE编码后的数据训练，比较轻量）
│       ├── diffusion.py                 
│       └── training.py
├── README.md
├── scripts
│   ├── test_autoencoder.py              # 利用训练好的 VAE 进行推理（如：编码原始变量）
│   ├── test_diffusion_wo_autoenc.py     # 测试 LDM 脚本
│   ├── train_autoencoder.py             # 训练 VAE 脚本
│   └── train_diffusion_wo_autoenc.py    # 训练 LDM 脚本
└── utils.py
```

## 运行方式
为避免示例中出现具体路径，以下命令均使用占位符或环境变量（建议设置：`MODEL_DIR`、`VAE_CKPT_PATH`、`ENCODED_H5_PATH`、`LDM_CKPT_PATH`、`RESULT_DIR`）。

### 1. 预训练 VAE
```
python -m scripts.train_autoencoder \
--model-dir $MODEL_DIR \
--model-prefix stftVAE-d=10-downsample=8
```
说明：
- **--model-dir**：模型保存目录。
- **--model-prefix**：checkpoint 前缀。使用原始 VAE 时以 `VAE` 开头；使用改进版 STFT-VAE 时以 `stftVAE` 开头。

### 2. 微调 VAE
```
python -m scripts.train_autoencoder \
--ft \
--ckpt $VAE_CKPT_PATH \
--model-dir $MODEL_DIR \
--model-prefix stftVAE-d=10-downsample=8-ft
```
说明：
- **--ft**：启用微调模式。
- **--ckpt**：预训练 VAE 的 checkpoint 路径（如 `$VAE_CKPT_PATH`），保存在`$MODEL_DIR`中。
- **--model-prefix**：保存模型名称的前缀

### 3. 利用 VAE 编码变量
参见 `scripts/test_autoencoder.py` 中的 `encode_10vars()` 函数。建议将编码后的气象变量保存为 H5 文件（如 `$ENCODED_H5_PATH`）。

### 4. 训练 LDM
原始 LDM 直接加载原始气象变量，显存占用较大。推荐基于步骤 3 的编码表示进行训练：
```
python -m scripts.train_diffusion_wo_autoenc \
--model-dir $MODEL_DIR \
--use-dit \
--next-time 6 \
--h5py-path $ENCODED_H5_PATH \
--model-prefix stft-8-10_dit-S_vit-S_LDMwoVAE_6h
```
说明：
- **--use-dit**：使用 DiT 结构。
- **--next-time**：预报时效，可选 `[6, 12, 18, 24]` 小时。
- **--h5py-path**：步骤 3 生成的编码数据路径（如 `$ENCODED_H5_PATH`）。
- **--model-prefix**：保存模型名称的前缀

### 5. 测试 LDM
```
python -m scripts.test_diffusion_wo_autoenc \
--vae-type stftVAE \
--vae-ckpt $VAE_CKPT_PATH \
--use-dit \
--ldm-ckpt $LDM_CKPT_PATH \
--next-point 1 \
--save-root $RESULT_DIR \
--save-dir stft-8-10_dit-S_vit-S_6h_100s
```
说明：
- **--ldm-ckpt**：待测试的 LDM checkpoint（如 `$LDM_CKPT_PATH`）。
- 若模型为 DiT，请确保传入 `--use-dit`；并根据训练设置选择合适的 `--next-point`。
- **--vae-type** 与 **--vae-ckpt** 应与训练时保持一致。
- **--save-root** 为结果输出目录，**--save-dir** 为子目录名。

## 引用
```
@article{闵隽玉:373,
author = {闵隽玉},
author = {谈哲敏},
title = {基于潜空间扩散模型的台风路径与强度预报模型研究},
publisher = {南京大学学报(自然科学版)},
year = {2025},
journal = {南京大学学报(自然科学版)},
volume = {61},
number = {3},
eid = {373},
pages = {373-386},
keywords = {, 台风, 深度学习, 扩散模型, 预报},
url = {https://jns.nju.edu.cn/CN/10.13232/j.cnki.jnju.2025.03.003},
doi = {10.13232/j.cnki.jnju.2025.03.003},
}
```