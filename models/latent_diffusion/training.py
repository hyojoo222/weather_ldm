import pytorch_lightning as pl
import torch

from .diffusion import LatentDiffusion

def setup_diffusion_training(
        autoenc,
        noise_predictor,
        condition_model,
        model_dir,
        save_prefix='ldm'):
    ldm = LatentDiffusion(
        model=noise_predictor,
        autoencoder=autoenc,
        context_encoder=condition_model,
        lr=2e-4
    )

    num_gpus = torch.cuda.device_count()
    accelerator = "gpu" if (num_gpus > 0) else "cpu"
    devices = torch.cuda.device_count() if (accelerator == "gpu") else 1
    print(f'devices: {devices}')

    early_stopping = pl.callbacks.EarlyStopping(
        "val_loss_ema", patience=30, verbose=True, check_finite=False
    )
    checkpoint = pl.callbacks.ModelCheckpoint(
        dirpath=model_dir,
        filename=save_prefix + "_{epoch}-{val_loss_ema:.4f}",
        monitor="val_loss_ema",
        every_n_epochs=1,
        save_top_k=1,
        save_last=True,
    )
    callbacks = [early_stopping, checkpoint]

    trainer = pl.Trainer(
        accelerator=accelerator,
        devices=devices,
        max_epochs=200,
        strategy='auto',
        callbacks=callbacks,
    )

    return (ldm, trainer)