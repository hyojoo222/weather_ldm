import pytorch_lightning as pl
import torch

from . import autoencoder, stft_vae

def setup_autoenc_training(encoder, decoder, model_dir, save_predix='stftVAE'):
    if save_predix.startswith('VAE'):
        print(f'use VAE!', flush=True)
        autoenc = autoencoder.AutoencoderKL(emb_channels=encoder.z_channels,
                                            encoder=encoder,
                                            decoder=decoder,
                                            z_channels=encoder.z_channels)
    elif save_predix.startswith('stftVAE'):
        print(f'use stftVAE!', flush=True)
        autoenc = stft_vae.BaseVAE(emb_channels=encoder.z_channels,
                                   encoder=encoder,
                                   decoder=decoder,
                                   z_channels=encoder.z_channels)
    else:
        raise ValueError(f'bad prefix: {save_predix}')

    num_gpus = torch.cuda.device_count()
    accelerator = "gpu" if (num_gpus > 0) else "cpu"
    devices = torch.cuda.device_count() if (accelerator == "gpu") else 1
    print(f'devices: {devices}')

    early_stopping = pl.callbacks.EarlyStopping(
        "val_loss", patience=20, verbose=True
    )
    checkpoint = pl.callbacks.ModelCheckpoint(
        dirpath=model_dir,
        filename=save_predix+"-{epoch}-{val_loss:.4f}",
        monitor="val_loss",
        every_n_epochs=1,
        save_top_k=1,
        save_last=True,
    )
    callbacks = [early_stopping, checkpoint]

    trainer = pl.Trainer(
        accelerator=accelerator,
        devices=devices,
        max_epochs=100,
        strategy='auto',
        callbacks=callbacks,
        accumulate_grad_batches=2,
    )

    return (autoenc, trainer)