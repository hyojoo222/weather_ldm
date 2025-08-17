import torch
import torch.nn as nn
import pytorch_lightning as pl
from torchmetrics.functional.image import structural_similarity_index_measure
import numpy as np
import random

from .autoencoder import GaussianDistribution

class BaseVAE(pl.LightningModule):
    def __init__(self,
                 encoder: 'Encoder',
                 decoder: 'Decoder',
                 emb_channels: int=4,
                 z_channels: int=4,
                 amp_coef: int=1,
                 arg_coef: int=1,
                 ssim_coef: int=-500,
                 beta: float=0.005,
                 stft_coef: float=0.0015,
                 eps: float=0.000001,
                 stft_f: int=28,
                 stft_s: int=4):
        super(BaseVAE, self).__init__()

        self.encoder = encoder
        self.decoder = decoder
        self.embed_channels = emb_channels
        # Convolution to map from embedding space to
        # quantized embedding space moments (mean and log variance)
        self.quant_conv = nn.Conv2d(2 * z_channels, 2 * emb_channels, 1)
        # Convolution to map from quantized embedding space back to
        # embedding space
        self.post_quant_conv = nn.Conv2d(emb_channels, z_channels, 1)

        self.amp_coef = amp_coef
        self.arg_coef = arg_coef
        self.ssim_coef = ssim_coef
        self.beta = beta
        self.stft_coef = stft_coef
        self.eps = eps
        self.stft_f = stft_f
        self.stft_s = stft_s
        self.use_hann = False
        self.hann_2d = self.get_hann_window()
        self.register_buffer("freq_filter", self.get_freq_filter())

    def encode(self, img: torch.Tensor) -> 'GaussianDistribution':
        """
        ### Encode images to latent representation
        :param img: is the image tensor with shape `[batch_size, img_channels, img_height, img_width]`
        """
        # Get embeddings with shape `[batch_size, z_channels * 2, z_height, z_height]`
        z = self.encoder(img)
        # Get the moments in the quantized embedding space
        moments = self.quant_conv(z)
        return GaussianDistribution(moments)

    def decode(self, z: torch.Tensor):
        """
        ### Decode images from latent representation
        :param z: is the latent representation with shape `[batch_size, emb_channels, z_height, z_height]`
        """
        # Map to embedding space from the quantized representation
        z = self.post_quant_conv(z)
        # Decode the image of shape `[batch_size, channels, height, width]`
        return self.decoder(z)

    def get_hann_window(self):
        hann = torch.from_numpy(np.hanning(self.stft_f)).unsqueeze(0).float()
        hann_2d = torch.sqrt(torch.transpose(hann, 0, 1).contiguous() * hann).unsqueeze(2)
        return hann_2d

    def get_freq_filter(self):
        lin = torch.linspace(0.0, 1.0, int(self.stft_f/2)).unsqueeze(1)
        freq_filter = (lin * lin.t()).unsqueeze(0) # outer-product
        return freq_filter

    def stft(self, image, f=12, s=4):
        '''
        :param image: (B, C, H, W)
        :param f:
        :param s:
        :return:
        '''
        n = image.shape[-1]
        num_conv = int((n - f) / s + 1)
        results = []
        half_f = f // 2
        for i in range(num_conv):
            for j in range(num_conv):
                img_segment = image[:, :, i * s:i * s + f, j * s:j * s + f]
                if self.use_hann:
                    fft = torch.fft.fft2(
                        (img_segment * self.hann_2d).to(torch.complex64)
                    )
                else:
                    fft = torch.fft.fft2(
                        img_segment.to(torch.complex64)
                    ) # (B, C, H, W)
                results.append(fft[:, :, :half_f, :half_f])
        results = torch.stack(results, dim=1) # (B, W, C, H, W)
        return results

    def _loss(self, batch):
        '''
        :param mean:
        :param logvar:
        :param x_in:
        :param x_out:
        :return:
        '''
        (x_in, y) = batch
        if random.random() < 0.5:
            x_out, posterior = self(x_in, sample_posterior=True)
        else:
            x_out, posterior = self(x_in, sample_posterior=False)

        # KL-divergence
        kld_loss = posterior.kl().mean()
        # recone loss
        recons_loss = self.ssim_coef * structural_similarity_index_measure(x_out, x_in)
        # frequency loss
        stft_out = self.stft(x_out, self.stft_f, self.stft_s)
        stft_in = self.stft(x_in, self.stft_f, self.stft_s)

        stft_in_arg = torch.angle(stft_in + self.eps) # return the angle (B, N, C, H, W)
        stft_out_arg = torch.angle(stft_out + self.eps)

        stft_in_amp = torch.abs(stft_in)
        stft_out_amp = torch.abs(stft_out)
        stft_arg_loss = torch.sum(torch.abs(stft_out_arg - stft_in_arg) * self.freq_filter, dim=[1, 2, 3, 4])
        stft_amp_loss = torch.sum(torch.abs(stft_out_amp - stft_in_amp) * self.freq_filter, dim=[1, 2, 3, 4])
        stft_loss = self.arg_coef * stft_arg_loss + self.amp_coef * stft_amp_loss
        loss = torch.mean(self.beta * kld_loss + recons_loss + self.stft_coef * stft_loss)

        losses = {
            "loss": loss,
            "kld_loss": torch.mean(self.beta * kld_loss),
            "recons_loss": torch.mean(recons_loss),
            "stft_loss": torch.mean(self.stft_coef * stft_loss)
        }

        return losses

    def training_step(self, batch, batch_idx):
        losses = self._loss(batch)
        loss = losses['loss']
        kl_loss = losses["kld_loss"]
        rec_loss = losses['recons_loss']
        stft_loss = losses['stft_loss']

        self.log("train_loss", loss)
        self.log("train_rec_loss", rec_loss)
        self.log("train_kl_loss", kl_loss)
        self.log("train_stft_loss", stft_loss)
        return loss

    @torch.no_grad()
    def val_test_step(self, batch, batch_idx):
        losses = self._loss(batch)
        total_loss = losses['loss']
        kl_loss = losses["kld_loss"]
        rec_loss = losses['recons_loss']
        stft_loss = losses['stft_loss']

        log_params = {"on_step": False, "on_epoch": True, "prog_bar": True, "sync_dist": True}
        self.log("val_loss", total_loss, **log_params)
        self.log("val_rec_loss", rec_loss.mean(), **log_params)
        self.log("val_kl_loss", kl_loss, **log_params)
        self.log("train_stft_loss", stft_loss, **log_params)

    def validation_step(self, batch, batch_idx):
        self.val_test_step(batch, batch_idx)

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), lr=5e-4,
            betas=(0.5, 0.9), weight_decay=1e-3)
        reduce_lr = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, patience=3, factor=0.25, verbose=True
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": reduce_lr,
                "monitor": "val_rec_loss",
                "frequency": 1,
            },
        }

    def forward(self, input, sample_posterior=False):
        posterior = self.encode(input) # Gaussion
        if sample_posterior:
            z = posterior.sample() # sample from posterior
        else:
            z = posterior.mode() # just return the mean of posterior
        dec = self.decode(z)
        return dec, posterior