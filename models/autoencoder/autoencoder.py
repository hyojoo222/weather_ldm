import torch
from torch import nn
import pytorch_lightning as pl
from .encoder import Encoder, Decoder
import random

class AutoencoderKL(pl.LightningModule):
    def __init__(self, encoder: 'Encoder', decoder: 'Decoder', emb_channels: int=4, z_channels: int=4):
        """
        :param encoder: is the encoder
        :param decoder: is the decoder
        :param emb_channels: is the number of dimensions in the quantized embedding space
        :param z_channels: is the number of channels in the embedding space
        """
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.embed_channels = emb_channels

        # Convolution to map from embedding space to
        # quantized embedding space moments (mean and log variance)
        self.quant_conv = nn.Conv2d(2 * z_channels, 2 * emb_channels, 1)
        # Convolution to map from quantized embedding space back to
        # embedding space
        self.post_quant_conv = nn.Conv2d(emb_channels, z_channels, 1)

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

    def forward(self, input, sample_posterior=False):
        posterior = self.encode(input) # Gaussion
        if sample_posterior:
            z = posterior.sample() # sample from posterior
        else:
            z = posterior.mode() # just return the mean of posterior
        dec = self.decode(z)
        return dec, posterior

    def _loss(self, batch, kl_weight=0.01):
        (x,y) = batch

        if random.random() < 0.25:
            reconstruction, posterior = self(x, sample_posterior=True)
        else:
            reconstruction, posterior = self(x, sample_posterior=False)
        rec_loss = (y - reconstruction).abs().mean()
        kl_loss = posterior.kl().mean()

        total_loss = rec_loss + kl_weight * kl_loss

        return (total_loss, rec_loss, kl_loss)

    def training_step(self, batch, batch_idx):
        loss, rec_loss, kl_loss = self._loss(batch)
        self.log("train_loss", loss)
        self.log("train_rec_loss", rec_loss)
        self.log("train_kl_loss", kl_loss)
        return loss

    @torch.no_grad()
    def val_test_step(self, batch, batch_idx):
        (total_loss, rec_loss, kl_loss) = self._loss(batch)
        log_params = {"on_step": False, "on_epoch": True, "prog_bar": True, "sync_dist": True}
        self.log("val_loss", total_loss, **log_params)
        self.log("val_rec_loss", rec_loss.mean(), **log_params)
        self.log("val_kl_loss", kl_loss, **log_params)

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


class GaussianDistribution:
    def __init__(self, parameters: torch.Tensor):
        """
        :param parameters: are the means and log of variances of the embedding of shape
            `[batch_size, z_channels * 2, z_height, z_height]`
        """
        # Split mean and log of variance
        self.mean, log_var = torch.chunk(parameters, 2, dim=1)
        # Clamp the log of variances
        self.log_var = torch.clamp(log_var, -30.0, 20.0)
        self.var = torch.exp(self.log_var)
        # Calculate standard deviation
        self.std = torch.exp(0.5 * self.log_var)

    def sample(self):
        # Sample from the distribution
        return self.mean + self.std * torch.randn_like(self.std)

    def mode(self):
        return self.mean

    def kl(self, other=None):
        if other is None:
            return 0.5 * torch.sum(torch.pow(self.mean, 2)
                                   + self.var - 1.0 - self.log_var,
                                   dim=[1, 2, 3])
        else:
            return 0.5 * torch.sum(
                torch.pow(self.mean - other.mean, 2) / other.var
                + self.var / other.var - 1.0 - self.log_var + other.log_var,
                dim=[1, 2, 3])
