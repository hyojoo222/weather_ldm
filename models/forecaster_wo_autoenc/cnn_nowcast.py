import torch
from torch import nn
from torch.nn import functional as F

from models.blocks.afno import AFNOBlock3d
from models.blocks.resnet import ResBlock3D
from models.blocks.attention import positional_encoding, TemporalTransformer

class AFNONowcastNetBase(nn.Module):
    def __init__(
            self,
            in_channels=10,
            embed_dim=32,
            embed_dim_out=None,
            analysis_depth=4,
            forecast_depth=4,
    ):
        super().__init__()

        if embed_dim_out is None:
            embed_dim_out = embed_dim
        self.embed_dim = embed_dim
        self.embed_dim_out = embed_dim_out

        # encoding + analysis for each input
        self.proj = nn.Conv3d(in_channels, embed_dim, kernel_size=1)
        self.analysis = nn.Sequential(
                *(AFNOBlock3d(embed_dim) for _ in range(analysis_depth))
        )

        # temporal transformer
        self.use_temporal_transformer = False
        if self.use_temporal_transformer:
            print('Use temporal transformer!', flush=True)
            self.temporal_transformer = TemporalTransformer(embed_dim)

        # forecast
        self.forecast = nn.Sequential(
            *(AFNOBlock3d(embed_dim_out) for _ in range(forecast_depth))
        )

    def add_pos_enc(self, x, t):
        if t.shape[1] != x.shape[1]:
            # this can happen if x has been compressed
            # by the autoencoder in the time dimension
            ds_factor = t.shape[1] // x.shape[1]
            t = F.avg_pool1d(t.unsqueeze(1), ds_factor)[:,0,:]

        pos_enc = positional_encoding(t, x.shape[-1], add_dims=(2,3))
        return x + pos_enc

    def forward(self, x):
        '''
        :param x: (batch_size, C, H, W)
        :return:
        '''
        # encoding + analysis for each input
        def process_input(x_past):
            z = x_past.unsqueeze(2) # (batch_size, embed_channels, 1, h, w)
            z = self.proj(z) # (batch_size, embed_dim, T, h, w)
            z = z.permute(0, 2, 3, 4, 1).contiguous()
            z = self.analysis(z)
            t_relative = torch.arange(z.shape[1]).unsqueeze(0).repeat(z.shape[0], 1).to(z.device) # (batch_size, T)
            if self.use_temporal_transformer:
                z = self.add_pos_enc(z, t_relative) # (batch_size, T, h, w, embed_dim)
                # transform to output shape and coordinates
                expand_shape = z.shape[:1] + (-1,) + z.shape[2:] # (b, -1, h, w, embed_dim)
                pos_enc_output = positional_encoding(
                    torch.arange(z.shape[1], z.shape[1]+1, device=z.device),
                    self.embed_dim, add_dims=(0,2,3)
                )
                pe_out = pos_enc_output.expand(*expand_shape)
                z = self.temporal_transformer(pe_out, z)
                #raise ValueError(f'not support temporal transformer')
            return z

        x = process_input(x) # (batch_size, T, h, w, embed_dim)

        # merge
        x = torch.sum(x, dim=1, keepdim=True) # (b, 1, h, w, embed_dim)

        # produce prediction
        x = self.forecast(x)
        return x.permute(0, 4, 1, 2, 3).contiguous()  # to channels-first order


class AFNONowcastNetCascade(AFNONowcastNetBase):
    def __init__(self, *args, cascade_depth=4, **kwargs):
        super().__init__(*args, **kwargs)
        self.cascade_depth = cascade_depth
        self.resnet = nn.ModuleList()
        ch = self.embed_dim_out
        self.cascade_dims = [ch]
        for i in range(cascade_depth-1):
            ch_out = 2*ch
            self.cascade_dims.append(ch_out)
            self.resnet.append(
                ResBlock3D(ch, ch_out, kernel_size=(1,3,3), norm=None)
            )
            ch = ch_out
        # self.cascade_dims become [embed_out, embed_out*2, *4, *8]

    def forward(self, x):
        '''
        :param x: (batch_size, C, T, H, W)
        :return:
        '''
        x = super().forward(x) # (batch_size, embed_dim, T, H, W)
        img_shape = tuple(x.shape[-2:]) # (H, W)
        cascade = {img_shape: x}
        for i in range(self.cascade_depth-1):
            # ba careful of the ceil mode if the shape is odd
            x = F.avg_pool3d(x, (1,2,2), ceil_mode=True) # (batch_size, embed_dim, 1, H // 2^(i+1), W // 2^(i+1))
            x = self.resnet[i](x) # (batch_size, embed_dim * 2^(i+1), 1, H // 2^(i+1), W // 2^(i+1))
            img_shape = tuple(x.shape[-2:])
            cascade[img_shape] = x
        return cascade # {(16,16): 64, (8,8): 128, (4,4): 256}