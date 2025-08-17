import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.models.vision_transformer import Mlp

from models.latent_diffusion.DiT.pos_embedding import init_image_posemb
from models.latent_diffusion.DiT.embedders import PatchEmbed
from models.latent_diffusion.DiT.norm_layers import RMSNorm
from models.latent_diffusion.DiT.attn_layers import Attention


class FP32_Layernorm(nn.LayerNorm):
    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        origin_dtype = inputs.dtype
        return F.layer_norm(inputs.float(), self.normalized_shape, self.weight.float(), self.bias.float(),
                            self.eps).to(origin_dtype)

class FP32_SiLU(nn.SiLU):
    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.silu(inputs.float(), inplace=False).to(inputs.dtype)

############ Vit to encode the condition #################
class ViTBlock(nn.Module):
    """
    A HunYuanDiT block with `add` conditioning.
    """
    def __init__(self,
                 hidden_size,
                 num_heads,
                 mlp_ratio=4.0,
                 qk_norm=False,
                 norm_type="rms",):
        super().__init__()
        use_ele_affine = True

        if norm_type == "layer":
            norm_layer = FP32_Layernorm
        elif norm_type == "rms":
            norm_layer = RMSNorm
        else:
            raise ValueError(f"Unknown norm_type: {norm_type}")

        # ========================= Self-Attention =========================
        self.norm1 = norm_layer(hidden_size, elementwise_affine=use_ele_affine, eps=1e-6)
        self.attn1 = Attention(hidden_size, num_heads=num_heads, qkv_bias=True, qk_norm=qk_norm)

        # ========================= FFN =========================
        self.norm2 = norm_layer(hidden_size, elementwise_affine=use_ele_affine, eps=1e-6)
        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        approx_gelu = lambda: nn.GELU()
        self.mlp = Mlp(in_features=hidden_size, hidden_features=mlp_hidden_dim, act_layer=approx_gelu, drop=0)

    def forward(self, x, freq_cis_img=None):
        '''
        :param x: (N, T, D)
        '''
        # Self-Attention
        attn_inputs = (
            self.norm1(x), freq_cis_img,
        )
        x = x + self.attn1(*attn_inputs)[0]

        # FFN Layer
        mlp_inputs = self.norm2(x)
        x = x + self.mlp(mlp_inputs)

        return x


class FinalLayer(nn.Module):
    """
    The final layer of HunYuanDiT.
    """
    def __init__(self, hidden_size):
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Sequential(
            FP32_SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True)
        )

    def forward(self, x):
        x = self.linear(self.norm_final(x))
        return x


class ViT(nn.Module):
    def __init__(
            self,
            input_size=8,
            patch_size=2,
            in_channels=1,
            depth=12,
            num_heads=12,
            hidden_size=768,
            mlp_ratio=4.0,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.x_embedder = PatchEmbed(input_size, patch_size, in_channels, hidden_size, bias=True)
        self.blocks = nn.ModuleList([
            ViTBlock(hidden_size=hidden_size,
                     num_heads=num_heads,
                     mlp_ratio=mlp_ratio,
                     qk_norm=True)
            for _ in range(depth)
        ])
        self.final_layer = FinalLayer(hidden_size)

        # Get image RoPE embedding according to `reso`lution.
        self.freqs_cis_img = init_image_posemb(
            resolutions=(input_size, input_size),
            patch_size=patch_size,
            hidden_size=hidden_size,
            num_heads=num_heads
        ) # freqs_cis_img[0].shape is (64, 64)

        self.initialize_weights()

    def initialize_weights(self):
        # Initialize transformer layers:
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
        self.apply(_basic_init)

        # Initialize patch_embed like nn.Linear (instead of nn.Conv2d):
        w = self.x_embedder.proj.weight.data
        nn.init.xavier_uniform_(w.view([w.shape[0], -1]))
        nn.init.constant_(self.x_embedder.proj.bias, 0)

        nn.init.constant_(self.final_layer.linear[-1].weight, 0)
        nn.init.constant_(self.final_layer.linear[-1].bias, 0)

    def forward(self, x):
        '''
        :param x: (batch_size, C, H, W)
        :return:
        '''
        x = self.x_embedder(x)  # (N, T, D)
        for block in self.blocks:
            x = block(x, self.freqs_cis_img)
        x = self.final_layer(x)

        return x # (N,T,D)

def ViT_XL_2(**kwargs):
    print('Using Vit_XL_2', flush=True)
    return ViT(depth=28, hidden_size=1152, patch_size=2, num_heads=16, **kwargs)

def ViT_B_2(**kwargs):
    print('Using Vit_B_2', flush=True)
    return ViT(depth=12, hidden_size=768, patch_size=2, num_heads=12, **kwargs)

def ViT_S_2(**kwargs):
    print('Using Vit_S_2', flush=True)
    return ViT(depth=12, hidden_size=384, patch_size=2, num_heads=6, **kwargs)

def ViT_S_4(**kwargs):
    print('Using Vit_S_4', flush=True)
    return ViT(depth=12, hidden_size=384, patch_size=4, num_heads=6, **kwargs)

ViT_models = {
'ViT-B/2':  ViT_B_2, 'ViT-S/2':  ViT_S_2, 'ViT-XL/2': ViT_XL_2,
'ViT-S/4':  ViT_S_4,
}