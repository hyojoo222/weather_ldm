import contextlib
import gc
import torch
import numpy as np
import random
from typing import List
from models.latent_diffusion import plms, ddim, dpm_solver

class Forecast:
    def __init__(self, *, diffusion_model, vae_model=None):
        # setup LDM
        self.ldm = diffusion_model
        self.ldm.cuda().eval()

        self.vae_model = vae_model
        if self.vae_model is None:
            assert hasattr(self.ldm, 'autoencoder')
        else:# sometimes the vae is not embeded into diffusino model
            self.vae_model.cuda().eval()

        # setup sampler
        self.sampler = plms.PLMSSampler(self.ldm)
        # self.sampler = ddim.DDIMSampler(self.ldm)
        # self.sampler = dpm_solver.DPMSolverSampler(self.ldm)
        gc.collect()

    def __call__(
            self,
            R_past,
            num_diffusion_iters: int = 50,
            ensemble_seeds: List[int] = None,
    ):
        '''
        :param R_past: (batch_size, C, T, H, W)
        :param num_diffusion_iters:
        :return:
        '''
        autoenc_cls = self.ldm.autoencoder if self.vae_model is None else self.vae_model
        gen_shape = (autoenc_cls.embed_channels, 1) + (16, 16)

        # run LDM sampler
        with contextlib.redirect_stdout(None):
            if ensemble_seeds is None:
                (s, intermediates) = self.sampler.sample(
                    S=num_diffusion_iters,
                    batch_size=R_past.shape[0],
                    shape=gen_shape,
                    conditioning=R_past,
                ) # s: (batch_size, C, 1, H, W)
            else:
                s = 0
                for seed in ensemble_seeds:
                    random.seed(seed)
                    np.random.seed(seed)
                    torch.manual_seed(seed)
                    torch.cuda.manual_seed_all(seed)

                    (tmp_s, intermediates) = self.sampler.sample(
                        S=num_diffusion_iters,
                        batch_size=R_past.shape[0],
                        shape=gen_shape,
                        conditioning=R_past
                    )  # s: (batch_size, C, 1, H, W)
                    s += tmp_s
                s /= len(ensemble_seeds)

        # postprocess outputs
        s = s.squeeze(2)
        y_pred = autoenc_cls.decode(s) # (batch_size, C, H', W')
        return y_pred