import torch
import gc
import argparse

from models.ldm_wo_autoenc import training
from models.latent_diffusion.DiT import DiT_models
from models.latent_diffusion.unet_afno import UNetModel
from models.forecaster_wo_autoenc.vit_nowcast import ViT_models
from models.forecaster_wo_autoenc.cnn_nowcast import AFNONowcastNetCascade
from data import latent_diffusion_data_encoded
from utils import set_seed


def setup_data(h5py_path: str,
               tc_label_path = None,
               batch_size:int=24,
               next_point:int=1):
    print(f'h5py_path: {h5py_path}')
    return latent_diffusion_data_encoded.LDMH5pyDataModule(
            h5py_path=h5py_path,
            tc_label_path=tc_label_path,
            batch_size=batch_size,
            next_point=next_point)

def setup_model(model_dir,
                channels: int,
                use_dit=True,
                save_prefix='stft-16-7_dit-S_vit-S_18h'):

    if not use_dit:
        condition_model = AFNONowcastNetCascade(
            in_channels=channels,
            embed_dim=64,
            analysis_depth=4,
            forecast_depth=4,
            cascade_depth=3
        )
        print('building unet...')
        noise_predictor = UNetModel(
            model_channels=128,
            in_channels=channels,
            num_res_blocks=2, attention_resolutions=(1, 2),
            channel_mult=(1, 2, 4), num_heads=8,
            context_ch=condition_model.cascade_dims,
            learn_sigma=True,
        ) # {(16,16): 64, (8,8): 128, (4,4): 256}

    else:
        condition_model = ViT_models['ViT-S/2'](
            input_size=16,
            in_channels=channels,
        )
        print('builing dit...')
        noise_predictor = DiT_models['DiT-S/2'](
            input_size=16,
            in_channels=channels,
            cond_size=condition_model.hidden_size,
            learn_sigma=True,
        )

    print('building ldm...')
    (ldm, trainer) = training.setup_diffusion_training(
        noise_predictor, condition_model, model_dir, save_prefix=save_prefix)
    gc.collect()
    return (ldm, trainer)

def train(
    model_dir: str=None,
    use_dit: bool=True,
    next_time: int=6,
    h5py_path: str=None,
    model_prefix: str=None,
):
    print('loading model...')
    (model, trainer) = setup_model(model_dir,
                                   channels=10,
                                   save_prefix=model_prefix,
                                   use_dit=use_dit)
    print('loading data...')
    datamodule = setup_data(h5py_path=h5py_path,
                            batch_size=256,
                            next_point=next_time)

    print('start training...')
    # trainer.fit(model, datamodule=datamodule)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--use-dit', action='store_true')
    parser.add_argument('--next-time', type=int, choices=[6,12,18,24])
    parser.add_argument('--h5py-path', type=str, default=None, help='path for encoded variables')
    parser.add_argument('--model-dir', default='./')
    parser.add_argument('--model-prefix', default='stft-VAE')
    args = parser.parse_args()

    set_seed()
    train(
        model_dir=args.model_dir, 
        use_dit=args.use_dit,
        next_time=args.next_time,
        h5py_path=args.h5py_path,
        model_prefix=args.model_prefix,
    )