import os
import argparse
from models.autoencoder import training, encoder
from data import autoenc_data
from utils import set_seed
import torch

def setup_data(mslp_path:str,
               u10_path:str,
               v10_path:str,
               u850_path:str,
               v850_path:str,
               u500_path:str,
               v500_path:str,
               u200_path:str,
               v200_path:str,
               temp_path:str,
               tc_label_path=None,
               tc_location_path:str=None,
               batch_size:int=24):
    return autoenc_data.AutoencDataModule(mslp_path=mslp_path,
                                          u10_path=u10_path,
                                          v10_path=v10_path,
                                          u850_path=u850_path,
                                          v850_path=v850_path,
                                          u500_path=u500_path,
                                          v500_path=v500_path,
                                          u200_path=u200_path,
                                          v200_path=v200_path,
                                          temp_path=temp_path,
                                          tc_label_path=tc_label_path,
                                          tc_location_path=tc_location_path,
                                          batch_size=batch_size)

def setup_model(model_dir=None, in_channels=7, z_channels=1, save_prefix='stftVAE-d=7-downsample=8'):
    print(f'z_channels is {z_channels}', flush=True)
    enc = encoder.Encoder(in_channels=in_channels,
                      z_channels=z_channels,
                      channels=128,
                      channel_multipliers=[1, 2, 2, 4], # origin VAE is [1,2,2,4,4]
                      n_resnet_blocks=2)

    dec = encoder.Decoder(out_channels=in_channels,
                      z_channels=z_channels,
                      channels=128,
                      channel_multipliers=[1, 2, 2, 4],
                      n_resnet_blocks=2)
    (autoencoder, trainer) = training.setup_autoenc_training(enc, dec, model_dir, save_predix=save_prefix)
    return (autoencoder, trainer)


def train(
    model_dir: str=None, 
    save_prefix: str=None,
    use_ft: bool=False,
    ckpt_path: str=None):
    assert not use_ft ^ (ckpt_path is not None)

    print('loading data...')
    datamodule = setup_data(mslp_path='/home/nlper_data/panmz/download_variable_1h_final/merged_variables/mslp_19792022_1h_128.npy',
                            u10_path='/home/nlper_data/panmz/download_variable_1h_final/merged_variables/10m_u_component_of_wind_19792022_1h_128.npy',
                            v10_path='/home/nlper_data/panmz/download_variable_1h_final/merged_variables/10m_v_component_of_wind_19792022_1h_128.npy',
                            u850_path='/home/nlper_data/panmz/download_variable_1h_final/merged_variables/u_component_of_wind_19792022_1h_128.npy',
                            v850_path='/home/nlper_data/panmz/download_variable_1h_final/merged_variables/v_component_of_wind_19792022_1h_128.npy',
                            u500_path='/home/nlper_data/panmz/download_variable_1h_final/merged_variables/u_component_of_wind_500hPa_19792022_1h_128.npy',
                            v500_path='/home/nlper_data/panmz/download_variable_1h_final/merged_variables/v_component_of_wind_500hPa_19792022_1h_128.npy',
                            u200_path='/home/nlper_data/panmz/download_variable_1h_final/merged_variables/u_component_of_wind_200hPa_19792022_1h_128.npy',
                            v200_path='/home/nlper_data/panmz/download_variable_1h_final/merged_variables/v_component_of_wind_200hPa_19792022_1h_128.npy',
                            temp_path='/home/nlper_data/panmz/download_variable_1h_final/merged_variables/temperature_500hPa_19792022_1h_128.npy',
                            tc_label_path=None if not use_ft else '/home/nlper_data/panmz/download_variable_1h_final/merged_variables/TC_label_final.txt',
                            batch_size=32)

    print('setting up model...')
    (model, trainer) = setup_model(model_dir,
                                   z_channels=10,
                                   in_channels=10,
                                   save_prefix=save_prefix)
    
    if ckpt_path is not None:
        print(f'load checkpoint: {ckpt_path}')
        checkpoint = torch.load(ckpt_path, map_location='cpu')['state_dict']
        model.load_state_dict(checkpoint)

    print('start training...')
    trainer.fit(model, datamodule=datamodule)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--ft', action='store_true')
    parser.add_argument('--ckpt', type=str, default=None, help='pre-trained checkpoint for finetune')
    parser.add_argument('--model-dir', default='./')
    parser.add_argument('--model-prefix', default='stft-VAE')
    args = parser.parse_args()

    set_seed()
    os.makedirs(args.model_dir, exist_ok=True)
    train(
        model_dir=args.model_dir, 
        save_prefix=args.model_prefix,
        use_ft=args.ft,
        ckpt_path=args.ckpt
    )