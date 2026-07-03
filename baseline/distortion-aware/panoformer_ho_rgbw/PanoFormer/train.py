
from __future__ import absolute_import, division, print_function
import os
import torch

torch.cuda.empty_cache()
torch.manual_seed(100)
torch.cuda.manual_seed(100)
import sys
import argparse
base_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(base_dir)
from trainer import Trainer
from Tester import Tester

parser = argparse.ArgumentParser(description="360 Degree Panorama Depth Estimation Training")

# system settings
parser.add_argument("--num_workers", type=int, default=8, help="number of dataloader workers")
parser.add_argument("--gpu_devices", type=int, nargs="+", default=[0], help="available gpus")

# model settings
parser.add_argument("--model_name", type=str, default="panodepth", help="folder to save the model in")

# optimization settings
parser.add_argument("--learning_rate", type=float, default=1e-4, help="learning rate")
parser.add_argument("--batch_size", type=int, default=8, help="batch size")
parser.add_argument("--micro_batch_size", type=int, default=0,
                    help="split each batch into smaller chunks for memory-saving gradient accumulation; 0 disables it")
parser.add_argument("--epochs", type=int, default=60, help="number of epochs")
parser.add_argument("--amp", dest="amp", action="store_true", default=True,
                    help="enable CUDA automatic mixed precision")
parser.add_argument("--no_amp", dest="amp", action="store_false",
                    help="disable CUDA automatic mixed precision")

# loading and logging settings
parser.add_argument("--load_weights_dir", default='./tmp/panodepth/models/weights_pretrain', type=str, help="folder of model to load")#, default='./tmp_abl_offset/panodepth/models/weights_49'
parser.add_argument("--log_dir", type=str, default=os.path.join(os.path.dirname(__file__), "tmp"), help="log directory")
parser.add_argument("--log_frequency", type=int, default=100, help="number of batches between each tensorboard log")
parser.add_argument("--save_frequency", type=int, default=1, help="number of epochs between each save")

# data augmentation settings
parser.add_argument("--disable_color_augmentation", action="store_true", help="if set, do not use color augmentation")
parser.add_argument("--disable_LR_filp_augmentation", action="store_true",
                    help="if set, do not use left-right flipping augmentation")
parser.add_argument("--disable_yaw_rotation_augmentation", action="store_true",
                    help="if set, do not use yaw rotation augmentation")
data_names = ['matterport3d', 'stanford2d3d', 'holicity']
parser.add_argument('--data', metavar='DATA', default='holicity',
                        choices=data_names,
                        help ='dataset: ' + ' | '.join(data_names) + ' (default: nyudepthv2)')
parser.add_argument('--data_path', default='/workspace/datasets/holicity', type=str,
                    help='dataset root path for pano360D split evaluation')
parser.add_argument('--list_path', default='', type=str,
                    help='pano360D RGB/depth split txt for evaluation')
parser.add_argument('--train_list', default='', type=str,
                    help='pano360D RGB/depth split txt for training')
parser.add_argument('--val_list', default='', type=str,
                    help='pano360D RGB/depth split txt for validation during training')
parser.add_argument('--height', type=int, default=512, help='input image height')
parser.add_argument('--width', type=int, default=1024, help='input image width')
parser.add_argument('--max_depth', type=float, default=None,
                    help='Depth cap in meters. Defaults to 10m for Matterport3D/Stanford2D3D and 80m for Holicity.')
parser.add_argument('--result_root', default=None,
                    help='Override result root. Defaults to baseline/result.')
parser.add_argument('--save_preds', action='store_true',
                    help='Save resized raw prediction depth maps as .npy files.')

input_names = ['rgbw']
parser.add_argument('--input', '-i', metavar='input', default='rgbw', choices=input_names,
                        help='input name: ' + ' | '.join(input_names) + ' (default: rgb)')
model_names = ['transmodel2']
parser.add_argument('--arch', '-a', metavar='ARCH', default='transmodel2', choices=model_names,
                        help='model architect   ure: ' + ' | '.join(model_names) + ' (default: resnet18)')
parser.add_argument('-e', '--evaluate', dest='evaluate', type=str,
                    default='',
                        help='evaluate model on validation set')
args = parser.parse_args()


def main():
    if args.evaluate:
        tester = Tester(args)
        tester.test()
    else:
        trainer = Trainer(args)
        trainer.train()


if __name__ == "__main__":
    main()
