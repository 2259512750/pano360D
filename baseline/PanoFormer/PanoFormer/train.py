from __future__ import absolute_import, division, print_function
import os
import argparse

from trainer import Trainer
#from test import Tester

parser = argparse.ArgumentParser(description="360 Degree Panorama Depth Estimation Training")

# system settings
parser.add_argument("--dataset", default="matterport3d", choices=["matterport3d", "stanford2d3d", "holicity"],
                    help="dataset to train/evaluate on")
parser.add_argument("--data_path", default="/workspace/datasets/Matterport3D_panorama/",
                    help="dataset root path")
parser.add_argument("--train_list", default="/workspace/ywz/pano360D/datasets/matterport3d_train.txt",
                    help="training split file")
parser.add_argument("--val_list", default="/workspace/ywz/pano360D/datasets/matterport3d_val.txt",
                    help="validation split file")
parser.add_argument("--num_workers", type=int, default=8, help="number of dataloader workers")
parser.add_argument("--gpu_devices", type=int, nargs="+", default=None,
                    help="logical GPU ids among visible devices; defaults to all visible GPUs")

# model settings
parser.add_argument("--model_name", type=str, default="panodepth", help="folder to save the model in")
parser.add_argument("--height", type=int, default=512, help="input image height")
parser.add_argument("--width", type=int, default=1024, help="input image width")
parser.add_argument("--min_depth", type=float, default=None, help="evaluation/training minimum valid depth")
parser.add_argument("--max_depth", type=float, default=None, help="evaluation/training maximum valid depth")
parser.add_argument("--align_mode", default=None,
                    choices=["none", "median", "median_scale"],
                    help="validation alignme mode; defaults to the pano360D setting for each dataset")
parser.add_argument("--no_align", action="store_true", help="disable validation alignment")

# optimization settings
parser.add_argument("--learning_rate", type=float, default=1e-4, help="learning rate")
parser.add_argument("--batch_size", type=int, default=2, help="batch size")
parser.add_argument("--num_epochs", type=int, default=200, help="number of epochs")
parser.add_argument("--grad_accum_steps", type=int, default=1,
                    help="number of mini-batches to accumulate before optimizer step")
parser.add_argument("--amp", dest="amp", action="store_true", default=True,
                    help="enable CUDA automatic mixed precision to reduce memory")
parser.add_argument("--no_amp", dest="amp", action="store_false",
                    help="disable CUDA automatic mixed precision")
parser.add_argument("--use_checkpoint", dest="use_checkpoint", action="store_true", default=True,
                    help="enable gradient checkpointing inside PanoFormer blocks to reduce memory")
parser.add_argument("--no_checkpoint", dest="use_checkpoint", action="store_false",
                    help="disable gradient checkpointing")

# loading and logging settings
parser.add_argument("--load_weights_dir", default=None, type=str, help="folder of model to load; omit for random initialization")#, default='./tmp_abl_offset/panodepth/models/weights_49'
parser.add_argument("--log_dir", type=str, default=os.path.join(os.path.dirname(__file__), "tmp"), help="log directory")
parser.add_argument("--log_frequency", type=int, default=100, help="number of batches between each tensorboard log")
parser.add_argument("--save_frequency", type=int, default=1, help="number of epochs between each save")
parser.add_argument("--best_metric", default="err/rms",
                    choices=["err/rms", "err/abs_rel", "err/sq_rel", "err/abs_", "err/log_rms", "err/log10"],
                    help="validation metric used to save models/best; lower is better")

# data augmentation settings
parser.add_argument("--disable_color_augmentation", action="store_true", help="if set, do not use color augmentation")
parser.add_argument("--disable_LR_filp_augmentation", action="store_true",
                    help="if set, do not use left-right flipping augmentation")
parser.add_argument("--disable_yaw_rotation_augmentation", action="store_true",
                    help="if set, do not use yaw rotation augmentation")


args = parser.parse_args()


def main():
    trainer = Trainer(args)
    trainer.train()
    #tester = Tester(args)
    #tester.test()


if __name__ == "__main__":
    main()
