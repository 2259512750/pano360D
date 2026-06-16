from __future__ import print_function
import argparse
import os
import sys
import random
import torch
import torch.nn as nn
from torch.nn.modules.module import register_module_full_backward_hook
import torch.nn.parallel
import torch.optim as optim
import torch.nn.functional as F
from torch.cuda.amp import autocast
from torch.utils.tensorboard import SummaryWriter
import numpy as np
import time
import math
from metrics import *
from tqdm import tqdm
from data_loader_pano360d import Dataset
import cv2
import supervision as L
import spherical as S360
from sync_batchnorm import convert_model
import matplotlib.pyplot as plot
import scipy.io
from model.spherical_model import spherical_fusion as single_spherical_fusion
from model.spherical_model_iterative import spherical_fusion as iterative_spherical_fusion
from ply import write_ply
import csv
from util import *
import shutil
import torchvision.utils as vutils 
import equi_pers.equi2pers_v3
from thop import profile

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from pano360d_eval import (
    Evaluator,
    dataset_depth_range,
    dataset_valid_depth_range,
    default_align_config,
    default_result_dir,
    sample_ids_from_pairs,
    save_prediction_batch,
)


def parse_patchsize(value):
    if isinstance(value, (tuple, list)):
        values = value
    else:
        values = str(value).replace(",", " ").split()
    if len(values) == 1:
        size = int(values[0])
        return (size, size)
    if len(values) == 2:
        return (int(values[0]), int(values[1]))
    raise argparse.ArgumentTypeError("patchsize must be SIZE or HEIGHT,WIDTH")


parser = argparse.ArgumentParser(description='360Transformer')
parser.add_argument('--dataset', default='stanford2d3d', choices=['matterport3d', 'stanford2d3d', 'holicity'],
                    help='dataset format')
parser.add_argument('--input_dir', default='/workspace/datasets/stanford2d3d/compat',
#parser.add_argument('--input_dir', default='/home/rtx2/NeurIPS/spherical_mvs/data/omnidepth',
#parser.add_argument('--input_dir', default='/media/rtx2/DATA/Structured3D/',
                    help='input data directory')
parser.add_argument('--trainfile', default='/workspace/ywz/pano360D/datasets/stanford2d3d_train.txt',
                    help='train file name')
parser.add_argument('--testfile', default='/workspace/ywz/pano360D/datasets/stanford2d3d_test.txt',
                    help='validation file name')
parser.add_argument('--visualize_interval', type=int, default=20,
                    help='number of batch to train')
parser.add_argument('--batch_size', type=int, default=48,
                    help='test batch size')
parser.add_argument('--patchsize', type=parse_patchsize, default=(256, 256),
                    help='patch size')
parser.add_argument('--fov', type=float, default=80,
                    help='field of view')
parser.add_argument('--iter', type=int, default=2,
                    help='number of iterations')
parser.add_argument('--nrows', type=int, default=4,
                    help='nrows, options are 4, 6')
parser.add_argument('--checkpoint', default= None,
                    help='load checkpoint path')
parser.add_argument('--save_checkpoint', default='checkpoints',
                    help='save checkpoint path')
parser.add_argument('--save_path', default='./results/stanford/512x1024/resnet34/visualize_point_2_iter',
                    help='save checkpoint path')                    
parser.add_argument('--result_root', default=None,
                    help='Override result root. Defaults to baseline/result.')
parser.add_argument('--save_preds', action='store_true',
                    help='Save resized raw prediction depth maps as .npy files.')
parser.add_argument('--amp', dest='amp', action='store_true', default=True,
                    help='enable CUDA automatic mixed precision')
parser.add_argument('--no_amp', dest='amp', action='store_false',
                    help='disable CUDA automatic mixed precision')
parser.add_argument('--tensorboard_path', default='logs',
                    help='tensorboard path')
parser.add_argument('--no-cuda', action='store_true', default=False,
                    help='disables CUDA training')
parser.add_argument('--seed', type=int, default=42, metavar='S',
                    help='random seed (default: 1)')
args = parser.parse_args()
args.cuda = not args.no_cuda and torch.cuda.is_available()
min_depth_meters, max_depth_meters = dataset_depth_range(args.dataset)
valid_min_depth_meters, valid_max_depth_meters = dataset_valid_depth_range(args.dataset)
median_align, align_mode, fit_min, fit_max = default_align_config(args.dataset)
evaluator = Evaluator(
    median_align=median_align,
    align_mode=align_mode,
    min_depth=min_depth_meters,
    max_depth=max_depth_meters,
    align_fit_min_depth=fit_min,
    align_fit_max_depth=fit_max,
)


# Random Seed -----------------------------
random.seed(args.seed)
np.random.seed(args.seed)
torch.manual_seed(args.seed)
torch.cuda.manual_seed_all(args.seed)
#------------------------------------------tensorboard_pathf training files
input_dir = args.input_dir
train_file_list = args.trainfile
val_file_list = args.testfile # File with list of validation files
#------------------------------------
#-------------------------------------------------------------------
visualize_interval = args.visualize_interval
result_view_dir = default_result_dir("OmniFusion", args.dataset, __file__, args.result_root)
pred_dir = os.path.join(result_view_dir, "preds") if args.save_preds else None
os.makedirs(result_view_dir, exist_ok=True)

fov = (args.fov, args.fov)#(48, 48)
patch_size = args.patchsize
nrows = args.nrows
npatches_dict = {3:10, 4:18, 5:26, 6:46}
iters = args.iter


def _load_checkpoint_state_dict(ckpt_path):
    ckpt = torch.load(ckpt_path, map_location="cpu")
    if isinstance(ckpt, dict):
        ckpt = ckpt.get("model", ckpt.get("state_dict", ckpt))
    if not isinstance(ckpt, dict):
        raise TypeError("Checkpoint does not contain a state_dict: {}".format(ckpt_path))
    if not any(k.startswith("module.") for k in ckpt.keys()):
        ckpt = {"module." + k: v for k, v in ckpt.items()}
    return ckpt


def _infer_omnifusion_variant(state_dict):
    keys = set(state_dict.keys())
    if any(k.startswith("module.mlp_points.") for k in keys) or "module.down.weight" in keys:
        return "single"
    if any(k.startswith("module.mlp_points1.") for k in keys) or "module.down1.weight" in keys:
        return "iterative"
    raise ValueError("Unable to infer OmniFusion model variant from checkpoint keys.")


val_dataloader = torch.utils.data.DataLoader(
	dataset=Dataset(
		root_path=input_dir, 
	path_to_img_list=val_file_list,
        dataset=args.dataset),
	batch_size=args.batch_size,
	shuffle=False,
	num_workers=8,
	drop_last=False)


#----------------------------------------------------------
#first network, coarse depth estimation
# option 1, resnet 360 
num_gpu = torch.cuda.device_count()
if args.checkpoint is not None:
    ckpt_path = args.checkpoint if os.path.isfile(args.checkpoint) else os.path.join(args.checkpoint, 'checkpoint_best.pth')
else:
    ckpt_path = args.save_path + '/checkpoints/checkpoint_best.pth'
ckpt = _load_checkpoint_state_dict(ckpt_path)
model_variant = _infer_omnifusion_variant(ckpt)
model_cls = single_spherical_fusion if model_variant == "single" else iterative_spherical_fusion
network = model_cls(nrows=nrows, npatches=npatches_dict[nrows], patch_size=patch_size, fov=fov)
network = convert_model(network)
# parallel on multi gpu
network = nn.DataParallel(network)
network.load_state_dict(ckpt)
network.cuda()
use_amp = bool(args.amp) and args.cuda

#----------------------------------------------------------
print('## patch size:', patch_size) 
print('## fov:', args.fov)
print('## batch size:', args.batch_size)
print('## AMP enabled:', use_amp)
print('## model variant:', model_variant)
print('## Number of first model parameters: {}'.format(sum([p.data.nelement() for p in network.parameters() if p.requires_grad is True])))
#--------------------------------------------------



class AverageMeter(object):
    """Computes and stores the average and current value"""
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

    def to_dict(self):
        return {'val' : self.val,
            'sum' : self.sum,
            'count' : self.count,
            'avg' : self.avg}

    def from_dict(self, meter_dict):
        self.val = meter_dict['val']
        self.sum = meter_dict['sum']
        self.count = meter_dict['count']
        self.avg = meter_dict['avg']
        

def compute_eval_metrics(output, gt, depth_mask):
        '''
        Computes metrics used to evaluate the model
        '''
        evaluator.compute_eval_metrics(gt, output, depth_mask)
 
 
abs_rel_error_meter = AverageMeter()
sq_rel_error_meter = AverageMeter()
lin_rms_sq_error_meter = AverageMeter()
log_rms_sq_error_meter = AverageMeter()
d1_inlier_meter = AverageMeter()
d2_inlier_meter = AverageMeter()
d3_inlier_meter = AverageMeter()

# Main Function ---------------------------------------------------------------------------------------------
def main():
    global_step = 0
    global_val = 0
    network.eval()
    pbar = tqdm(val_dataloader, total=len(val_dataloader))
    pbar.set_description("Testing")
    for batch_idx, (rgb, depth, mask) in enumerate(pbar):
        bs, _, h, w = rgb.shape
        rgb, depth, mask = rgb.cuda(), depth.cuda(), mask.cuda()
        
        with torch.no_grad():
            with autocast(enabled=use_amp):
                if model_variant == "iterative":
                    equi_outputs_list = network(rgb, iter=iters)
                    equi_outputs = equi_outputs_list[-1]
                else:
                    equi_outputs = network(rgb)
            equi_outputs = equi_outputs.float()
            if pred_dir is not None:
                sample_ids = sample_ids_from_pairs(
                    getattr(val_dataloader.dataset, "image_list", None),
                    batch_idx * val_dataloader.batch_size,
                    bs,
                )
                save_prediction_batch(equi_outputs, pred_dir, sample_ids)
            error = torch.abs(depth - equi_outputs) * mask
            error[error < 0.1] = 0
                    
            compute_eval_metrics(equi_outputs, depth, mask)
            pbar.set_postfix({
                'abs_rel': '{:.4f}'.format(evaluator.metrics["err/abs_rel"].avg.item()),
                'rms': '{:.4f}'.format(evaluator.metrics["err/rms"].avg.item()),
            })
            if batch_idx % 20 == 0:
                rgb_img = rgb.detach().cpu().numpy()
                depth_prediction = equi_outputs.detach().cpu().numpy()
                equi_gt = depth.detach().cpu().numpy()
                error_img = error.detach().cpu().numpy()
                depth_prediction[depth_prediction > valid_max_depth_meters] = 0

                # Save raw 3D point clouds only for visualized batches.
                coords = np.stack(np.meshgrid(range(w), range(h)), -1)
                coords = np.reshape(coords, [-1, 2])
                coords += 1
                uv = coords2uv(coords, w, h)
                xyz = uv2xyz(uv)
                xyz = torch.from_numpy(xyz).to(rgb.device)
                xyz = xyz.unsqueeze(0).repeat(bs, 1, 1)
                gtxyz = xyz * depth.reshape(bs, w*h, 1)
                predxyz = xyz * equi_outputs.reshape(bs, w*h, 1)
                gtxyz = gtxyz.detach().cpu().numpy()
                predxyz = predxyz.detach().cpu().numpy()

                rgb_img = rgb_img[0, :, :, :].transpose(1, 2, 0)
                depth_pred_img = depth_prediction[0, 0, :, :]
                depth_gt_img = equi_gt[0, 0, :, :]
                error_img = error_img[0, 0, :, :] 
                gtxyz_np = predxyz[0, ...]
                predxyz_np = predxyz[0, ...]
                rgb_u8 = np.clip(rgb_img * 255.0, 0, 255).astype(np.uint8)
                cv2.imwrite('{}/test_equi_rgb_{}.png'.format(result_view_dir, batch_idx),
                            rgb_u8)
                plot.imsave('{}/test_equi_pred_{}.png'.format(result_view_dir, batch_idx),
                            depth_pred_img, cmap="jet")
                plot.imsave('{}/test_equi_gt_{}.png'.format(result_view_dir, batch_idx),
                            depth_gt_img, cmap="jet")
                plot.imsave('{}/test_error_{}.png'.format(result_view_dir, batch_idx),
                            error_img, cmap="jet")
                rgb_ply = np.reshape(rgb_u8, (-1, 3))
                write_ply('{}/test_gt_{}'.format(result_view_dir, batch_idx), [gtxyz_np, rgb_ply], ['x', 'y', 'z', 'blue', 'green', 'red'])
                write_ply('{}/test_pred_{}'.format(result_view_dir, batch_idx), [predxyz_np, rgb_ply], ['x', 'y', 'z', 'blue', 'green', 'red'])
            
    evaluator.print(result_view_dir)
    print("Saved result to:", os.path.join(result_view_dir, "result.txt"))
    if pred_dir is not None:
        print("Saved predictions to:", pred_dir)

#----------------------------------------------------------------------------------

if __name__ == '__main__':
    main()
        
