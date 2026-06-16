from __future__ import print_function
import argparse
import os
import sys
import random
import torch
import torch.nn as nn
import torch.nn.parallel
import torch.optim as optim
import torch.nn.functional as F
from torch.cuda.amp import autocast, GradScaler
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
from model.spherical_model import spherical_fusion
#from model.spherical_fusion import *
from ply import write_ply
import csv
from util import *
import shutil
import torchvision.utils as vutils 

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from pano360d_eval import Evaluator, dataset_depth_range, dataset_valid_depth_range, default_align_config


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
parser.add_argument('--testfile', default='/workspace/ywz/pano360D/datasets/stanford2d3d_val.txt',
                    help='validation file name')
parser.add_argument('--epochs', type=int, default=100,
                    help='number of epochs to train')
parser.add_argument('--batch', type=int, default=8,
                    help='number of batch to train')
parser.add_argument('--val_batch', type=int, default=48,
                    help='validation batch size')
parser.add_argument('--visualize_interval', type=int, default=20,
                    help='number of batch to train')
parser.add_argument('--val_interval', type=int, default=1,
                    help='validate every N epochs')
parser.add_argument('--best_metric', default='err/abs_rel',
                    help='validation metric used to save checkpoint_best.pth')
parser.add_argument('--patchsize', type=parse_patchsize, default=(128, 128),
                    help='patch size')
parser.add_argument('--lr', type=float, default=1e-4,
                    help='initial learning rate')
parser.add_argument('--amp', dest='amp', action='store_true', default=True,
                    help='enable CUDA automatic mixed precision')
parser.add_argument('--no_amp', dest='amp', action='store_false',
                    help='disable CUDA automatic mixed precision')
parser.add_argument('--fov', type=float, default=80,
                    help='field of view')
parser.add_argument('--nrows', type=int, default=4,
                    help='number of rows, options are 3, 4, 5, 6')
parser.add_argument('--confidence', action='store_true', default=True,
                    help='use confidence map or not')
parser.add_argument('--checkpoint', default= None,
                    help='load checkpoint path')
parser.add_argument('--save_checkpoint', default='checkpoints',
                    help='save checkpoint path')
parser.add_argument('--save_path', default='./results/stanford/512x1024/resnet34/visualize_point_1_iter',
                    help='save checkpoint path')                    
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


# Save Checkpoint -------------------------------------------------------------
if not os.path.isdir(args.save_path):
    os.makedirs(args.save_path)
else:
    shutil.rmtree(args.save_path)    
if not os.path.isdir(os.path.join(args.save_path, args.save_checkpoint)):
    os.makedirs(os.path.join(args.save_path, args.save_checkpoint))
    
# result visualize Path -----------------------
writer_path = os.path.join(args.save_path,args.tensorboard_path)
if not os.path.isdir(writer_path):
    os.makedirs(writer_path)
writer = SummaryWriter(log_dir=writer_path) 

result_view_dir = args.save_path  
shutil.copy('train_erp_depth.py', result_view_dir)
shutil.copy('model/spherical_model.py', result_view_dir)
#shutil.copy('model/spherical_model_iterative.py', result_view_dir)
#if os.path.exists('grid'):
#    shutil.rmtree('grid')
#-----------------------------------------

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
batch_size = args.batch
val_batch_size = args.val_batch
visualize_interval = args.visualize_interval
init_lr = args.lr
fov = (args.fov, args.fov)#(48, 48)
patch_size = args.patchsize
nrows = args.nrows
npatches_dict = {3:10, 4:18, 5:26, 6:46}
#-------------------------------------------------------------------
#data loaders
train_dataloader = torch.utils.data.DataLoader(
	dataset=Dataset(
        rotate=True, 
        flip=True,
		root_path=input_dir, 
		path_to_img_list=train_file_list,
        dataset=args.dataset),
	batch_size=batch_size,
	shuffle=True,
	num_workers=8,
	drop_last=True)

val_dataloader = torch.utils.data.DataLoader(
	dataset=Dataset(
		root_path=input_dir, 
	path_to_img_list=val_file_list,
        dataset=args.dataset),
	batch_size=val_batch_size,
	shuffle=False,
	num_workers=8,
	drop_last=False)


#----------------------------------------------------------
#first network, coarse depth estimation
# option 1, resnet 360 
num_gpu = torch.cuda.device_count()
network = spherical_fusion(nrows=nrows, npatches=npatches_dict[nrows], patch_size=patch_size, fov=fov)
network = convert_model(network)

# parallel on multi gpu
network = nn.DataParallel(network)
network.cuda()
use_amp = bool(args.amp) and args.cuda
scaler = GradScaler(enabled=use_amp)

#----------------------------------------------------------

print('## Batch size: {}'.format(batch_size))
print('## validation batch size: {}'.format(val_batch_size))
print('## learning rate: {}'.format(init_lr))  
print('## AMP enabled:', use_amp)
print('## patch size:', patch_size) 
print('## fov:', args.fov)
print('## validation interval:', args.val_interval)
print('## best checkpoint metric:', args.best_metric)
print('## Number of first model parameters: {}'.format(sum([p.data.nelement() for p in network.parameters() if p.requires_grad is True])))
#--------------------------------------------------

# Optimizer ----------
optimizer = optim.AdamW(list(network.parameters()), 
        lr=init_lr, betas=(0.9, 0.999), weight_decay=0.01)

#scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.5)   
#scheduler = optim.lr_scheduler.MultiStepLR(optimizer, milestones=[5, 10, 20], gamma=0.2) 
#scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=2, T_mult=2, eta_min=1e-6, last_epoch=-1)
scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=5, T_mult=2, eta_min=1e-6, last_epoch=-1)
#---------------------
    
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
        
abs_rel_error_meter = AverageMeter()
sq_rel_error_meter = AverageMeter()
lin_rms_sq_error_meter = AverageMeter()
log_rms_sq_error_meter = AverageMeter()
d1_inlier_meter = AverageMeter()
d2_inlier_meter = AverageMeter()
d3_inlier_meter = AverageMeter()

def compute_eval_metrics(output, gt, depth_mask):
        '''
        Computes metrics used to evaluate the model
        '''
        evaluator.compute_eval_metrics(gt, output, depth_mask)


# Main Function ---------------------------------------------------------------------------------------------
def main():

    global_step = 0
    global_val = 0
    # save the evaluation results into a csv file
    csv_filename = os.path.join(result_view_dir, 'logs/result_log.csv')
    fields = ['epoch', 'Abs Rel', 'Sq Rel', 'Lin RMSE', 'log RMSE', 'D1', 'D2', 'D3' , 'lr']
    csvfile = open(csv_filename, 'w', newline='')
    with csvfile:
        csvwriter = csv.writer(csvfile)  
        csvwriter.writerow(fields) 

    # Start Training ---------------------------------------------------------
    start_full_time = time.time()
    min_error = float("inf")
    for epoch in range(1, args.epochs+1):
        print('---------------Train Epoch', epoch, '----------------')
        total_train_loss = 0
        total_depth_loss = 0

        #-------------------------------
        network.train()
        # Train --------------------------------------------------------------------------------------------------
        train_pbar = tqdm(train_dataloader, total=len(train_dataloader))
        train_pbar.set_description('Training Epoch_{}'.format(epoch))
        for batch_idx, (rgb, depth, mask) in enumerate(train_pbar):
            optimizer.zero_grad()
            bs, _, h, w = rgb.shape
            rgb, depth, mask = rgb.cuda(), depth.cuda(), mask.cuda()           
            
            with autocast(enabled=use_amp):
                equi_outputs = network(rgb)

                attention_weights = torch.ones_like(mask, dtype=torch.float32, device=mask.device)
                depth_loss = L.direct.calculate_berhu_loss(equi_outputs, depth,                
                   mask=mask, weights=attention_weights)      
                #gt_normal = depth2normal_gpu(depth)
                #pred_normal = depth2normal_gpu(equi_outputs)           
                #normal_loss = 1 - torch.mean(torch.sum((pred_normal * gt_normal * mask), dim=[1, 2, 3], keepdim=True) / mask.sum())
                #gt_grad = imgrad_yx(depth)
                #pred_grad = imgrad_yx(equi_outputs)
                #grad_loss = L.direct.calculate_l1_loss(pred_grad, gt_grad, mask)
                loss = depth_loss #+ normal_loss * 0.2 + grad_loss * 0.05

            if batch_idx % visualize_interval == 0:
                error = torch.abs(depth - equi_outputs) * mask
                error[error < 0.1] = 0
                writer.add_image('RGB', vutils.make_grid(rgb[:2, [2,1,0], :, :].data, nrow=4, normalize=True), global_step)
                writer.add_image('depth gt', colorize(vutils.make_grid(depth[:2, ...].data, nrow=4, normalize=False)), global_step)
                writer.add_image('depth pred', colorize(vutils.make_grid(equi_outputs[:2, ...].data, nrow=4, normalize=False)), global_step)
                writer.add_image('error', colorize(vutils.make_grid(error[:2, ...].data, nrow=4, normalize=False)), global_step) 
                #writer.add_image('normal', vutils.make_grid(pred_normal[:2, ...].data, nrow=4, normalize=True), batch_idx)
                #writer.add_image('normal gt', vutils.make_grid(gt_normal[:2, ...].data, nrow=4, normalize=True), batch_idx)
                #writer.add_image('confidence mask', colorize(vutils.make_grid(weight[:8, ...].data, nrow=4, normalize=False)), batch_idx) 
                #writer.add_image('weight', colorize(vutils.make_grid(zero_weight[:4, ...].data, nrow=4, normalize=False)), batch_idx) 
                #writer.add_image('depth coarse', colorize(vutils.make_grid(coarse_outputs[:2, ...].data, nrow=4, normalize=False)), batch_idx)    
            
            scaler.scale(loss).backward()
            #torch.nn.utils.clip_grad_norm_(network.parameters(), 0.5)
            scaler.step(optimizer)
            scaler.update()
            #scheduler.step()
            total_train_loss += loss.item()
            total_depth_loss += depth_loss.item()
            #total_normal_loss += normal_loss.item()*0.2
            #total_grad_loss += grad_loss.item()*0.05
            global_step += 1
            train_pbar.set_postfix({
                'loss': '{:.4f}'.format(total_train_loss / (batch_idx + 1)),
                'depth': '{:.4f}'.format(total_depth_loss / (batch_idx + 1)),
                'lr': '{:.2e}'.format(optimizer.param_groups[0]['lr']),
            })


        print('Train Epoch_{}: loss={:.4f}, depth_loss={:.4f}, lr={:.8f}'.format(
            epoch,
            total_train_loss / max(1, len(train_dataloader)),
            total_depth_loss / max(1, len(train_dataloader)),
            optimizer.param_groups[0]['lr'],
        ))
        torch.save(network.state_dict(), os.path.join(args.save_path, args.save_checkpoint)+'/checkpoint_latest.pth')
        #-----------------------------------------------------------------------------
        scheduler.step()
        # Valid ----------------------------------------------------------------------------------------------------
        if epoch % max(1, args.val_interval) == 0:
            network.eval()
            evaluator.reset_eval_metrics()
            val_pbar = tqdm(val_dataloader, total=len(val_dataloader))
            val_pbar.set_description('Validating Epoch_{}'.format(epoch))
            for batch_idx, (rgb, depth, mask) in enumerate(val_pbar):
                bs, _, h, w = rgb.shape
                rgb, depth, mask = rgb.cuda(), depth.cuda(), mask.cuda()
        

                with torch.no_grad():
                    with autocast(enabled=use_amp):
                        equi_outputs = network(rgb)
                    equi_outputs = equi_outputs.float()
                    error = torch.abs(depth - equi_outputs) * mask
                    error[error < 0.1] = 0
                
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
                #equi_mask *= mask            
                compute_eval_metrics(equi_outputs, depth, mask)
                if "err/abs_rel" in evaluator.metrics and "err/rms" in evaluator.metrics:
                    val_pbar.set_postfix({
                        'abs_rel': '{:.4f}'.format(evaluator.metrics["err/abs_rel"].avg.item()),
                        'rms': '{:.4f}'.format(evaluator.metrics["err/rms"].avg.item()),
                    })

                global_val+=1
                #------------
            evaluator.print()
            val_abs = evaluator.metrics["err/abs_rel"].avg
            val_sq = evaluator.metrics["err/sq_rel"].avg
            val_rms = evaluator.metrics["err/rms"].avg
            val_log_rms = evaluator.metrics["err/log_rms"].avg
            val_a1 = evaluator.metrics["acc/a1"].avg
            val_a2 = evaluator.metrics["acc/a2"].avg
            val_a3 = evaluator.metrics["acc/a3"].avg
            row = [epoch, '{:.4f}'.format(val_abs.item()), 
                '{:.4f}'.format(val_sq.item()), 
                '{:.4f}'.format(val_rms.item()),
                '{:.4f}'.format(val_log_rms.item()), 
                '{:.4f}'.format(val_a1.item()), 
                '{:.4f}'.format(val_a2.item()), 
                '{:.4f}'.format(val_a3.item()),
                '{:.8f}'.format(optimizer.param_groups[0]['lr'])]
            with open(csv_filename, 'a', newline='') as csvfile:
                csvwriter = csv.writer(csvfile)  
                csvwriter.writerow(row)
            writer.add_scalar('abs rel', val_abs, epoch)
            writer.add_scalar('log rmse', val_log_rms, epoch)
            writer.add_scalar('sq rel', val_sq, epoch)
            writer.add_scalar('rms', val_rms, epoch)
            writer.add_scalar('a1', val_a1, epoch)
            writer.add_scalar('a2', val_a2, epoch)
            writer.add_scalar('a3', val_a3, epoch)
            if args.best_metric not in evaluator.metrics:
                raise KeyError('Unknown best metric {}. Available metrics: {}'.format(
                    args.best_metric, list(evaluator.metrics.keys())
                ))
            val_score = evaluator.metrics[args.best_metric].avg.item()
            if val_score < min_error:
                min_error = val_score
                torch.save(network.state_dict(), os.path.join(args.save_path, args.save_checkpoint)+'/checkpoint_best.pth')
                print('Saved new best checkpoint at epoch {} with {}={:.5f}'.format(
                    epoch, args.best_metric, min_error
                ))
        
    # End Training
    print("Training Ended")
    print('full training time = %.2f HR' %((time.time() - start_full_time)/3600))
    writer.close()
#----------------------------------------------------------------------------------

if __name__ == '__main__':
    main()
        
