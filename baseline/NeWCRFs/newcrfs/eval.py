import torch
import torch.backends.cudnn as cudnn

import os, sys
import argparse
import numpy as np
from tqdm import tqdm

from utils import post_process_depth, flip_lr, compute_errors
from networks.NewCRFDepth import NewCRFDepth

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from pano360d_eval import (
    compute_depth_metrics,
    dataset_depth_range,
    dataset_valid_depth_range,
    default_align_config,
    default_result_dir,
    sample_id_from_path,
    save_prediction_batch,
)


def convert_arg_line_to_args(arg_line):
    for arg in arg_line.split():
        if not arg.strip():
            continue
        yield arg


parser = argparse.ArgumentParser(description='NeWCRFs PyTorch implementation.', fromfile_prefix_chars='@')
parser.convert_arg_line_to_args = convert_arg_line_to_args

parser.add_argument('--model_name',                type=str,   help='model name', default='newcrfs')
parser.add_argument('--encoder',                   type=str,   help='type of encoder, base07, large07', default='large07')
parser.add_argument('--checkpoint_path',           type=str,   help='path to a checkpoint to load', default='')

# Dataset
parser.add_argument('--dataset',                   type=str,   help='dataset to train on, kitti or nyu', default='nyu')
parser.add_argument('--pano_dataset',              type=str,   choices=['matterport3d', 'stanford2d3d', 'holicity'],
                    default='matterport3d', help='pano360D dataset name when --dataset pano360d')
parser.add_argument('--input_height',              type=int,   help='input height', default=480)
parser.add_argument('--input_width',               type=int,   help='input width',  default=640)
parser.add_argument('--max_depth',                 type=float, help='maximum depth in estimation', default=10)

# Preprocessing
parser.add_argument('--do_random_rotate',                      help='if set, will perform random rotation for augmentation', action='store_true')
parser.add_argument('--degree',                    type=float, help='random rotation maximum degree', default=2.5)
parser.add_argument('--do_kb_crop',                            help='if set, crop input images as kitti benchmark images', action='store_true')
parser.add_argument('--use_right',                             help='if set, will randomly use right images when train on KITTI', action='store_true')

# Eval
parser.add_argument('--data_path_eval',            type=str,   help='path to the data for evaluation', required=False)
parser.add_argument('--gt_path_eval',              type=str,   help='path to the groundtruth data for evaluation', required=False)
parser.add_argument('--filenames_file_eval',       type=str,   help='path to the filenames text file for evaluation', required=False)
parser.add_argument('--min_depth_eval',            type=float, help='minimum depth for evaluation', default=1e-3)
parser.add_argument('--max_depth_eval',            type=float, help='maximum depth for evaluation', default=80)
parser.add_argument('--eigen_crop',                            help='if set, crops according to Eigen NIPS14', action='store_true')
parser.add_argument('--garg_crop',                             help='if set, crops according to Garg  ECCV16', action='store_true')
parser.add_argument('--result_root',              type=str,   default=None,
                    help='Override result root. Defaults to baseline/result for pano360d eval.')
parser.add_argument('--save_preds',               action='store_true',
                    help='Save resized raw prediction depth maps as .npy files for pano360d eval.')


if sys.argv.__len__() == 2:
    arg_filename_with_prefix = '@' + sys.argv[1]
    args = parser.parse_args([arg_filename_with_prefix])
else:
    args = parser.parse_args()

if args.dataset == 'pano360d':
    pano_eval_min_depth, pano_eval_max_depth = dataset_depth_range(args.pano_dataset)
    pano_valid_min_depth, pano_valid_max_depth = dataset_valid_depth_range(args.pano_dataset)
    args.min_depth_eval = pano_eval_min_depth
    args.max_depth = pano_valid_max_depth
    args.max_depth_eval = pano_eval_max_depth
    args.min_depth_mask = pano_valid_min_depth
    args.max_depth_mask = pano_valid_max_depth

if args.dataset == 'kitti' or args.dataset == 'nyu' or args.dataset == 'pano360d':
    from dataloaders.dataloader import NewDataLoader
elif args.dataset == 'kittipred':
    from dataloaders.dataloader_kittipred import NewDataLoader


def eval(model, dataloader_eval, post_process=False):
    eval_measures = torch.zeros(10).cuda()
    pred_dir = None
    if args.dataset == 'pano360d' and args.save_preds:
        result_dir = default_result_dir('NeWCRFs', args.pano_dataset, __file__, args.result_root)
        pred_dir = os.path.join(result_dir, 'preds')
    for batch_idx, eval_sample_batched in enumerate(tqdm(dataloader_eval.data)):
        with torch.no_grad():
            image = torch.autograd.Variable(eval_sample_batched['image'].cuda())
            gt_depth = eval_sample_batched['depth']
            has_valid_depth = eval_sample_batched['has_valid_depth']
            if not has_valid_depth:
                # print('Invalid depth. continue.')
                continue

            pred_depth = model(image)
            if post_process:
                image_flipped = flip_lr(image)
                pred_depth_flipped = model(image_flipped)
                pred_depth = post_process_depth(pred_depth, pred_depth_flipped)

            pred_depth = pred_depth.cpu().numpy().squeeze()
            gt_depth = gt_depth.cpu().numpy().squeeze()
            if pred_dir is not None:
                sample_path = dataloader_eval.testing_samples.filenames[batch_idx]
                sample_id = sample_id_from_path(sample_path, batch_idx)
                save_prediction_batch(pred_depth, pred_dir, [sample_id])

        if args.do_kb_crop:
            height, width = gt_depth.shape
            top_margin = int(height - 352)
            left_margin = int((width - 1216) / 2)
            pred_depth_uncropped = np.zeros((height, width), dtype=np.float32)
            pred_depth_uncropped[top_margin:top_margin + 352, left_margin:left_margin + 1216] = pred_depth
            pred_depth = pred_depth_uncropped

        pred_depth[pred_depth < args.min_depth_eval] = args.min_depth_eval
        pred_depth[pred_depth > args.max_depth_eval] = args.max_depth_eval
        pred_depth[np.isinf(pred_depth)] = args.max_depth_eval
        pred_depth[np.isnan(pred_depth)] = args.min_depth_eval

        if args.dataset == 'pano360d':
            valid_mask = np.logical_and(gt_depth >= args.min_depth_mask, gt_depth <= args.max_depth_mask)
        else:
            valid_mask = np.logical_and(gt_depth >= args.min_depth_eval, gt_depth <= args.max_depth_eval)

        if args.garg_crop or args.eigen_crop:
            gt_height, gt_width = gt_depth.shape
            eval_mask = np.zeros(valid_mask.shape)

            if args.garg_crop:
                eval_mask[int(0.40810811 * gt_height):int(0.99189189 * gt_height), int(0.03594771 * gt_width):int(0.96405229 * gt_width)] = 1

            elif args.eigen_crop:
                if args.dataset == 'kitti':
                    eval_mask[int(0.3324324 * gt_height):int(0.91351351 * gt_height), int(0.0359477 * gt_width):int(0.96405229 * gt_width)] = 1
                elif args.dataset == 'nyu':
                    eval_mask[45:471, 41:601] = 1

            valid_mask = np.logical_and(valid_mask, eval_mask)

        median_align, align_mode, fit_min, fit_max = default_align_config(args.pano_dataset if args.dataset == 'pano360d' else args.dataset)
        measures = compute_depth_metrics(
            torch.from_numpy(gt_depth),
            torch.from_numpy(pred_depth),
            torch.from_numpy(valid_mask),
            median_align=median_align if args.dataset == 'pano360d' else False,
            align_mode=align_mode,
            min_depth=args.min_depth_eval,
            max_depth=args.max_depth_eval,
            align_fit_min_depth=fit_min,
            align_fit_max_depth=fit_max,
        )

        eval_measures[:9] += torch.stack(measures).cuda()
        eval_measures[9] += 1

    eval_measures_cpu = eval_measures.cpu()
    cnt = eval_measures_cpu[9].item()
    eval_measures_cpu /= cnt
    print('Computing errors for {} eval samples'.format(int(cnt)), ', post_process: ', post_process)
    print("{:>7}, {:>7}, {:>7}, {:>7}, {:>7}, {:>7}, {:>7}, {:>7}, {:>7}".format('abs_', 'abs_rel', 'sq_rel', 'rms',
                                                                                    'log_rms', 'log10', 'd1', 'd2',
                                                                                    'd3'))
    for i in range(8):
        print('{:7.4f}, '.format(eval_measures_cpu[i]), end='')
    print('{:7.4f}'.format(eval_measures_cpu[8]))
    if args.dataset == 'pano360d':
        result_dir = default_result_dir('NeWCRFs', args.pano_dataset, __file__, args.result_root)
        result_path = os.path.join(result_dir, 'result.txt')
        names = ['abs_', 'abs_rel', 'sq_rel', 'rms', 'log_rms', 'log10', 'a1', 'a2', 'a3']
        with open(result_path, 'w', encoding='utf-8') as f:
            print('Computing errors for {} eval samples, post_process: {}'.format(int(cnt), post_process), file=f)
            print("{:>7}, {:>7}, {:>7}, {:>7}, {:>7}, {:>7}, {:>7}, {:>7}, {:>7}".format(*names), file=f)
            print(('{:7.4f}, ' * 8 + '{:7.4f}').format(*eval_measures_cpu[:9].tolist()), file=f)
        print('Saved result to:', result_path)
        if pred_dir is not None:
            print('Saved predictions to:', pred_dir)
    return eval_measures_cpu


def main_worker(args):

    # CRF model
    model = NewCRFDepth(version=args.encoder, inv_depth=False, max_depth=args.max_depth, pretrained=None)
    model.train()

    num_params = sum([np.prod(p.size()) for p in model.parameters()])
    print("== Total number of parameters: {}".format(num_params))

    num_params_update = sum([np.prod(p.shape) for p in model.parameters() if p.requires_grad])
    print("== Total number of learning parameters: {}".format(num_params_update))

    model = torch.nn.DataParallel(model)
    model.cuda()

    print("== Model Initialized")

    if args.checkpoint_path != '':
        if os.path.isfile(args.checkpoint_path):
            print("== Loading checkpoint '{}'".format(args.checkpoint_path))
            checkpoint = torch.load(args.checkpoint_path, map_location='cpu')
            model.load_state_dict(checkpoint['model'])
            print("== Loaded checkpoint '{}'".format(args.checkpoint_path))
            del checkpoint
        else:
            print("== No checkpoint found at '{}'".format(args.checkpoint_path))

    cudnn.benchmark = True

    dataloader_eval = NewDataLoader(args, 'online_eval')

    # ===== Evaluation ======
    model.eval()
    with torch.no_grad():
        eval_measures = eval(model, dataloader_eval, post_process=True)


def main():
    torch.cuda.empty_cache()
    args.distributed = False
    ngpus_per_node = torch.cuda.device_count()
    if ngpus_per_node > 1:
        print("This machine has more than 1 gpu. Please set \'CUDA_VISIBLE_DEVICES=0\'")
        return -1
    
    main_worker(args)


if __name__ == '__main__':
    main()
