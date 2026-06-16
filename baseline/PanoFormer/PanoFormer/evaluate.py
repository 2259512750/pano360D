from __future__ import absolute_import, division, print_function

import argparse
import glob
import os

import numpy as np
import torch
from torch.cuda.amp import autocast
from torch.utils.data import DataLoader
import tqdm

from holicity import Holicity
from matterport3d import Matterport3D
from metrics import Evaluator
from network.model import Panoformer
from stanford2d3d import Stanford2D3D
from metrics import (
    dataset_depth_range,
    dataset_valid_depth_range,
    default_align_config,
    default_result_dir,
    sample_ids_from_pairs,
    save_prediction_batch,
)


def resolve_model_path(weights_dir):
    weights_dir = os.path.expanduser(weights_dir)
    if os.path.isfile(weights_dir):
        return weights_dir

    candidates = [
        os.path.join(weights_dir, "model.pth"),
        os.path.join(weights_dir, "models", "best", "model.pth"),
    ]
    candidates.extend(sorted(glob.glob(os.path.join(weights_dir, "models", "weights_*", "model.pth"))))
    for path in candidates:
        if os.path.isfile(path):
            return path

    available = sorted(glob.glob(os.path.join(weights_dir, "**", "model.pth"), recursive=True))
    message = ["Cannot find checkpoint under: {}".format(weights_dir)]
    if available:
        message.append("Available model.pth files:")
        message.extend("  {}".format(path) for path in available[:20])
        if len(available) > 20:
            message.append("  ... {} more".format(len(available) - 20))
    else:
        message.append("No model.pth files found under this path.")
    raise FileNotFoundError("\n".join(message))


def load_model(model, weights_dir):
    model_path = resolve_model_path(weights_dir)

    checkpoint = torch.load(model_path, map_location="cpu")
    if isinstance(checkpoint, dict) and "model" in checkpoint and isinstance(checkpoint["model"], dict):
        checkpoint = checkpoint["model"]

    model_dict = model.state_dict()
    pretrained = {}
    unexpected = []
    for key, value in checkpoint.items():
        clean_key = key[7:] if key.startswith("module.") else key
        if clean_key in model_dict and getattr(value, "shape", None) == model_dict[clean_key].shape:
            pretrained[clean_key] = value
        else:
            unexpected.append(key)

    missing = [key for key in model_dict if key not in pretrained]
    print("Loaded {} keys from {}".format(len(pretrained), model_path))
    print("Missing keys: {} | unexpected/incompatible keys: {}".format(len(missing), len(unexpected)))

    model_dict.update(pretrained)
    model.load_state_dict(model_dict)


def main(args):
    if torch.cuda.is_available():
        logical_gpu = 0 if args.gpu_device is None else int(args.gpu_device)
        device = torch.device("cuda:{}".format(logical_gpu))
    else:
        device = torch.device("cpu")

    datasets = {
        "matterport3d": Matterport3D,
        "stanford2d3d": Stanford2D3D,
        "holicity": Holicity,
    }
    min_depth, max_depth = dataset_valid_depth_range(args.dataset, args.min_depth, args.max_depth)
    eval_min_depth, eval_max_depth = dataset_depth_range(args.dataset)
    dataset = datasets[args.dataset](
        args.data_path,
        args.list_path,
        args.height,
        args.width,
        True,
        True,
        True,
        is_training=False,
        min_depth=min_depth,
        max_depth=max_depth,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=False,
    )
    print("Num. of test samples: {}".format(len(dataset)))

    if args.width != args.height * 2:
        raise ValueError("PanoFormer expects equirectangular inputs with width = 2 * height.")
    if args.height % 32 != 0 or args.width % 32 != 0:
        raise ValueError("PanoFormer input height/width must be divisible by 32.")

    use_amp = bool(args.amp) and device.type == "cuda"
    print("Evaluation device:", device)
    print("AMP enabled:", use_amp)
    model = Panoformer(img_size=args.height // 2).to(device)
    load_model(model, args.load_weights_dir)
    model.eval()

    median_align, align_mode, fit_min, fit_max = default_align_config(
        args.dataset,
        args.align_mode,
        enabled=not args.no_align,
    )
    evaluator = Evaluator(
        median_align=median_align,
        align_mode=align_mode,
        min_depth=eval_min_depth,
        max_depth=eval_max_depth,
        align_fit_min_depth=fit_min,
        align_fit_max_depth=fit_max,
    )
    evaluator.reset_eval_metrics()
    result_dir = default_result_dir("PanoFormer", args.dataset, __file__, args.result_root)
    pred_dir = os.path.join(result_dir, "preds") if args.save_preds else None

    with torch.no_grad():
        pbar = tqdm.tqdm(loader)
        pbar.set_description("Testing")
        for batch_idx, inputs in enumerate(pbar):
            equi_inputs = inputs["normalized_rgb"].to(device, non_blocking=True)
            with autocast(enabled=use_amp):
                outputs = model(equi_inputs)
            raw_pred_depth = outputs["pred_depth"].detach().float().cpu()
            if pred_dir is not None:
                sample_ids = sample_ids_from_pairs(
                    getattr(dataset, "rgb_depth_list", None),
                    batch_idx * args.batch_size,
                    raw_pred_depth.shape[0],
                )
                save_prediction_batch(raw_pred_depth, pred_dir, sample_ids)
            pred_depth = raw_pred_depth * inputs["val_mask"]
            gt_depth = inputs["gt_depth"] * inputs["val_mask"]
            mask = inputs["val_mask"]
            for i in range(gt_depth.shape[0]):
                evaluator.compute_eval_metrics(gt_depth[i:i + 1], pred_depth[i:i + 1], mask[i:i + 1])

    evaluator.print(result_dir)
    print("Saved result to:", os.path.join(result_dir, "result.txt"))
    if pred_dir is not None:
        print("Saved predictions to:", pred_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PanoFormer pano360D-style evaluation")
    parser.add_argument("--dataset", default="matterport3d", choices=["matterport3d", "stanford2d3d", "holicity"])
    parser.add_argument("--data_path", required=True, help="dataset root path")
    parser.add_argument("--list_path", required=True, help="evaluation split file")
    parser.add_argument("--load_weights_dir", required=True, help="folder containing model.pth")
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--gpu_device", type=int, default=None,
                        help="logical GPU id among CUDA_VISIBLE_DEVICES; default uses cuda:0")
    parser.add_argument("--min_depth", type=float, default=None)
    parser.add_argument("--max_depth", type=float, default=None)
    parser.add_argument("--align_mode", default=None,
                        choices=["none", "median", "median_scale"])
    parser.add_argument("--no_align", action="store_true")
    parser.add_argument("--median_align", action="store_true",
                        help="Deprecated; alignment is controlled by --align_mode/--no_align.")
    parser.add_argument("--result_root", default=None,
                        help="Override result root. Defaults to baseline/result.")
    parser.add_argument("--save_preds", action="store_true",
                        help="Save resized raw prediction depth maps as .npy files.")
    parser.add_argument("--amp", dest="amp", action="store_true", default=True,
                        help="enable CUDA automatic mixed precision during evaluation")
    parser.add_argument("--no_amp", dest="amp", action="store_false",
                        help="disable CUDA automatic mixed precision during evaluation")
    main(parser.parse_args())
