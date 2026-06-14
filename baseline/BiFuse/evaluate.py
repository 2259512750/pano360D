from __future__ import print_function

import argparse
import os
import sys

import cv2
import numpy as np
from PIL import Image
import torch
from torch.utils import data
from torch.utils.data import DataLoader
from torchvision import transforms
import tqdm

import Utils
from models.FCRN import MyModel as ResNet

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from pano360d_eval import (
    compute_depth_metrics,
    dataset_depth_range,
    dataset_valid_depth_range,
    default_align_config,
    default_result_dir,
    sample_ids_from_pairs,
    save_prediction_batch,
)


def read_pairs(list_path):
    pairs = []
    with open(list_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 2:
                pairs.append(parts[:2])
    return pairs


def load_holicity_depth(path):
    raw = np.load(path)
    if isinstance(raw, np.lib.npyio.NpzFile):
        preferred = ("depth", "dpth", "arr_0", "data")
        key = next((k for k in preferred if k in raw.files), raw.files[0] if raw.files else None)
        if key is None:
            raise ValueError("Empty Holicity depth file: {}".format(path))
        depth = raw[key]
    else:
        depth = raw

    depth = np.asarray(depth)
    if depth.ndim == 3:
        if depth.shape[-1] == 1:
            depth = depth[..., 0]
        elif depth.shape[0] == 1:
            depth = depth[0]
        else:
            depth = depth[..., 0]
    if depth.ndim != 2:
        raise ValueError("Unsupported depth shape {}: {}".format(depth.shape, path))
    return np.nan_to_num(depth.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)


class PanoDepthDataset(data.Dataset):
    def __init__(self, root, list_path, dataset, height=512, width=1024, min_depth=0.1, max_depth=None):
        self.root = root
        self.pairs = read_pairs(list_path)
        self.dataset = dataset
        self.height = int(height)
        self.width = int(width)
        self.min_depth, self.max_depth = dataset_valid_depth_range(dataset, min_depth, max_depth)
        self.to_tensor = transforms.ToTensor()

    def __len__(self):
        return len(self.pairs)

    def read_depth(self, path):
        if self.dataset == "holicity":
            depth = load_holicity_depth(path)
        else:
            depth = cv2.imread(path, cv2.IMREAD_ANYDEPTH)
            if depth is None:
                raise FileNotFoundError("Could not read depth: {}".format(path))
            depth = depth.astype(np.float32)
            if self.dataset == "matterport3d":
                depth = depth / 4000.0
            elif self.dataset == "stanford2d3d":
                depth = np.where(depth == 65535, 0.0, depth / 512.0)
        return cv2.resize(depth, (self.width, self.height), interpolation=cv2.INTER_NEAREST)

    def __getitem__(self, idx):
        rgb_rel, depth_rel = self.pairs[idx]
        rgb_path = os.path.join(self.root, rgb_rel)
        depth_path = os.path.join(self.root, depth_rel)

        rgb = Image.open(rgb_path).convert("RGB")
        rgb = np.asarray(rgb, np.float32) / 255.0
        rgb = cv2.resize(rgb, (self.width, self.height), interpolation=cv2.INTER_AREA)
        depth = self.read_depth(depth_path)

        rgb = self.to_tensor(rgb)
        depth = torch.from_numpy(depth[None]).float()
        mask = (depth >= self.min_depth) & (depth <= self.max_depth) & torch.isfinite(depth)
        return {"rgb": rgb, "gt_depth": depth, "val_mask": mask}


def main(args):
    eval_min_depth, eval_max_depth = dataset_depth_range(args.dataset)
    valid_min_depth, valid_max_depth = dataset_valid_depth_range(args.dataset, args.min_depth, args.max_depth)
    median_align, align_mode, fit_min, fit_max = default_align_config(
        args.dataset,
        args.align_mode,
        enabled=not args.no_align,
    )
    dataset = PanoDepthDataset(
        args.data_path,
        args.list_path,
        args.dataset,
        height=args.height,
        width=args.width,
        min_depth=valid_min_depth,
        max_depth=valid_max_depth,
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=True, drop_last=False)
    result_dir = default_result_dir("BiFuse", args.dataset, __file__, args.result_root)
    pred_dir = os.path.join(result_dir, "preds") if args.save_preds else None

    # Most released BiFuse checkpoints are full state_dicts. Keep ImageNet
    # pretraining opt-in so offline servers do not try to download
    # resnet50-19c8e357.pth unless the checkpoint is known to be partial.
    model = ResNet(
        layers=50,
        decoder="upproj",
        output_size=None,
        in_channels=3,
        pretrained=args.imagenet_pretrained,
    ).cuda()
    saver = Utils.ModelSaver(args.checkpoint_dir)
    saver.LoadLatestModel(model, None)
    model.eval()

    metric_sum = torch.zeros(9)
    metric_count = 0
    with torch.no_grad():
        pbar = tqdm.tqdm(loader, desc="Evaluating BiFuse")
        for batch_idx, batch in enumerate(pbar):
            rgb = batch["rgb"].cuda(non_blocking=True)
            gt = batch["gt_depth"]
            mask = batch["val_mask"]
            _, _, pred = model(rgb)
            pred = pred.detach().cpu()
            if pred.shape[-2:] != gt.shape[-2:]:
                pred = torch.nn.functional.interpolate(pred, gt.shape[-2:], mode="bilinear", align_corners=False)
            if pred_dir is not None:
                sample_ids = sample_ids_from_pairs(dataset.pairs, batch_idx * args.batch_size, gt.shape[0])
                save_prediction_batch(pred, pred_dir, sample_ids)

            for i in range(gt.shape[0]):
                metrics = compute_depth_metrics(
                    gt[i],
                    pred[i],
                    mask[i],
                    median_align=median_align,
                    align_mode=align_mode,
                    min_depth=eval_min_depth,
                    max_depth=eval_max_depth,
                    align_fit_min_depth=fit_min,
                    align_fit_max_depth=fit_max,
                )
                metrics = torch.stack(metrics)
                if not torch.isfinite(metrics).all():
                    continue
                metric_sum += metrics.cpu()
                metric_count += 1

    if metric_count == 0:
        raise RuntimeError("No valid samples were evaluated.")

    avg = metric_sum / metric_count
    names = ["abs_", "abs_rel", "sq_rel", "rms", "log_rms", "log10", "a1", "a2", "a3"]
    print("Evaluated samples:", metric_count)
    print(("  {:>9} |" * len(names)).format(*names))
    print(("& {:9.5f} " * len(names)).format(*avg.tolist()))
    result_path = os.path.join(result_dir, "result.txt")
    with open(result_path, "w", encoding="utf-8") as f:
        print("Evaluated samples:", metric_count, file=f)
        print(("  {:>9} |" * len(names)).format(*names), file=f)
        print(("& {:9.5f} " * len(names)).format(*avg.tolist()), file=f)
    print("Saved result to:", result_path)
    if pred_dir is not None:
        print("Saved predictions to:", pred_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="BiFuse evaluator on pano360D split files")
    parser.add_argument("--dataset", required=True, choices=["matterport3d", "stanford2d3d", "holicity"])
    parser.add_argument("--data_path", required=True)
    parser.add_argument("--list_path", required=True)
    parser.add_argument("--checkpoint_dir", default="./save")
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--min_depth", type=float, default=None)
    parser.add_argument("--max_depth", type=float, default=None)
    parser.add_argument("--align_mode", default=None,
                        choices=["none", "median", "median_scale"])
    parser.add_argument("--no_align", action="store_true")
    parser.add_argument("--imagenet_pretrained", action="store_true",
                        help="initialize ResNet50 from ImageNet before loading a partial BiFuse checkpoint")
    parser.add_argument("--result_root", default=None,
                        help="Override result root. Defaults to baseline/result.")
    parser.add_argument("--save_preds", action="store_true",
                        help="Save resized raw prediction depth maps as .npy files.")
    main(parser.parse_args())
