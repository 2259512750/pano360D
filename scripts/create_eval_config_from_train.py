#!/usr/bin/env python3
"""Create an evaluate.py config from a training config and a checkpoint folder."""

from __future__ import annotations

import argparse
import copy
import os
from pathlib import Path

import yaml


DEFAULT_SPLIT_LISTS = {
    "matterport3d": {
        "train": "/workspace/ywz/pano360D/datasets/matterport3d_train.txt",
        "val": "/workspace/ywz/pano360D/datasets/matterport3d_val.txt",
        "test": "/workspace/ywz/pano360D/datasets/matterport3d_test.txt",
    },
    "stanford2d3d": {
        "train": "/workspace/ywz/pano360D/datasets/stanford2d3d_train.txt",
        "val": "/workspace/ywz/pano360D/datasets/stanford2d3d_val.txt",
        "test": "/workspace/ywz/pano360D/datasets/stanford2d3d_test.txt",
    },
    "structured3d": {
        "train": "/workspace/datasets/pano3d/splits_all/structured_train.txt",
        "val": "/workspace/datasets/pano3d/splits_all/structured_val.txt",
        "test": "/workspace/datasets/pano3d/splits_all/structured_val.txt",
    },
    "holicity": {
        "train": "/workspace/ywz/pano360D/datasets/holicity_train.txt",
        "val": "/workspace/ywz/pano360D/datasets/holicity_val.txt",
        "test": "/workspace/ywz/pano360D/datasets/holicity_val.txt",
    },
}


def make_eval_config(train_cfg, weights, split, save_dir, batch_size, num_workers, list_path):
    val_dataset = copy.deepcopy(train_cfg["val_dataset"])
    dataset_name = val_dataset["name"]
    val_dataset["args"]["augment_color"] = False
    val_dataset["args"]["augment_flip"] = False
    val_dataset["args"]["augment_rotation"] = False
    val_dataset["batch_size"] = int(batch_size)
    val_dataset["num_workers"] = int(num_workers)
    if list_path:
        val_dataset["list_path"] = list_path
    else:
        val_dataset["list_path"] = DEFAULT_SPLIT_LISTS.get(dataset_name, {}).get(split, val_dataset["list_path"])

    model_args = train_cfg.get("model", {}).get("args", {})
    min_depth = float(model_args.get("min_depth", 0.1))
    max_depth = float(model_args.get("max_depth", 10.0))

    eval_cfg = {
        "test_dataset": val_dataset,
        "model": copy.deepcopy(train_cfg["model"]),
        "eval_align": copy.deepcopy(train_cfg.get("eval_align", {"enabled": True, "mode": "scale_shift"})),
        "eval_tta": copy.deepcopy(train_cfg.get("eval_tta", {"enabled": False})),
        "postprocess": copy.deepcopy(train_cfg.get("postprocess", {})),
        "amp": bool(train_cfg.get("amp", True)),
        "load_weights_dir": weights,
        "eval_output": {
            "enabled": True,
            "save_dir": save_dir,
            "save_result": True,
            "save_preds": False,
            "save_depth_png": False,
            "depth_png_min": min_depth,
            "depth_png_max": max_depth,
            "depth_png_cmap": "turbo",
        },
    }
    if "eval_depth" in train_cfg:
        eval_cfg["eval_depth"] = copy.deepcopy(train_cfg["eval_depth"])
    return eval_cfg


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-config", required=True)
    parser.add_argument("--weights", required=True, help="Checkpoint folder, usually tmp/<exp>/best")
    parser.add_argument("--output", required=True)
    parser.add_argument("--split", choices=["train", "val", "test"], default="test")
    parser.add_argument("--list-path", default="", help="Optional explicit list path.")
    parser.add_argument("--save-dir", default="", help="Directory where evaluate.py writes result.txt.")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=4)
    args = parser.parse_args()

    with open(args.train_config, "r", encoding="utf-8") as f:
        train_cfg = yaml.load(f, Loader=yaml.FullLoader)

    output = Path(args.output)
    if not args.save_dir:
        stem = output.stem
        save_dir = os.path.join("./tmp", f"eval_{stem}")
    else:
        save_dir = args.save_dir

    eval_cfg = make_eval_config(
        train_cfg,
        weights=args.weights,
        split=args.split,
        save_dir=save_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        list_path=args.list_path,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as f:
        yaml.safe_dump(eval_cfg, f, sort_keys=False, allow_unicode=False)
    print(f"Wrote {output}")
    print(f"Eval output dir: {save_dir}")


if __name__ == "__main__":
    main()
