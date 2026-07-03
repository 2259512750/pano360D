#!/usr/bin/env python3
"""Measure Params and inference latency for a model config."""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from pathlib import Path

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _preconfigure_cuda_visible_devices():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--cpu", action="store_true")
    args, _ = parser.parse_known_args()
    if not args.cpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)


_preconfigure_cuda_visible_devices()

import torch


def disable_pretrained_downloads():
    """Avoid network access during architecture-only speed measurement."""
    try:
        import timm
    except Exception:
        timm = None

    if timm is not None:
        original_create_model = timm.create_model

        def create_model_no_pretrained(*args, **kwargs):
            kwargs["pretrained"] = False
            return original_create_model(*args, **kwargs)

        timm.create_model = create_model_no_pretrained

    original_hub_load = torch.hub.load

    def hub_load_no_pretrained(repo_or_dir, model, *args, **kwargs):
        kwargs["pretrained"] = False
        return original_hub_load(repo_or_dir, model, *args, **kwargs)

    torch.hub.load = hub_load_no_pretrained


def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def forward_once(model, dummy):
    outputs = model(dummy)
    if isinstance(outputs, dict):
        if "pred_depth" not in outputs:
            raise KeyError("Model output dict does not contain 'pred_depth'.")
        return outputs["pred_depth"]
    return outputs


def measure_latency(model, dummy, warmup=20, iters=100, amp=False):
    model.eval()
    device = dummy.device
    use_cuda = device.type == "cuda"
    if use_cuda:
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

    autocast_enabled = bool(amp and use_cuda)
    with torch.no_grad():
        for _ in range(int(warmup)):
            with torch.cuda.amp.autocast(enabled=autocast_enabled):
                _ = forward_once(model, dummy)
        if use_cuda:
            torch.cuda.synchronize()

        if use_cuda:
            starter = torch.cuda.Event(enable_timing=True)
            ender = torch.cuda.Event(enable_timing=True)
            starter.record()
            for _ in range(int(iters)):
                with torch.cuda.amp.autocast(enabled=autocast_enabled):
                    _ = forward_once(model, dummy)
            ender.record()
            torch.cuda.synchronize()
            return float(starter.elapsed_time(ender)) / float(iters)

        start = time.perf_counter()
        for _ in range(int(iters)):
            _ = forward_once(model, dummy)
        return (time.perf_counter() - start) * 1000.0 / float(iters)


def append_csv(path, row):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", default=None, help="Optional CSV path to append one row.")
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--height", type=int, default=None)
    parser.add_argument("--width", type=int, default=None)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument(
        "--allow-pretrained-downloads",
        action="store_true",
        help="Allow model constructors to download pretrained weights. Disabled by default because speed does not depend on weight values.",
    )
    args = parser.parse_args()

    if not args.allow_pretrained_downloads:
        disable_pretrained_downloads()

    import networks  # noqa: F401
    from networks.models import make

    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.load(f, Loader=yaml.FullLoader)

    dataset_cfg = config.get("val_dataset") or config.get("test_dataset") or config.get("train_dataset") or {}
    dataset_args = dataset_cfg.get("args", {}) or {}
    height = args.height or int(dataset_args["height"])
    width = args.width or int(dataset_args["width"])
    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    model = make(config["model"]).to(device)
    model.eval()
    dummy = torch.randn(args.batch_size, 3, height, width, device=device)

    total_params, trainable_params = count_params(model)
    if device.type == "cpu":
        latency_ms = float("nan")
        print("=> CPU detected: skipped latency because PanoLayer uses CUDA-only masks in this project.")
    else:
        latency_ms = measure_latency(model, dummy, warmup=args.warmup, iters=args.iters, amp=args.amp)
    row = {
        "config": args.config,
        "model": config["model"]["name"],
        "variant": Path(args.config).stem,
        "dataset": dataset_cfg.get("name", "-"),
        "input_size": f"{height}x{width}",
        "device": str(device),
        "batch_size": args.batch_size,
        "height": height,
        "width": width,
        "params_m": f"{total_params / 1e6:.6f}",
        "trainable_params_m": f"{trainable_params / 1e6:.6f}",
        "latency_ms": f"{latency_ms:.4f}",
        "fps": f"{1000.0 / latency_ms:.4f}" if latency_ms == latency_ms and latency_ms > 0 else "nan",
        "amp": bool(args.amp),
    }

    print("=== Model cost ===")
    for key, value in row.items():
        print(f"{key}: {value}")

    if args.output:
        append_csv(args.output, row)
        print(f"Appended: {args.output}")


if __name__ == "__main__":
    main()
