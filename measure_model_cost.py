from __future__ import absolute_import, division, print_function

import argparse
import csv
import os
import time

import torch
import yaml
from torch.cuda.amp import autocast

import networks  # noqa: F401
import networks.fixed_panocrf  # noqa: F401
from networks.models import make


def disable_pretrained_downloads():
    try:
        import timm

        original_create_model = timm.create_model

        def create_model_no_pretrained(*args, **kwargs):
            kwargs["pretrained"] = False
            return original_create_model(*args, **kwargs)

        timm.create_model = create_model_no_pretrained
    except Exception:
        pass

    original_hub_load = torch.hub.load

    def hub_load_no_pretrained(repo_or_dir, model, *args, **kwargs):
        kwargs["pretrained"] = False
        try:
            import timm

            if isinstance(repo_or_dir, str) and "gen-efficientnet" in repo_or_dir:
                return timm.create_model(model, pretrained=False)
        except Exception:
            pass
        return original_hub_load(repo_or_dir, model, *args, **kwargs)

    torch.hub.load = hub_load_no_pretrained


def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def resolve_input_size(config, height=None, width=None):
    test_args = config.get("test_dataset", {}).get("args", {})
    height = int(height or test_args.get("height", 512))
    width = int(width or test_args.get("width", 1024))
    return height, width


def forward_once(model, model_name, equi, cube):
    if model_name in {"hybrid_panocrf", "fixed_panocrf", "searched_panocrf"}:
        return model(equi)
    return model(equi, cube)


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def measure_latency(model, model_name, equi, cube, warmup, iters, amp=False):
    device = equi.device
    use_amp = bool(amp) and device.type == "cuda"
    with torch.no_grad():
        for _ in range(warmup):
            with autocast(enabled=use_amp):
                forward_once(model, model_name, equi, cube)
        synchronize(device)
        start = time.perf_counter()
        for _ in range(iters):
            with autocast(enabled=use_amp):
                forward_once(model, model_name, equi, cube)
        synchronize(device)
        elapsed = time.perf_counter() - start
    latency_ms = elapsed * 1000.0 / max(iters, 1)
    fps = 1000.0 / latency_ms if latency_ms > 0 else 0.0
    return latency_ms, fps


def write_csv(path, row):
    dirname = os.path.dirname(path)
    if dirname:
        os.makedirs(dirname, exist_ok=True)
    exists = os.path.isfile(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def main():
    parser = argparse.ArgumentParser(description="Measure pano360D model params and pure-forward latency.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--height", type=int, default=None)
    parser.add_argument("--width", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--allow_pretrained_download", action="store_true")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    if not args.allow_pretrained_download:
        disable_pretrained_downloads()

    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.load(f, Loader=yaml.FullLoader)

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    height, width = resolve_input_size(config, args.height, args.width)
    model_name = config["model"]["name"]
    model = make(config["model"]).to(device).eval()
    total_params, trainable_params = count_params(model)

    equi = torch.randn(args.batch_size, 3, height, width, device=device)
    cube = torch.randn(args.batch_size, 3, height, width, device=device)
    latency_ms, fps = measure_latency(model, model_name, equi, cube, args.warmup, args.iters, args.amp)

    dataset_name = config.get("test_dataset", {}).get("name", "unknown")
    row = {
        "model": model_name,
        "dataset": dataset_name,
        "input_size": f"{height}x{width}",
        "batch_size": args.batch_size,
        "precision": "amp" if args.amp else "fp32",
        "device": str(device),
        "params_m": f"{total_params / 1e6:.4f}",
        "trainable_params_m": f"{trainable_params / 1e6:.4f}",
        "latency_ms": f"{latency_ms:.4f}",
        "fps": f"{fps:.4f}",
        "warmup": args.warmup,
        "iters": args.iters,
    }
    output = args.output or os.path.join("tmp", "model_cost", f"{model_name}_{dataset_name}.csv")
    write_csv(output, row)
    print(row)
    print("Saved cost result to:", output)


if __name__ == "__main__":
    main()
