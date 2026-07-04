from __future__ import absolute_import, division, print_function

import argparse
import contextlib
import csv
import os
import time

import torch
import torch.nn as nn
import yaml

try:
    from torch.cuda.amp import autocast
except ImportError:
    @contextlib.contextmanager
    def autocast(enabled=True):
        yield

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


class ForwardWrapper(nn.Module):
    def __init__(self, model, model_name):
        super().__init__()
        self.model = model
        self.model_name = model_name

    def forward(self, equi, cube):
        return forward_once(self.model, self.model_name, equi, cube)


def measure_flops(model, model_name, equi, cube):
    try:
        from thop import profile
    except ImportError:
        return None, None, "thop_not_installed"

    wrapper = ForwardWrapper(model, model_name).eval()
    try:
        with torch.no_grad():
            macs, _ = profile(wrapper, inputs=(equi, cube), verbose=False)
    except Exception as exc:
        return None, None, f"failed:{type(exc).__name__}:{exc}"

    macs_g = float(macs) / 1e9
    flops_g = macs_g * 2.0
    return macs_g, flops_g, "ok"


def write_csv(path, row):
    dirname = os.path.dirname(path)
    if dirname:
        os.makedirs(dirname, exist_ok=True)
    fieldnames = list(row.keys())
    rows = []
    if os.path.isfile(path):
        with open(path, "r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            old_fields = reader.fieldnames or []
            rows = list(reader)
        if old_fields != fieldnames:
            for old_row in rows:
                for key in fieldnames:
                    old_row.setdefault(key, "")
            mode = "w"
        else:
            mode = "a"
    else:
        mode = "w"

    with open(path, mode, newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        if mode == "w":
            writer.writeheader()
            for old_row in rows:
                writer.writerow(old_row)
        writer.writerow(row)


def resolve_device(name, fallback="cpu"):
    if name == "cuda" and not torch.cuda.is_available():
        return torch.device(fallback)
    return torch.device(name)


def move_model(model, device):
    try:
        return model.to(device), "ok"
    except RuntimeError as exc:
        if device.type == "cuda" and "out of memory" in str(exc).lower():
            torch.cuda.empty_cache()
        return model, f"failed:{type(exc).__name__}:{exc}"


def build_model_from_config(config):
    return make(config["model"]).eval()


def override_arch_path(config, arch_path):
    if arch_path is None:
        return
    model_args = config.setdefault("model", {}).setdefault("args", {})
    model_args["arch_path"] = arch_path


def main():
    parser = argparse.ArgumentParser(description="Measure pano360D model params and pure-forward latency.")
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--arch_path",
        default=None,
        help="Override model.args.arch_path, useful for measuring arch_small/base/large with one test config.",
    )
    parser.add_argument("--height", type=int, default=None)
    parser.add_argument("--width", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--flops_device", default="cuda",
                        help="Device for THOP MACs/FLOPs profiling. Main pano layers use CUDA-only helpers.")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--allow_pretrained_download", action="store_true")
    parser.add_argument("--skip_flops", action="store_true",
                        help="Skip THOP MACs/FLOPs profiling and only measure params/latency.")
    parser.add_argument("--skip_latency", action="store_true",
                        help="Skip CUDA latency measurement and only report params/FLOPs.")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    if not args.allow_pretrained_download:
        disable_pretrained_downloads()

    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.load(f, Loader=yaml.FullLoader)
    override_arch_path(config, args.arch_path)

    latency_device = resolve_device(args.device)
    flops_device = resolve_device(args.flops_device)
    height, width = resolve_input_size(config, args.height, args.width)
    model_name = config["model"]["name"]
    param_model = build_model_from_config(config)
    total_params, trainable_params = count_params(param_model)
    del param_model

    if args.skip_flops:
        macs_g, flops_g, flops_status = None, None, "skipped"
    else:
        flops_model = build_model_from_config(config)
        flops_model, move_status = move_model(flops_model, flops_device)
        if move_status != "ok":
            macs_g, flops_g, flops_status = None, None, move_status
        else:
            equi = torch.randn(args.batch_size, 3, height, width, device=flops_device)
            cube = torch.randn(args.batch_size, 3, height, width, device=flops_device)
            macs_g, flops_g, flops_status = measure_flops(flops_model, model_name, equi, cube)
        del flops_model
        if flops_device.type == "cuda":
            torch.cuda.empty_cache()

    if args.skip_latency:
        latency_ms, fps, latency_status = None, None, "skipped"
    else:
        latency_model = build_model_from_config(config)
        latency_model, move_status = move_model(latency_model, latency_device)
        if move_status != "ok":
            latency_ms, fps, latency_status = None, None, move_status
        else:
            equi = torch.randn(args.batch_size, 3, height, width, device=latency_device)
            cube = torch.randn(args.batch_size, 3, height, width, device=latency_device)
            try:
                latency_ms, fps = measure_latency(latency_model, model_name, equi, cube, args.warmup, args.iters, args.amp)
                latency_status = "ok"
            except RuntimeError as exc:
                if latency_device.type == "cuda" and "out of memory" in str(exc).lower():
                    torch.cuda.empty_cache()
                latency_ms, fps, latency_status = None, None, f"failed:{type(exc).__name__}:{exc}"
        del latency_model
        if latency_device.type == "cuda":
            torch.cuda.empty_cache()

    dataset_name = config.get("test_dataset", {}).get("name", "unknown")
    row = {
        "model": model_name,
        "dataset": dataset_name,
        "arch_path": config.get("model", {}).get("args", {}).get("arch_path", ""),
        "input_size": f"{height}x{width}",
        "batch_size": args.batch_size,
        "precision": "amp" if args.amp else "fp32",
        "latency_device": str(latency_device),
        "flops_device": str(flops_device),
        "params_m": f"{total_params / 1e6:.4f}",
        "trainable_params_m": f"{trainable_params / 1e6:.4f}",
        "macs_g": f"{macs_g:.4f}" if macs_g is not None else "nan",
        "flops_g": f"{flops_g:.4f}" if flops_g is not None else "nan",
        "flops_status": flops_status,
        "latency_ms": f"{latency_ms:.4f}" if latency_ms is not None else "nan",
        "fps": f"{fps:.4f}" if fps is not None else "nan",
        "latency_status": latency_status,
        "warmup": args.warmup,
        "iters": args.iters,
    }
    output = args.output or os.path.join("tmp", "model_cost", f"{model_name}_{dataset_name}.csv")
    write_csv(output, row)
    print(row)
    print("Saved cost result to:", output)


if __name__ == "__main__":
    main()
