from __future__ import absolute_import, division, print_function

import argparse
import contextlib
import csv
import os
import sys
import time

import torch
import yaml
from torch.cuda.amp import autocast


BASELINE_ROOT = os.path.dirname(os.path.abspath(__file__))


@contextlib.contextmanager
def working_directory(path):
    old = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old)


def clear_modules(*prefixes):
    for name in list(sys.modules.keys()):
        if any(name == prefix or name.startswith(prefix + ".") for prefix in prefixes):
            del sys.modules[name]


def prepend_path(path):
    if path in sys.path:
        sys.path.remove(path)
    sys.path.insert(0, path)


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


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def latitude_weight(batch, height, width, device):
    row_idx = torch.arange(height, device=device, dtype=torch.float32)
    lat = (torch.pi / 2.0) - (torch.pi * (row_idx + 0.5) / height)
    weight = torch.cos(lat).clamp_min(0.0).view(1, 1, height, 1).expand(batch, 1, height, width)
    return weight


def load_yaml(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.load(f, Loader=yaml.FullLoader)


def default_config_for(model_name, dataset):
    if model_name == "crf360d":
        return os.path.join(BASELINE_ROOT, "CRF360D", "configs", f"test_{dataset}", "panocrf_b5.yaml")
    return None


def build_model(args, device):
    model_name = args.model.lower()
    dataset = args.dataset.lower()

    if model_name == "bifuse":
        model_dir = os.path.join(BASELINE_ROOT, "BiFuse")
        clear_modules("models", "Utils")
        prepend_path(model_dir)
        from models.FCRN import MyModel as ResNet

        model = ResNet(layers=50, decoder="upproj", output_size=None, in_channels=3, pretrained=False)

        def forward_fn(equi):
            return model(equi)[-1]

        return model.to(device).eval(), forward_fn

    if model_name == "crf360d":
        model_dir = os.path.join(BASELINE_ROOT, "CRF360D")
        config_path = args.config or default_config_for("crf360d", dataset)
        if config_path is None or not os.path.isfile(config_path):
            raise FileNotFoundError("CRF360D requires --config or a matching configs/test_<dataset>/panocrf_b5.yaml")
        clear_modules("networks", "datasets", "metrics")
        prepend_path(model_dir)
        with working_directory(model_dir):
            import networks  # noqa: F401
            from networks.models import make

            config = load_yaml(config_path)
            model = make(config["model"])

        def forward_fn(equi):
            return model(equi, equi)

        return model.to(device).eval(), forward_fn

    if model_name == "panoformer":
        model_dir = os.path.join(BASELINE_ROOT, "PanoFormer", "PanoFormer")
        clear_modules("network", "metrics")
        prepend_path(model_dir)
        from network.model import Panoformer

        model = Panoformer()

        def forward_fn(equi):
            return model(equi)

        return model.to(device).eval(), forward_fn

    if model_name == "omnifusion":
        model_dir = os.path.join(BASELINE_ROOT, "OmniFusion")
        clear_modules("model", "spherical", "sync_batchnorm")
        prepend_path(model_dir)
        from model.spherical_model_iterative import spherical_fusion

        model = spherical_fusion()
        iters = int(args.iter)

        def forward_fn(equi):
            return model(equi, iter=iters)[-1]

        return model.to(device).eval(), forward_fn

    if model_name == "newcrfs":
        model_dir = os.path.join(BASELINE_ROOT, "NeWCRFs", "newcrfs")
        clear_modules("networks")
        prepend_path(model_dir)
        from networks.NewCRFDepth import NewCRFDepth

        max_depth = {"matterport3d": 10.0, "stanford2d3d": 8.0, "holicity": 40.0}.get(dataset, 10.0)
        model = NewCRFDepth(version=args.encoder, inv_depth=False, max_depth=max_depth, pretrained=None)

        def forward_fn(equi):
            return model(equi)

        return model.to(device).eval(), forward_fn

    if model_name in {"distortion-aware", "distortion_aware", "distortionaware"}:
        if not args.checkpoint:
            raise ValueError("distortion-aware cost measurement needs --checkpoint because this checkout restores the model object from checkpoint.")
        checkpoint = torch.load(args.checkpoint, map_location="cpu")
        model = checkpoint["model"]

        def forward_fn(equi):
            weight = latitude_weight(equi.shape[0], equi.shape[-2], equi.shape[-1], equi.device)
            return model(equi, weight)

        return model.to(device).eval(), forward_fn

    raise ValueError(f"Unsupported baseline model: {args.model}")


def measure_latency(model, forward_fn, dummy, warmup, iters, amp=False):
    device = dummy.device
    use_amp = bool(amp) and device.type == "cuda"
    with torch.no_grad():
        for _ in range(warmup):
            with autocast(enabled=use_amp):
                forward_fn(dummy)
        synchronize(device)
        start = time.perf_counter()
        for _ in range(iters):
            with autocast(enabled=use_amp):
                forward_fn(dummy)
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
    parser = argparse.ArgumentParser(description="Measure baseline params and pure-forward latency.")
    parser.add_argument("--model", required=True,
                        choices=["bifuse", "crf360d", "panoformer", "omnifusion", "newcrfs", "distortion-aware"])
    parser.add_argument("--dataset", default="matterport3d",
                        choices=["matterport3d", "stanford2d3d", "holicity"])
    parser.add_argument("--config", default=None, help="Optional model config, currently useful for CRF360D.")
    parser.add_argument("--checkpoint", default=None, help="Checkpoint path, required for distortion-aware.")
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--encoder", default="large07", help="NeWCRFs encoder variant.")
    parser.add_argument("--iter", type=int, default=2, help="OmniFusion recurrent iteration count.")
    parser.add_argument("--allow_pretrained_download", action="store_true")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    if not args.allow_pretrained_download:
        disable_pretrained_downloads()

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    model, forward_fn = build_model(args, device)
    total_params, trainable_params = count_params(model)
    dummy = torch.randn(args.batch_size, 3, args.height, args.width, device=device)
    latency_ms, fps = measure_latency(model, forward_fn, dummy, args.warmup, args.iters, args.amp)

    row = {
        "model": args.model,
        "dataset": args.dataset,
        "input_size": f"{args.height}x{args.width}",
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
    output = args.output or os.path.join(BASELINE_ROOT, "result", "model_cost", f"{args.model}_{args.dataset}.csv")
    write_csv(output, row)
    print(row)
    print("Saved cost result to:", output)


if __name__ == "__main__":
    main()
