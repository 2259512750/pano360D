from __future__ import absolute_import, division, print_function

import argparse
import contextlib
import csv
import os
import sys
import time
import types

import torch
import torch.nn as nn
import yaml

try:
    from torch.cuda.amp import autocast
except ImportError:
    @contextlib.contextmanager
    def autocast(enabled=True):
        yield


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


def install_mmcv_convmodule_shim():
    if "mmcv.cnn" in sys.modules:
        return

    class ConvModule(nn.Sequential):
        def __init__(
            self,
            in_channels,
            out_channels,
            kernel_size,
            stride=1,
            padding=0,
            dilation=1,
            groups=1,
            bias="auto",
            conv_cfg=None,
            norm_cfg=None,
            act_cfg=dict(type="ReLU"),
            inplace=True,
            **kwargs,
        ):
            if conv_cfg not in (None, {}):
                raise ValueError("The lightweight mmcv shim only supports plain Conv2d.")
            if bias == "auto":
                bias = norm_cfg is None

            layers = [
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size,
                    stride=stride,
                    padding=padding,
                    dilation=dilation,
                    groups=groups,
                    bias=bool(bias),
                )
            ]
            if norm_cfg:
                norm_type = str(norm_cfg.get("type", "BN")).upper()
                if norm_type == "GN":
                    layers.append(nn.GroupNorm(int(norm_cfg.get("num_groups", 32)), out_channels))
                else:
                    layers.append(nn.BatchNorm2d(out_channels))
            if act_cfg:
                act_type = str(act_cfg.get("type", "ReLU")).lower()
                if act_type == "relu":
                    layers.append(nn.ReLU(inplace=bool(inplace)))
                elif act_type == "gelu":
                    layers.append(nn.GELU())
                elif act_type == "leakyrelu":
                    layers.append(nn.LeakyReLU(inplace=bool(inplace)))
                else:
                    raise ValueError(f"Unsupported activation in mmcv shim: {act_cfg}")
            super().__init__(*layers)

    mmcv_module = types.ModuleType("mmcv")
    cnn_module = types.ModuleType("mmcv.cnn")
    cnn_module.ConvModule = ConvModule
    mmcv_module.cnn = cnn_module
    sys.modules.setdefault("mmcv", mmcv_module)
    sys.modules["mmcv.cnn"] = cnn_module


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


def parse_pair_value(value, cast=int):
    if isinstance(value, (tuple, list)):
        values = value
    else:
        values = str(value).replace(",", " ").split()
    if len(values) == 1:
        item = cast(values[0])
        return item, item
    if len(values) == 2:
        return cast(values[0]), cast(values[1])
    raise argparse.ArgumentTypeError("value must be SIZE or HEIGHT,WIDTH")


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

    if model_name == "unifuse":
        model_dir = os.path.join(BASELINE_ROOT, "extra", "UniFuse-Unidirectional-Fusion", "UniFuse")
        clear_modules("networks", "layers")
        prepend_path(model_dir)
        with working_directory(model_dir):
            from networks import UniFuse

            max_depth = {"matterport3d": 10.0, "stanford2d3d": 8.0, "holicity": 80.0}.get(dataset, 10.0)
            model = UniFuse(
                num_layers=args.num_layers,
                equi_h=args.height,
                equi_w=args.width,
                pretrained=False,
                max_depth=max_depth,
                fusion_type=args.fusion,
                se_in_fusion=args.se_in_fusion,
            )

        cube_cache = {}

        def forward_fn(equi):
            key = (equi.shape[0], equi.shape[1], equi.shape[2], equi.device, equi.dtype)
            cube = cube_cache.get(key)
            if cube is None:
                cube_h = equi.shape[-2] // 2
                cube = torch.randn(
                    equi.shape[0],
                    equi.shape[1],
                    cube_h,
                    cube_h * 6,
                    device=equi.device,
                    dtype=equi.dtype,
                )
                cube_cache[key] = cube
            return model(equi, cube)["pred_depth"]

        return model.to(device).eval(), forward_fn

    if model_name == "crf360d":
        model_dir = os.path.join(BASELINE_ROOT, "CRF360D")
        config_path = args.config or default_config_for("crf360d", dataset)
        if config_path is not None and not os.path.isabs(config_path):
            config_path = os.path.abspath(config_path)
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

        npatches = {3: 10, 4: 18, 5: 26, 6: 46}.get(args.nrows)
        if npatches is None:
            raise ValueError("OmniFusion --nrows must be one of: 3, 4, 5, 6")
        model = spherical_fusion(
            nrows=args.nrows,
            npatches=npatches,
            patch_size=parse_pair_value(args.patchsize, int),
            fov=parse_pair_value(args.fov, float),
        )
        iters = int(args.iter)

        def forward_fn(equi):
            return model(equi, iter=iters)[-1]

        return model.to(device).eval(), forward_fn

    if model_name == "newcrfs":
        model_dir = os.path.join(BASELINE_ROOT, "NeWCRFs", "newcrfs")
        clear_modules("networks")
        prepend_path(model_dir)
        install_mmcv_convmodule_shim()
        from networks.NewCRFDepth import NewCRFDepth

        max_depth = {"matterport3d": 10.0, "stanford2d3d": 8.0, "holicity": 80.0}.get(dataset, 10.0)
        model = NewCRFDepth(version=args.encoder, inv_depth=False, max_depth=max_depth, pretrained=None)

        def forward_fn(equi):
            return model(equi)

        return model.to(device).eval(), forward_fn

    if model_name in {"distortion-aware", "distortion_aware", "distortionaware"}:
        if not args.checkpoint:
            raise ValueError("distortion-aware cost measurement needs --checkpoint because this checkout restores the model object from checkpoint.")
        checkpoint_path = args.checkpoint
        if not os.path.isabs(checkpoint_path):
            checkpoint_path = os.path.abspath(checkpoint_path)

        model_root = os.path.join(BASELINE_ROOT, "distortion-aware", "panoformer_ho_rgbw")
        model_dir = os.path.join(model_root, "PanoFormer")
        clear_modules("PanoFormer", "network")
        prepend_path(model_root)
        prepend_path(model_dir)
        with working_directory(model_dir):
            checkpoint = torch.load(checkpoint_path, map_location="cpu")
        model = patch_legacy_gelu(checkpoint["model"])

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


class ForwardWrapper(nn.Module):
    def __init__(self, model, forward_fn):
        super().__init__()
        self.model = model
        self.forward_fn = forward_fn

    def forward(self, x):
        return self.forward_fn(x)


def measure_flops(model, forward_fn, dummy):
    try:
        from thop import profile
    except ImportError:
        return None, None, "thop_not_installed"

    wrapper = ForwardWrapper(model, forward_fn).eval()
    try:
        with torch.no_grad():
            macs, _ = profile(wrapper, inputs=(dummy,), verbose=False)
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


def patch_legacy_gelu(model):
    for module in model.modules():
        if isinstance(module, nn.GELU) and not hasattr(module, "approximate"):
            module.approximate = "none"
    return model


def main():
    parser = argparse.ArgumentParser(description="Measure baseline params and pure-forward latency.")
    parser.add_argument("--model", required=True,
                        choices=["bifuse", "unifuse", "crf360d", "panoformer", "omnifusion", "newcrfs", "distortion-aware"])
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
    parser.add_argument("--flops_device", default="cuda",
                        help="Device for THOP MACs/FLOPs profiling.")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--encoder", default="large07", help="NeWCRFs encoder variant.")
    parser.add_argument("--num_layers", type=int, default=18, choices=[2, 18, 34, 50, 101, 152],
                        help="UniFuse encoder depth; 18 matches the common Matterport3D setting.")
    parser.add_argument("--fusion", default="cee", choices=["cee", "cat", "biproj"],
                        help="UniFuse fusion type.")
    parser.add_argument("--se_in_fusion", action="store_true",
                        help="Use SE inside UniFuse fusion layers.")
    parser.add_argument("--iter", type=int, default=2, help="OmniFusion recurrent iteration count.")
    parser.add_argument("--patchsize", default="128,128", help="OmniFusion perspective patch size: SIZE or HEIGHT,WIDTH.")
    parser.add_argument("--fov", default="80,80", help="OmniFusion perspective field of view: SIZE or HEIGHT,WIDTH.")
    parser.add_argument("--nrows", type=int, default=4, help="OmniFusion sphere row count, usually 4.")
    parser.add_argument("--allow_pretrained_download", action="store_true")
    parser.add_argument("--skip_flops", action="store_true",
                        help="Skip THOP MACs/FLOPs profiling and only measure params/latency.")
    parser.add_argument("--skip_latency", action="store_true",
                        help="Skip CUDA latency measurement and only report params/FLOPs.")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    if not args.allow_pretrained_download:
        disable_pretrained_downloads()

    latency_device = resolve_device(args.device)
    flops_device = resolve_device(args.flops_device)
    param_model, _ = build_model(args, torch.device("cpu"))
    total_params, trainable_params = count_params(param_model)
    del param_model

    if args.skip_flops:
        macs_g, flops_g, flops_status = None, None, "skipped"
    else:
        flops_model, flops_forward_fn = build_model(args, torch.device("cpu"))
        flops_model, move_status = move_model(flops_model, flops_device)
        if move_status != "ok":
            macs_g, flops_g, flops_status = None, None, move_status
        else:
            dummy = torch.randn(args.batch_size, 3, args.height, args.width, device=flops_device)
            macs_g, flops_g, flops_status = measure_flops(flops_model, flops_forward_fn, dummy)
        del flops_model
        if flops_device.type == "cuda":
            torch.cuda.empty_cache()

    if args.skip_latency:
        latency_ms, fps, latency_status = None, None, "skipped"
    else:
        latency_model, latency_forward_fn = build_model(args, torch.device("cpu"))
        latency_model, move_status = move_model(latency_model, latency_device)
        if move_status != "ok":
            latency_ms, fps, latency_status = None, None, move_status
        else:
            dummy = torch.randn(args.batch_size, 3, args.height, args.width, device=latency_device)
            try:
                latency_ms, fps = measure_latency(latency_model, latency_forward_fn, dummy, args.warmup, args.iters, args.amp)
                latency_status = "ok"
            except RuntimeError as exc:
                if latency_device.type == "cuda" and "out of memory" in str(exc).lower():
                    torch.cuda.empty_cache()
                latency_ms, fps, latency_status = None, None, f"failed:{type(exc).__name__}:{exc}"
        del latency_model
        if latency_device.type == "cuda":
            torch.cuda.empty_cache()

    row = {
        "model": args.model,
        "dataset": args.dataset,
        "input_size": f"{args.height}x{args.width}",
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
    output = args.output or os.path.join(BASELINE_ROOT, "result", "model_cost", f"{args.model}_{args.dataset}.csv")
    write_csv(output, row)
    print(row)
    print("Saved cost result to:", output)


if __name__ == "__main__":
    main()
