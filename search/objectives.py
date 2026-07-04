from __future__ import annotations

from collections import OrderedDict
from typing import Dict, Mapping, Optional

import torch
from tqdm.auto import tqdm

from metrics import Evaluator
from .genotype import config_key, normalize_config
from .latency import measure_latency_ms


DECODER_PARAM_PREFIXES = (
    "conv_adapter.",
    "layer_3.",
    "up_3.",
    "layer_2.",
    "up_2.",
    "layer_1.",
    "up_1.",
    "layer_0.",
    "disp_head.",
)


def build_dataset_and_loader(config: Mapping):
    import datasets
    from torch.utils.data import DataLoader

    dataset_name = config["val_dataset"]["name"]
    cf = config["val_dataset"]
    if dataset_name not in datasets.DATASET_REGISTRY:
        raise KeyError(f"Unsupported dataset '{dataset_name}'.")
    dataset_depth_args = dict(config.get("model", {}).get("args", {}) or {})
    ds = datasets.build_dataset_from_config(
        cf,
        is_training=False,
        model_args=dataset_depth_args,
    )
    loader = DataLoader(
        ds,
        batch_size=int(cf.get("batch_size", 1)),
        shuffle=False,
        num_workers=int(cf.get("num_workers", 4)),
        pin_memory=True,
        drop_last=False,
    )
    return ds, loader


def _move_batch_to_device(inputs: Dict, device: torch.device) -> Dict:
    out = {}
    for k, v in inputs.items():
        if torch.is_tensor(v):
            out[k] = v.to(device, non_blocking=True)
        else:
            out[k] = v
    return out


def _count_active_decoder_params(model_ref, cfg: Mapping) -> int:
    cfg = normalize_config(cfg)
    use_spherical_decay = bool(getattr(model_ref, "spherical_decay", False))
    spherical_decay_layers = set(getattr(model_ref, "spherical_decay_layers", ("layer3", "layer2", "layer1", "layer0")))

    def conv_params(in_ch, out_ch, k, bias=True, groups=1):
        if groups == 1:
            weight = out_ch * in_ch * k * k
        else:
            weight = out_ch * (in_ch // groups) * k * k
        return int(weight + (out_ch if bias else 0))

    def linear_params(in_f, out_f, bias=True):
        return int(out_f * in_f + (out_f if bias else 0))

    def ln_params(ch):
        return int(2 * ch)

    def mlp_params(dim, hidden):
        return linear_params(dim, hidden, True) + linear_params(hidden, dim, True)

    def convffn_params(dim, hidden):
        return (
            linear_params(dim, hidden, True)
            + conv_params(hidden, hidden, 3, bias=True, groups=hidden)
            + linear_params(hidden, dim, True)
        )

    def attn_params(dim):
        return (
            linear_params(dim, dim, True) * 3
            + linear_params(dim, dim, True)
            + conv_params(dim, dim, 3, bias=True, groups=dim)
        )

    def pano_block_params(layer_name, dim, ffn_type, heads):
        hidden = max(1, int(round(dim * 4.0)))
        if ffn_type == "convffn":
            ffn_params = convffn_params(dim, hidden)
        else:
            ffn_params = mlp_params(dim, hidden)
        sph_decay_params = int(heads) if use_spherical_decay and layer_name in spherical_decay_layers else 0
        return (
            ln_params(dim)
            + conv_params(dim, dim, 7, bias=True, groups=dim)
            + attn_params(dim)
            + ln_params(dim)
            + ffn_params
            + sph_decay_params
        )

    def pano_layer_params(layer_name, dim, depth, ffn_type, heads):
        return depth * pano_block_params(layer_name, dim, ffn_type, heads) + ln_params(dim)

    c3 = cfg["layer3"]["dim"]
    d3 = cfg["layer3"]["depth"]
    h3 = cfg["layer3"]["heads"]
    f3 = cfg["layer3"].get("ffn_type", "mlp")
    c2 = cfg["layer2"]["dim"]
    d2 = cfg["layer2"]["depth"]
    h2 = cfg["layer2"]["heads"]
    f2 = cfg["layer2"].get("ffn_type", "mlp")
    c1 = cfg["layer1"]["dim"]
    d1 = cfg["layer1"]["depth"]
    h1 = cfg["layer1"]["heads"]
    f1 = cfg["layer1"].get("ffn_type", "mlp")
    c0 = cfg["layer0"]["dim"]
    d0 = cfg["layer0"]["depth"]
    h0 = cfg["layer0"]["heads"]
    f0 = cfg["layer0"].get("ffn_type", "mlp")

    total = 0
    total += conv_params(512, c3, 1, bias=True)
    total += pano_layer_params("layer3", c3, d3, f3, h3)
    total += conv_params(256 + c3, c2, 3, bias=True)
    total += pano_layer_params("layer2", c2, d2, f2, h2)
    total += conv_params(128 + c2, c1, 3, bias=True)
    total += pano_layer_params("layer1", c1, d1, f1, h1)
    total += conv_params(64 + c1, c0, 3, bias=True)
    total += pano_layer_params("layer0", c0, d0, f0, h0)
    total += conv_params(c0, 1, 3, bias=True)
    return int(total)


def build_param_counter(model_ref):
    # Count deployable subnet params, not supernet storage params.  The supernet
    # decoder stores extra elastic channels / alternative FFNs that are not
    # exported into a fixed searched subnet, so subtracting a max active decoder
    # from the full supernet would overestimate every candidate.
    constant_params = int(
        sum(
            p.numel()
            for name, p in model_ref.named_parameters()
            if not name.startswith(DECODER_PARAM_PREFIXES)
        )
    )

    def count_fn(cfg: Mapping) -> Dict[str, float]:
        active = _count_active_decoder_params(model_ref, cfg)
        total = constant_params + active
        return {
            "params": int(total),
            "params_m": float(total / 1e6),
            "decoder_params": int(active),
            "decoder_params_m": float(active / 1e6),
            "constant_params": int(constant_params),
            "constant_params_m": float(constant_params / 1e6),
        }

    return count_fn


@torch.no_grad()
def evaluate_candidate(
    model,
    model_ref,
    loader,
    cfg: Mapping,
    device: torch.device,
    count_params_fn,
    cache: Optional[Dict[str, Dict]] = None,
    max_eval_batches: Optional[int] = None,
    use_amp: bool = True,
    depth_min: float = 0.1,
    depth_max: float = 10.0,
    use_latency: bool = False,
    latency_input_shape=(1, 3, 512, 1024),
    latency_warmup: int = 30,
    latency_iters: int = 80,
    median_align: bool = True,
    align_mode: str = "scale_shift",
    align_fit_min_depth: Optional[float] = None,
    align_fit_max_depth: Optional[float] = None,
    verbose: bool = True,
    show_batch_progress: bool = False,
) -> Dict[str, float]:
    cfg = normalize_config(cfg)
    key = config_key(cfg)
    if cache is not None and key in cache:
        if verbose:
            print(f"[Eval] Cache hit | {key}", flush=True)
        return dict(cache[key])

    if verbose:
        print(f"[Eval] Start | {key}", flush=True)

    model.eval()
    evaluator = Evaluator(
        median_align=median_align,
        align_mode=align_mode,
        min_depth=depth_min,
        max_depth=depth_max,
        align_fit_min_depth=align_fit_min_depth,
        align_fit_max_depth=align_fit_max_depth,
    )
    evaluator.reset_eval_metrics()
    n_batches = 0
    amp_enabled = bool(use_amp and device.type == "cuda")

    iterable = loader
    if show_batch_progress:
        total = None if max_eval_batches is None else int(max_eval_batches)
        iterable = tqdm(loader, total=total, desc=f"Eval {key[:16]}", dynamic_ncols=True, leave=False)

    try:
        for batch_idx, inputs in enumerate(iterable):
            if max_eval_batches is not None and batch_idx >= int(max_eval_batches):
                break
            inputs = _move_batch_to_device(inputs, device)
            rgb = inputs["normalized_rgb"]
            with torch.cuda.amp.autocast(enabled=amp_enabled):
                outputs = model(rgb, config=cfg)
                pred = outputs["pred_depth"]
            gt = inputs["gt_depth"]
            mask = inputs["val_mask"]

            if torch.isnan(pred).any() or torch.isinf(pred).any():
                pred = torch.nan_to_num(pred, nan=depth_max, posinf=depth_max, neginf=depth_min)
            if torch.isnan(gt).any() or torch.isinf(gt).any():
                gt = torch.nan_to_num(gt, nan=depth_min, posinf=depth_max, neginf=depth_min)

            evaluator.compute_eval_metrics(gt, pred, mask)
            n_batches += 1
            if show_batch_progress and hasattr(iterable, "set_postfix_str"):
                iterable.set_postfix_str(f"batches={n_batches}")
    finally:
        if show_batch_progress and hasattr(iterable, "close"):
            iterable.close()

    if n_batches == 0:
        mean_abs_rel = float("inf")
    else:
        mean_abs_rel = float(evaluator.metrics["err/abs_rel"].avg)
    metrics = OrderedDict()
    metrics["abs_rel"] = mean_abs_rel
    metrics.update(count_params_fn(cfg))

    if use_latency:
        if verbose:
            print(
                f"[Eval] Latency | {key} | warmup={latency_warmup} iters={latency_iters}",
                flush=True,
            )
        latency_stats = measure_latency_ms(
            model_ref,
            cfg,
            input_shape=latency_input_shape,
            device=device,
            warmup=latency_warmup,
            iters=latency_iters,
            use_amp=use_amp,
        )
        metrics.update(latency_stats)
    else:
        metrics["latency_ms"] = float("nan")
        metrics["latency_ms_median"] = float("nan")
        metrics["latency_ms_min"] = float("nan")
        metrics["latency_ms_max"] = float("nan")
        metrics["latency_samples"] = 0

    if cache is not None:
        cache[key] = dict(metrics)

    if verbose:
        print(
            f"[Eval] Done  | {key} | abs_rel={metrics['abs_rel']:.6f} | "
            f"params={metrics['params_m']:.3f}M | latency={metrics['latency_ms']}",
            flush=True,
        )
    return dict(metrics)
