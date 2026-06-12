from __future__ import annotations

import time
from statistics import mean, median
from typing import Dict, Optional, Sequence

import torch


def _sync(device: torch.device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.no_grad()
def measure_latency_ms(
    model,
    config,
    input_shape: Sequence[int],
    device: torch.device,
    warmup: int = 30,
    iters: int = 80,
    use_amp: bool = True,
    percentile: Optional[float] = None,
) -> Dict[str, float]:
    """Measure per-image forward latency in milliseconds.

    Notes:
    - uses a fixed synthetic input to reduce data-loader jitter;
    - assumes batch size is the first dimension of input_shape;
    - if model is DataParallel, the caller should pass model.module instead.
    """
    model.eval()
    dummy = torch.randn(*input_shape, device=device)
    timings = []

    amp_enabled = bool(use_amp and device.type == "cuda")

    for _ in range(int(warmup)):
        with torch.cuda.amp.autocast(enabled=amp_enabled):
            _ = model(dummy, config=config)
        _sync(device)

    for _ in range(int(iters)):
        _sync(device)
        t0 = time.perf_counter()
        with torch.cuda.amp.autocast(enabled=amp_enabled):
            _ = model(dummy, config=config)
        _sync(device)
        t1 = time.perf_counter()
        timings.append((t1 - t0) * 1000.0)

    timings.sort()
    if percentile is not None:
        q = max(0.0, min(100.0, float(percentile)))
        idx = min(len(timings) - 1, max(0, int(round((q / 100.0) * (len(timings) - 1)))))
        selected = timings[: idx + 1]
    else:
        selected = timings

    batch = max(1, int(input_shape[0]))
    return {
        "latency_ms": float(mean(selected) / batch),
        "latency_ms_median": float(median(selected) / batch),
        "latency_ms_min": float(min(selected) / batch),
        "latency_ms_max": float(max(selected) / batch),
        "latency_samples": len(selected),
    }
