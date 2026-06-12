
import json
from pathlib import Path
from typing import Dict, Iterable, Tuple

import torch
import yaml


def _strip_prefix_if_needed(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    has_module = any(k.startswith("module.") for k in state_dict.keys())
    if not has_module:
        return state_dict
    return {k[len("module."):]: v for k, v in state_dict.items()}


def _load_ckpt(path_or_dir: str) -> Dict[str, torch.Tensor]:
    p = Path(path_or_dir)
    if p.is_dir():
        p = p / "model.pth"
    if not p.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path_or_dir}")
    ckpt = torch.load(p, map_location="cpu")
    if isinstance(ckpt, dict) and "state_dict" in ckpt and isinstance(ckpt["state_dict"], dict):
        ckpt = ckpt["state_dict"]
    if not isinstance(ckpt, dict):
        raise ValueError("Unsupported checkpoint format.")
    ckpt = {k: v for k, v in ckpt.items() if torch.is_tensor(v)}
    return _strip_prefix_if_needed(ckpt)


def _slice_like(src: torch.Tensor, shape) -> torch.Tensor:
    if src.ndim != len(shape):
        raise ValueError("Rank mismatch between checkpoint tensor and target tensor.")
    if any(src.size(i) < shape[i] for i in range(src.ndim)):
        raise ValueError("Checkpoint tensor is smaller than the target tensor.")
    slices = tuple(slice(0, int(s)) for s in shape)
    return src[slices].clone()


def load_arch_file(path: str) -> Dict:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Architecture file not found: {path}")
    if p.suffix.lower() in [".yaml", ".yml"]:
        with open(p, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)
    if p.suffix.lower() == ".json":
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)
    raise ValueError(f"Unsupported architecture file: {path}")


def _matches_any_prefix(key: str, prefixes: Iterable[str]) -> bool:
    return any(key == prefix or key.startswith(prefix + ".") for prefix in prefixes)


def warm_start_fixed_from_supernet(
    model,
    checkpoint_path: str,
    skip_prefixes: Iterable[str] = (),
) -> Tuple[int, int]:
    """Prefix-slice matching tensors from a supernet checkpoint into a fixed subnet model.

    ``skip_prefixes`` is useful for independent subnet retraining: the encoder /
    fusion weights can still be reused while decoder modules stay randomly
    initialized in the fixed model.
    """
    ckpt = _load_ckpt(checkpoint_path)

    target_model = model.module if hasattr(model, "module") else model
    target_state = target_model.state_dict()
    skip_prefixes = tuple(skip_prefixes)

    loaded = 0
    total = 0
    new_state = {}
    for key, tgt in target_state.items():
        if _matches_any_prefix(key, skip_prefixes):
            continue
        total += 1
        if key not in ckpt:
            continue

        src = ckpt[key]
        try:
            if tuple(src.shape) == tuple(tgt.shape):
                new_state[key] = src.clone()
                loaded += 1
            elif src.ndim == tgt.ndim and all(src.size(i) >= tgt.size(i) for i in range(src.ndim)):
                new_state[key] = _slice_like(src, tgt.shape)
                loaded += 1
        except Exception:
            pass

    merged = dict(target_state)
    merged.update(new_state)
    target_model.load_state_dict(merged, strict=False)
    return loaded, total
