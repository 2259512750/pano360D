from __future__ import annotations

import math
from typing import Any, Dict

import torch
import torch.nn.functional as F


_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


def _denormalize_imagenet(x: torch.Tensor) -> torch.Tensor:
    mean = torch.tensor(_IMAGENET_MEAN, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    std = torch.tensor(_IMAGENET_STD, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    return (x * std + mean).clamp(0.0, 1.0)


def _panorama_pad_lr(x: torch.Tensor, radius: int) -> torch.Tensor:
    if radius <= 0:
        return x
    x = F.pad(x, (radius, radius, 0, 0), mode="circular")
    return F.pad(x, (0, 0, radius, radius), mode="replicate")


def _nearest_to_size(x: torch.Tensor, size) -> torch.Tensor:
    h, w = x.shape[-2:]
    out_h, out_w = size
    if out_h % h == 0 and out_w % w == 0:
        return x.repeat_interleave(out_h // h, dim=-2).repeat_interleave(out_w // w, dim=-1)
    return F.interpolate(x, size=size, mode="nearest")


def rgb_guided_upsample(
    lr_disp: torch.Tensor,
    guide_rgb: torch.Tensor,
    radius: int = 2,
    sigma_spatial: float = 1.5,
    sigma_color: float = 0.08,
    blend: float = 0.8,
) -> torch.Tensor:
    """RGB-guided joint bilateral upsampling for the final low-res disparity map."""
    if lr_disp.ndim != 4 or lr_disp.shape[1] != 1:
        raise ValueError(f"lr_disp must be [B, 1, h, w], got {tuple(lr_disp.shape)}")
    if guide_rgb.ndim != 4 or guide_rgb.shape[1] != 3:
        raise ValueError(f"guide_rgb must be [B, 3, H, W], got {tuple(guide_rgb.shape)}")

    lr_disp = lr_disp.float()
    guide_rgb = guide_rgb.float().clamp(0.0, 1.0)

    out_size = guide_rgb.shape[-2:]
    base = F.interpolate(lr_disp, size=out_size, mode="bilinear", align_corners=False)
    radius = int(radius)
    if radius <= 0:
        return base

    blend = float(max(0.0, min(1.0, blend)))
    sigma_spatial = max(float(sigma_spatial), 1e-6)
    sigma_color = max(float(sigma_color), 1e-6)

    lr_h, lr_w = lr_disp.shape[-2:]
    guide_lr = F.interpolate(guide_rgb, size=(lr_h, lr_w), mode="area")
    padded_disp = _panorama_pad_lr(lr_disp, radius)
    padded_rgb = _panorama_pad_lr(guide_lr, radius)

    weighted_sum = torch.zeros_like(base)
    weight_sum = torch.zeros_like(base)
    color_denom = 2.0 * sigma_color * sigma_color
    spatial_denom = 2.0 * sigma_spatial * sigma_spatial

    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            y0 = dy + radius
            x0 = dx + radius
            neighbor_disp = padded_disp[:, :, y0:y0 + lr_h, x0:x0 + lr_w]
            neighbor_rgb = padded_rgb[:, :, y0:y0 + lr_h, x0:x0 + lr_w]

            neighbor_disp_hr = _nearest_to_size(neighbor_disp, out_size)
            neighbor_rgb_hr = _nearest_to_size(neighbor_rgb, out_size)
            color_dist = (guide_rgb - neighbor_rgb_hr).pow(2).mean(dim=1, keepdim=True)
            spatial_weight = math.exp(-float(dx * dx + dy * dy) / spatial_denom)
            weight = torch.exp(-color_dist / color_denom) * spatial_weight

            weighted_sum = weighted_sum + weight * neighbor_disp_hr
            weight_sum = weight_sum + weight

    guided = weighted_sum / weight_sum.clamp_min(1e-6)
    return (blend * guided + (1.0 - blend) * base).clamp(0.0, 1.0)


class GuidedUpsamplePostprocessor:
    def __init__(self, config: Dict[str, Any]):
        post_cfg = config.get("postprocess", {}) or {}
        cfg = post_cfg.get("guided_upsample", post_cfg)
        name = str(cfg.get("name", post_cfg.get("name", "guided_upsample"))).lower()

        self.enabled = bool(cfg.get("enabled", False)) and name in {"guided_upsample", "rgb_guided_upsample"}
        model_args = (config.get("model", {}) or {}).get("args", {}) or {}
        self.max_depth = float(cfg.get("max_depth", model_args.get("max_depth", 10.0)))
        self.radius = int(cfg.get("radius", 2))
        self.sigma_spatial = float(cfg.get("sigma_spatial", 1.5))
        self.sigma_color = float(cfg.get("sigma_color", 0.08))
        self.blend = float(cfg.get("blend", 0.8))
        self.guide_key = str(cfg.get("guide_key", "normalized_rgb"))
        self.apply_to_train = bool(cfg.get("apply_to_train", False))
        self.apply_to_val = bool(cfg.get("apply_to_val", True))
        self.apply_to_eval = bool(cfg.get("apply_to_eval", True))

    def should_apply(self, stage: str = "val") -> bool:
        if not self.enabled:
            return False
        stage = str(stage or "val").lower()
        if stage in {"train", "training"}:
            return self.apply_to_train
        if stage in {"val", "valid", "validation"}:
            return self.apply_to_val
        if stage in {"eval", "test", "inference"}:
            return self.apply_to_eval
        return True

    def _get_guide(self, inputs: Dict[str, torch.Tensor], device) -> torch.Tensor:
        if self.guide_key in inputs:
            guide = inputs[self.guide_key]
            used_key = self.guide_key
        elif "normalized_rgb" in inputs:
            guide = inputs["normalized_rgb"]
            used_key = "normalized_rgb"
        elif "rgb" in inputs:
            guide = inputs["rgb"]
            used_key = "rgb"
        else:
            raise KeyError("Guided upsample requires `normalized_rgb` or `rgb` in inputs.")

        guide = guide.to(device=device, non_blocking=True)
        if used_key == "normalized_rgb" or guide.min() < 0.0 or guide.max() > 1.5:
            return _denormalize_imagenet(guide)
        return guide.float().clamp(0.0, 1.0)

    def __call__(self, outputs: Dict[str, torch.Tensor], inputs: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        if not self.enabled:
            return outputs
        if "pred_disp_low" not in outputs:
            raise KeyError("Guided upsample is enabled, but model outputs do not contain `pred_disp_low`.")

        lr_disp = outputs["pred_disp_low"]
        guide_rgb = self._get_guide(inputs, lr_disp.device)
        pred_disp = rgb_guided_upsample(
            lr_disp,
            guide_rgb,
            radius=self.radius,
            sigma_spatial=self.sigma_spatial,
            sigma_color=self.sigma_color,
            blend=self.blend,
        )

        outputs = dict(outputs)
        outputs.setdefault("pred_depth_bilinear", outputs["pred_depth"])
        outputs["pred_depth"] = (pred_disp * self.max_depth).float()
        return outputs


def build_depth_postprocessor(config: Dict[str, Any]) -> GuidedUpsamplePostprocessor:
    return GuidedUpsamplePostprocessor(config)
