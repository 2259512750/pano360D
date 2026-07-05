from __future__ import annotations

"""
Paper-ready qualitative comparison renderer for panoramic depth estimation.

This script is a stronger replacement for the earlier qualitative visualization script.
It automatically selects clearer comparison samples and crop regions, then generates
three paper-ready figures:

  1) Matterport3D: 3 selected samples
  2) Stanford2D3D: 2 selected samples
  3) HoliCity: 2 selected samples

Each output figure follows the paper-style layout:
RGB / Ground Truth / OmniDepth / UniFuse / PanoFormer / Ours rows,
with one red crop box on the panorama and one enlarged detail patch on the right.

The script reuses your existing project utilities from rank_qualitative_samples.py:
DATASET_ROOTS, DATASET_LISTS, DATASET_DEPTH_RANGES, read_pairs, load_depth,
load_prediction, align_prediction, discover_pred_dirs, parse_method_dir, and
sample_id_from_path.

Typical usage:

python render_paper_qualitative_comparison.py \
  --output-dir paper_qualitative_figures \
  --methods OmniDepth,UniFuse,PanoFormer,Ours \
  --pred-dirs \
    OmniDepth=results/omnidepth \
    UniFuse=results/unifuse \
    PanoFormer=results/panoformer \
    Ours=results/ours

Dataset-specific prediction directories are also supported:

python render_paper_qualitative_comparison.py \
  --pred-dirs \
    matterport3d:OmniDepth=results/matterport/omnidepth \
    matterport3d:UniFuse=results/matterport/unifuse \
    matterport3d:PanoFormer=results/matterport/panoformer \
    matterport3d:Ours=results/matterport/ours \
    stanford2d3d:OmniDepth=results/stanford/omnidepth \
    stanford2d3d:UniFuse=results/stanford/unifuse \
    stanford2d3d:PanoFormer=results/stanford/panoformer \
    stanford2d3d:Ours=results/stanford/ours \
    holicity:OmniDepth=results/holicity/omnidepth \
    holicity:UniFuse=results/holicity/unifuse \
    holicity:PanoFormer=results/holicity/panoformer \
    holicity:Ours=results/holicity/ours
"""

import argparse
import csv
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

try:
    from rank_qualitative_samples import (
        DATASET_DEPTH_RANGES,
        DATASET_LISTS,
        DATASET_ROOTS,
        align_prediction,
        discover_pred_dirs,
        load_depth,
        load_prediction,
        parse_method_dir,
        read_pairs,
        sample_id_from_path,
    )
except Exception as exc:  # pragma: no cover - gives a clear error in user environment.
    raise RuntimeError(
        "This script must be placed in the same environment as rank_qualitative_samples.py. "
        "The earlier visualization script used that module too. Original import error: "
        f"{exc}"
    ) from exc


DATASETS = ("matterport3d", "stanford2d3d", "holicity")
DATASET_TITLES = {
    "matterport3d": "Matterport3D Dataset",
    "stanford2d3d": "Stanford2D3D Dataset",
    "holicity": "HoliCity Dataset",
}
DEFAULT_COUNTS = {
    "matterport3d": 3,
    "stanford2d3d": 2,
    "holicity": 2,
}
DEFAULT_METHODS = "OmniDepth,UniFuse,PanoFormer,Ours"
RED = (255, 0, 0)
BLACK = (0, 0, 0)
WHITE = (255, 255, 255)

try:
    RESAMPLE_BILINEAR = Image.Resampling.BILINEAR
    RESAMPLE_BICUBIC = Image.Resampling.BICUBIC
    RESAMPLE_NEAREST = Image.Resampling.NEAREST
    RESAMPLE_LANCZOS = Image.Resampling.LANCZOS
except AttributeError:  # Pillow < 9
    RESAMPLE_BILINEAR = Image.BILINEAR
    RESAMPLE_BICUBIC = Image.BICUBIC
    RESAMPLE_NEAREST = Image.NEAREST
    RESAMPLE_LANCZOS = Image.LANCZOS


@dataclass
class SampleRecord:
    sample_id: str
    rgb_rel: str
    depth_rel: str
    patch_boxes: str = ""


@dataclass
class ScoredSample:
    dataset: str
    sample: SampleRecord
    crop: tuple[int, int, int, int]
    score: float
    valid_ratio: float
    method_count: int


@dataclass
class RenderItem:
    dataset: str
    sample: SampleRecord
    crop: tuple[int, int, int, int]
    rgb: Image.Image
    gt_image: Image.Image
    pred_images: dict[str, Image.Image]
    score: float


@dataclass
class LayoutSpec:
    label_w: int
    panel_w: int
    zoom_w: int
    row_h: int
    title_h: int
    top_margin: int
    bottom_margin: int
    right_margin: int
    row_gap: int
    connector_gap: int
    group_gap: int
    line_w: int
    panel_border_w: int
    zoom_border_w: int
    rect_w: int


# ------------------------------ basic utilities ------------------------------


def normalize_key(name: str) -> str:
    return re.sub(r"[^0-9a-z]+", "", str(name).lower())


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def count_npy_files(path: Path | None) -> int:
    if path is None or not path.is_dir():
        return 0
    return sum(1 for _ in path.glob("*.npy"))


def parse_dataset_key_value(items: Iterable[str] | None) -> dict[str, str]:
    """Parse repeated values of the form dataset=value."""
    out: dict[str, str] = {}
    if not items:
        return out
    for item in items:
        if "=" not in item:
            raise ValueError(f"Expected DATASET=VALUE, got: {item}")
        key, value = item.split("=", 1)
        key = key.strip().lower()
        if key not in DATASETS:
            raise ValueError(f"Unsupported dataset key in {item}. Allowed: {', '.join(DATASETS)}")
        out[key] = value.strip()
    return out


def parse_counts(raw: str | None) -> dict[str, int]:
    counts = dict(DEFAULT_COUNTS)
    if not raw:
        return counts
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            raise ValueError(f"--counts item must be dataset=n, got: {part}")
        dataset, value = part.split("=", 1)
        dataset = dataset.strip().lower()
        if dataset not in DATASETS:
            raise ValueError(f"Unsupported dataset in --counts: {dataset}")
        counts[dataset] = int(value)
    return counts


def parse_samples(path: Path) -> list[SampleRecord]:
    samples: list[SampleRecord] = []
    if path.suffix.lower() == ".csv":
        with path.open("r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row.get("sample_id") and row.get("rgb_rel") and row.get("depth_rel"):
                    samples.append(
                        SampleRecord(
                            sample_id=row["sample_id"],
                            rgb_rel=row["rgb_rel"],
                            depth_rel=row["depth_rel"],
                            patch_boxes=row.get("patch_boxes", "") or row.get("crop", ""),
                        )
                    )
    else:
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split("\t")
                if len(parts) < 3:
                    parts = re.split(r"\s+", line)
                if len(parts) >= 3:
                    samples.append(SampleRecord(parts[0], parts[1], parts[2]))
    return samples


def load_dataset_samples(dataset: str, root: Path, data_root: Path, list_file: Path | None, sample_file: Path | None) -> list[SampleRecord]:
    if sample_file is not None:
        return parse_samples(sample_file)

    list_path = list_file or Path(DATASET_LISTS[dataset]).expanduser()
    if not list_path.is_absolute():
        list_path = root / list_path
    pairs = read_pairs(list_path)
    return [
        SampleRecord(sample_id=sample_id_from_path(rgb_rel, idx), rgb_rel=rgb_rel, depth_rel=depth_rel)
        for idx, (rgb_rel, depth_rel) in enumerate(pairs)
    ]


def parse_patch_boxes(raw: str | None) -> list[tuple[int, int, int, int]]:
    boxes: list[tuple[int, int, int, int]] = []
    if not raw:
        return boxes
    for item in re.split(r"[;|]", raw):
        values = [v for v in re.split(r"[,\s]+", item.strip()) if v]
        if len(values) < 4:
            continue
        try:
            x, y, w, h = [int(round(float(v))) for v in values[:4]]
        except ValueError:
            continue
        if w > 0 and h > 0:
            boxes.append((x, y, w, h))
    return boxes


def clip_crop(crop: tuple[int, int, int, int], shape: tuple[int, int]) -> tuple[int, int, int, int]:
    h, w = shape
    x, y, cw, ch = crop
    cw = max(1, min(int(cw), w))
    ch = max(1, min(int(ch), h))
    x = max(0, min(int(x), w - cw))
    y = max(0, min(int(y), h - ch))
    return x, y, cw, ch


def crop_center(crop: tuple[int, int, int, int]) -> tuple[float, float]:
    x, y, w, h = crop
    return x + 0.5 * w, y + 0.5 * h


def robust_normalize(arr: np.ndarray, valid: np.ndarray | None = None, p_low: float = 2.0, p_high: float = 98.0) -> np.ndarray:
    arr = arr.astype(np.float32, copy=False)
    if valid is not None:
        vals = arr[np.asarray(valid, dtype=bool) & np.isfinite(arr)]
    else:
        vals = arr[np.isfinite(arr)]
    if vals.size < 16:
        return np.zeros_like(arr, dtype=np.float32)
    lo, hi = np.percentile(vals, [p_low, p_high])
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        lo, hi = float(np.nanmin(vals)), float(np.nanmax(vals))
    if hi <= lo:
        return np.zeros_like(arr, dtype=np.float32)
    return np.clip((arr - lo) / (hi - lo), 0.0, 1.0).astype(np.float32, copy=False)


def gradient_mag(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float32)
    gy, gx = np.gradient(arr)
    return np.sqrt(gx * gx + gy * gy).astype(np.float32, copy=False)


def rgb_to_gray_array(rgb: Image.Image) -> np.ndarray:
    arr = np.asarray(rgb.convert("RGB"), dtype=np.float32) / 255.0
    return 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]


def box_sum(arr: np.ndarray, box_h: int, box_w: int) -> np.ndarray:
    """Fast valid box sum for all top-left positions."""
    arr = np.asarray(arr, dtype=np.float32)
    box_h = max(1, int(box_h))
    box_w = max(1, int(box_w))
    if arr.shape[0] < box_h or arr.shape[1] < box_w:
        return np.zeros((0, 0), dtype=np.float32)
    padded = np.pad(arr, ((1, 0), (1, 0)), mode="constant", constant_values=0)
    integral = padded.cumsum(axis=0).cumsum(axis=1)
    return integral[box_h:, box_w:] - integral[:-box_h, box_w:] - integral[box_h:, :-box_w] + integral[:-box_h, :-box_w]


def shift_no_wrap(arr: np.ndarray, dy: int, dx: int, fill: float = 0.0) -> np.ndarray:
    out = np.full_like(arr, fill)
    h, w = arr.shape
    y_src0 = max(0, -dy)
    y_src1 = min(h, h - dy)
    x_src0 = max(0, -dx)
    x_src1 = min(w, w - dx)
    y_dst0 = max(0, dy)
    y_dst1 = min(h, h + dy)
    x_dst0 = max(0, dx)
    x_dst1 = min(w, w + dx)
    if y_src1 > y_src0 and x_src1 > x_src0:
        out[y_dst0:y_dst1, x_dst0:x_dst1] = arr[y_src0:y_src1, x_src0:x_src1]
    return out


# --------------------------- image/depth visualization ---------------------------


def load_rgb(path: Path, shape: tuple[int, int]) -> Image.Image:
    target_h, target_w = shape
    img = Image.open(path).convert("RGB")
    if img.size != (target_w, target_h):
        img = img.resize((target_w, target_h), RESAMPLE_BILINEAR)
    return img


def fill_invalid_depth(depth: np.ndarray, valid: np.ndarray | None, mode: str, max_iter: int = 64) -> np.ndarray:
    depth = depth.astype(np.float32, copy=True)
    if valid is None or mode in {"mask", "none"}:
        return depth
    valid = valid.astype(bool, copy=False) & np.isfinite(depth)
    if valid.all():
        return depth
    if not valid.any():
        return np.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0)

    fill_value = float(np.median(depth[valid]))
    filled = np.where(valid, depth, fill_value).astype(np.float32, copy=False)
    if mode == "median":
        return filled
    if mode != "nearest":
        raise ValueError(f"Unsupported invalid fill mode: {mode}")

    try:
        from scipy import ndimage

        nearest_indices = ndimage.distance_transform_edt(~valid, return_distances=False, return_indices=True)
        filled[~valid] = depth[tuple(index[~valid] for index in nearest_indices)]
        return filled
    except Exception:
        pass

    known = valid.copy()
    for _ in range(max_iter):
        if known.all():
            break
        accum = np.zeros_like(filled, dtype=np.float32)
        count = np.zeros_like(filled, dtype=np.float32)
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            neighbor_known = shift_no_wrap(known.astype(np.float32), dy, dx, 0.0)
            neighbor_value = shift_no_wrap(filled, dy, dx, fill_value)
            accum += neighbor_value * neighbor_known
            count += neighbor_known
        update = (~known) & (count > 0)
        if not update.any():
            break
        filled[update] = accum[update] / count[update]
        known[update] = True
    filled[~known] = fill_value
    return filled


def smooth_depth_for_display(depth: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0:
        return depth
    try:
        import cv2

        ksize = max(3, int(round(float(sigma) * 6.0)) | 1)
        return cv2.GaussianBlur(depth.astype(np.float32), (ksize, ksize), float(sigma))
    except Exception:
        image = Image.fromarray(depth.astype(np.float32), mode="F")
        return np.asarray(image.filter(ImageFilter.GaussianBlur(radius=float(sigma))), dtype=np.float32)


def colorize_depth(
    depth: np.ndarray,
    valid: np.ndarray | None,
    vmin: float,
    vmax: float,
    cmap_name: str,
    invalid_color: str,
    invalid_fill: str,
    smooth_sigma: float,
    invert: bool = False,
) -> Image.Image:
    import matplotlib.cm as cm

    display_depth = fill_invalid_depth(depth, valid, invalid_fill)
    display_depth = smooth_depth_for_display(display_depth, smooth_sigma)
    denom = max(float(vmax) - float(vmin), 1e-6)
    norm = np.clip((display_depth.astype(np.float32) - float(vmin)) / denom, 0.0, 1.0)
    if invert:
        norm = 1.0 - norm
    rgb = (cm.get_cmap(cmap_name)(norm)[..., :3] * 255.0).astype(np.uint8)
    if valid is not None and invalid_fill == "mask":
        invalid = ~valid
        if invalid_color == "white":
            rgb[invalid] = 255
        elif invalid_color == "black":
            rgb[invalid] = 0
        elif invalid_color == "min":
            min_rgb = (cm.get_cmap(cmap_name)(0.0)[:3] * np.array(255.0)).astype(np.uint8)
            rgb[invalid] = min_rgb
        elif invalid_color == "keep":
            pass
        else:
            raise ValueError(f"Unsupported invalid color: {invalid_color}")
    return Image.fromarray(rgb, mode="RGB")


# ------------------------------ prediction loading ------------------------------


def resolve_pred_dirs(args: argparse.Namespace, root: Path, dataset: str) -> dict[str, Path]:
    pred_dirs = discover_pred_dirs(root, dataset) if args.auto_discover else {}

    for item in args.pred_dirs or []:
        original_item = item
        target_dataset = None
        if ":" in item and "=" in item and item.index(":") < item.index("="):
            left, rest = item.split(":", 1)
            if left.strip().lower() in DATASETS:
                target_dataset = left.strip().lower()
                item = rest
        if target_dataset is not None and target_dataset != dataset:
            continue
        method, path = parse_method_dir(item)
        path = Path(path).expanduser()
        pred_dirs[method] = path if path.is_absolute() else root / path
        if not pred_dirs[method].exists():
            print(f"[QualViz] Warning: prediction dir from {original_item} does not exist: {pred_dirs[method]}")

    if args.ours_dir:
        path = Path(args.ours_dir).expanduser()
        pred_dirs[args.ours_method] = path if path.is_absolute() else root / path

    for item in args.ours_dirs or []:
        if "=" not in item:
            raise ValueError(f"--ours-dirs item must be DATASET=PATH, got: {item}")
        ds, value = item.split("=", 1)
        ds = ds.strip().lower()
        if ds == dataset:
            path = Path(value).expanduser()
            pred_dirs[args.ours_method] = path if path.is_absolute() else root / path
    return pred_dirs


def resolve_methods(args: argparse.Namespace, pred_dirs: dict[str, Path]) -> list[str]:
    requested = [m.strip() for m in (args.methods or "").split(",") if m.strip()]
    if not requested:
        requested = [m.strip() for m in DEFAULT_METHODS.split(",")]
    by_norm = {normalize_key(method): method for method in pred_dirs}
    resolved: list[str] = []
    missing: list[str] = []
    for method in requested:
        key = normalize_key(method)
        found = by_norm.get(key)
        if found is None and normalize_key(method) == normalize_key(args.ours_method):
            found = by_norm.get(normalize_key(args.ours_method))
        if found is None:
            missing.append(method)
        else:
            resolved.append(found)
    # Append any discovered Ours method if it was not explicitly resolved.
    ours_key = normalize_key(args.ours_method)
    if ours_key in by_norm and by_norm[ours_key] not in resolved:
        resolved.append(by_norm[ours_key])
    # Remove duplicates while preserving order.
    unique: list[str] = []
    seen: set[str] = set()
    for method in resolved:
        key = normalize_key(method)
        if key not in seen:
            unique.append(method)
            seen.add(key)
    if missing:
        print("[QualViz] Requested methods not found and will be skipped:", ", ".join(missing))
        print("[QualViz] Available methods:", ", ".join(sorted(pred_dirs)))
    return unique


def find_ours_key(pred_arrays: dict[str, np.ndarray], ours_method: str) -> str | None:
    ours_norm = normalize_key(ours_method)
    aliases = {ours_norm, "ours", "pano360d", "panocrf", "panocrfours", "pano360dours"}
    for method in pred_arrays:
        if normalize_key(method) in aliases:
            return method
    return None


def load_pred_arrays(
    pred_dirs: dict[str, Path],
    methods: list[str],
    sample_id: str,
    gt: np.ndarray,
    valid: np.ndarray,
    align_mode: str,
    min_depth: float,
    max_depth: float,
) -> dict[str, np.ndarray]:
    pred_arrays: dict[str, np.ndarray] = {}
    for method in methods:
        pred_dir = pred_dirs.get(method)
        if pred_dir is None:
            continue
        pred = load_prediction(pred_dir, sample_id, gt.shape)
        if pred is None:
            continue
        pred = align_prediction(pred, gt, valid, align_mode)
        pred = np.clip(pred.astype(np.float32, copy=False), min_depth, max_depth)
        pred_arrays[method] = pred
    return pred_arrays


# ------------------------------ crop/sample scoring ------------------------------


def compute_crop_size(shape: tuple[int, int], layout: LayoutSpec, args: argparse.Namespace) -> tuple[int, int]:
    h, w = shape
    if args.crop_width > 0 and args.crop_height > 0:
        return max(8, min(args.crop_width, w)), max(8, min(args.crop_height, h))

    crop_h = args.crop_height if args.crop_height > 0 else int(round(h * args.crop_height_ratio))
    crop_h = max(24, min(crop_h, h))
    desired_ratio = max(0.35, layout.zoom_w / max(1, layout.row_h))
    crop_w = args.crop_width if args.crop_width > 0 else int(round(crop_h * desired_ratio))
    crop_w = max(24, min(crop_w, w))
    return crop_w, crop_h


def score_maps_for_crop(
    gt: np.ndarray,
    valid: np.ndarray,
    rgb: Image.Image,
    pred_arrays: dict[str, np.ndarray],
    ours_method: str,
    args: argparse.Namespace,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    h, w = gt.shape
    valid_f = valid.astype(np.float32)
    safe_gt = fill_invalid_depth(gt, valid, "median")
    gt_norm = robust_normalize(safe_gt, valid)

    gt_edge = robust_normalize(gradient_mag(gt_norm), valid, 3.0, 99.5)
    rgb_gray = rgb_to_gray_array(rgb)
    rgb_edge = robust_normalize(gradient_mag(rgb_gray), None, 3.0, 99.5)

    ours_key = find_ours_key(pred_arrays, ours_method)
    if ours_key is not None:
        baselines = [pred for method, pred in pred_arrays.items() if method != ours_key]
    else:
        baselines = list(pred_arrays.values())
    if ours_key is not None and baselines:
        eps = 1e-4
        base_err = np.mean([np.abs(pred - gt) / np.maximum(np.abs(gt), eps) for pred in baselines], axis=0)
        ours_err = np.abs(pred_arrays[ours_key] - gt) / np.maximum(np.abs(gt), eps)
        advantage = np.maximum(base_err - ours_err, 0.0)
        advantage = robust_normalize(advantage, valid, 3.0, 99.0)
    else:
        advantage = np.zeros_like(gt_norm, dtype=np.float32)

    if len(pred_arrays) >= 2:
        stack = np.stack(list(pred_arrays.values()), axis=0)
        disagreement = robust_normalize(np.std(stack, axis=0), valid, 3.0, 99.0)
    else:
        disagreement = np.zeros_like(gt_norm, dtype=np.float32)

    # Good crop regions should have real structure, crisp visual boundaries and, when possible,
    # a visible advantage of Ours over baselines. RGB edge is kept at modest weight so pure texture
    # does not dominate depth structure.
    score = (
        args.score_gt_edge * gt_edge
        + args.score_rgb_edge * rgb_edge
        + args.score_ours_advantage * advantage
        + args.score_method_disagreement * disagreement
    )

    yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    y_prior = np.exp(-0.5 * ((yy - args.crop_y_center) / max(args.crop_y_sigma, 1e-3)) ** 2)
    score = score * valid_f * y_prior

    if args.ignore_top_fraction > 0 or args.ignore_bottom_fraction > 0:
        y0 = int(round(h * args.ignore_top_fraction))
        y1 = int(round(h * (1.0 - args.ignore_bottom_fraction)))
        mask = np.zeros((h, 1), dtype=np.float32)
        mask[max(0, y0) : min(h, y1), :] = 1.0
        score *= mask

    return score.astype(np.float32, copy=False), gt_norm.astype(np.float32, copy=False), valid_f


def crop_overlap_ratio(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix0 = max(ax, bx)
    iy0 = max(ay, by)
    ix1 = min(ax + aw, bx + bw)
    iy1 = min(ay + ah, by + bh)
    inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
    if inter <= 0:
        return 0.0
    return inter / float(max(1, min(aw * ah, bw * bh)))


def select_best_crop(
    gt: np.ndarray,
    valid: np.ndarray,
    rgb: Image.Image,
    pred_arrays: dict[str, np.ndarray],
    sample_patch_boxes: str,
    layout: LayoutSpec,
    args: argparse.Namespace,
) -> tuple[tuple[int, int, int, int], float, float]:
    h, w = gt.shape
    crop_w, crop_h = compute_crop_size((h, w), layout, args)
    score_map, gt_norm, valid_f = score_maps_for_crop(gt, valid, rgb, pred_arrays, args.ours_method, args)

    area = float(max(1, crop_w * crop_h))
    score_sum = box_sum(score_map, crop_h, crop_w)
    valid_sum = box_sum(valid_f, crop_h, crop_w)
    gt_sum = box_sum(gt_norm, crop_h, crop_w)
    gt2_sum = box_sum(gt_norm * gt_norm, crop_h, crop_w)

    if score_sum.size == 0:
        fallback = (max(0, (w - crop_w) // 2), max(0, (h - crop_h) // 2), crop_w, crop_h)
        return fallback, 0.0, 0.0

    valid_ratio = valid_sum / area
    mean_score = score_sum / area
    mean_gt = gt_sum / area
    std_gt = np.sqrt(np.maximum(gt2_sum / area - mean_gt * mean_gt, 0.0))
    patch_score = mean_score * (1.0 + args.score_depth_contrast * std_gt)

    patch_score[valid_ratio < args.patch_min_valid_ratio] = -np.inf

    # Avoid tiny crops pinned against the seam/outer border unless they are genuinely dominant.
    y_margin = int(round(h * args.crop_margin_y_fraction))
    x_margin = int(round(w * args.crop_margin_x_fraction))
    if y_margin > 0:
        patch_score[:y_margin, :] = -np.inf
        bottom_start = max(0, patch_score.shape[0] - y_margin)
        patch_score[bottom_start:, :] = -np.inf
    if x_margin > 0:
        patch_score[:, :x_margin] = -np.inf
        right_start = max(0, patch_score.shape[1] - x_margin)
        patch_score[:, right_start:] = -np.inf

    candidates: list[tuple[float, tuple[int, int, int, int], float]] = []
    finite = np.isfinite(patch_score)
    if finite.any():
        flat_order = np.argsort(patch_score.ravel())[::-1]
        max_candidates = min(args.max_crop_candidates, flat_order.size)
        for flat_idx in flat_order[:max_candidates]:
            y, x = np.unravel_index(int(flat_idx), patch_score.shape)
            sc = float(patch_score[y, x])
            if not np.isfinite(sc):
                break
            candidates.append((sc, (int(x), int(y), crop_w, crop_h), float(valid_ratio[y, x])))

    # If the sample CSV already includes candidate boxes, evaluate them but do not trust them blindly.
    # This allows existing curated boxes to win only when they are actually clear and valid.
    for box in parse_patch_boxes(sample_patch_boxes):
        box = clip_crop(box, (h, w))
        bx, by, bw, bh = box
        if bw < 8 or bh < 8:
            continue
        if by + bh > h or bx + bw > w:
            continue
        region_score = float(np.mean(score_map[by : by + bh, bx : bx + bw]))
        region_valid = float(np.mean(valid_f[by : by + bh, bx : bx + bw]))
        region_std = float(np.std(gt_norm[by : by + bh, bx : bx + bw]))
        if region_valid >= args.patch_min_valid_ratio:
            candidates.append((region_score * (1.0 + args.score_depth_contrast * region_std), box, region_valid))

    if not candidates:
        fallback = (max(0, (w - crop_w) // 2), max(0, (h - crop_h) // 2), crop_w, crop_h)
        return fallback, 0.0, 0.0

    # Prefer candidates that are not only high-scoring but also visually usable:
    # sufficient valid pixels and moderate distance from image borders.
    candidates.sort(key=lambda item: item[0], reverse=True)
    best_score, best_crop, best_valid = candidates[0]
    return best_crop, best_score, best_valid


def score_sample(
    dataset: str,
    sample: SampleRecord,
    data_root: Path,
    pred_dirs: dict[str, Path],
    methods: list[str],
    layout: LayoutSpec,
    args: argparse.Namespace,
) -> ScoredSample | None:
    min_depth, max_depth = DATASET_DEPTH_RANGES[dataset]
    if args.min_depth is not None:
        min_depth = float(args.min_depth)
    if args.max_depth is not None:
        max_depth = float(args.max_depth)

    try:
        gt = load_depth(data_root / sample.depth_rel, dataset)
        valid = np.isfinite(gt) & (gt >= min_depth) & (gt <= max_depth)
        if float(np.mean(valid)) < args.sample_min_valid_ratio:
            return None
        rgb = load_rgb(data_root / sample.rgb_rel, gt.shape)
    except Exception as exc:
        print(f"[QualViz] Skip {dataset}/{sample.sample_id}: failed to load RGB/GT ({exc})")
        return None

    pred_arrays = load_pred_arrays(pred_dirs, methods, sample.sample_id, gt, valid, args.align_mode, min_depth, max_depth)
    if not args.allow_missing_methods and len(pred_arrays) < len(methods):
        missing = [m for m in methods if m not in pred_arrays]
        print(f"[QualViz] Skip {dataset}/{sample.sample_id}: missing predictions: {', '.join(missing)}")
        return None
    if len(pred_arrays) < max(1, args.min_methods_for_scoring):
        return None

    crop, score, crop_valid_ratio = select_best_crop(gt, valid, rgb, pred_arrays, sample.patch_boxes, layout, args)
    # Give a small boost to samples where all requested methods are available.
    completeness = len(pred_arrays) / max(1, len(methods))
    final_score = float(score) * (0.75 + 0.25 * completeness)
    return ScoredSample(dataset, sample, crop, final_score, crop_valid_ratio, len(pred_arrays))


def select_diverse_samples(scored: list[ScoredSample], count: int, args: argparse.Namespace) -> list[ScoredSample]:
    if count <= 0:
        return []
    if args.keep_sample_order:
        return scored[:count]
    scored = sorted(scored, key=lambda item: item.score, reverse=True)
    selected: list[ScoredSample] = []
    selected_ids: set[str] = set()
    for item in scored:
        if item.sample.sample_id in selected_ids:
            continue
        selected.append(item)
        selected_ids.add(item.sample.sample_id)
        if len(selected) >= count:
            break
    return selected


# ------------------------------ figure rendering ------------------------------


def find_font(candidates: list[str], size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    # Check explicit names, common Linux font paths, then Pillow default.
    search_paths = []
    for name in candidates:
        search_paths.append(Path(name))
        search_paths.extend(
            [
                Path("/usr/share/fonts/truetype/msttcorefonts") / name,
                Path("/usr/share/fonts/truetype/dejavu") / name,
                Path("/usr/share/fonts/truetype/liberation2") / name,
                Path("/Library/Fonts") / name,
                Path("C:/Windows/Fonts") / name,
            ]
        )
    for path in search_paths:
        try:
            if path.exists():
                return ImageFont.truetype(str(path), size=size)
        except Exception:
            pass
    for name in candidates:
        try:
            return ImageFont.truetype(name, size=size)
        except Exception:
            continue
    return ImageFont.load_default()


def text_size(draw: ImageDraw.ImageDraw, text: str, font) -> tuple[int, int]:
    if "\n" in text:
        lines = text.split("\n")
        widths = []
        heights = []
        for line in lines:
            bbox = draw.textbbox((0, 0), line, font=font)
            widths.append(bbox[2] - bbox[0])
            heights.append(bbox[3] - bbox[1])
        return max(widths) if widths else 0, sum(heights) + max(0, len(lines) - 1) * 4
    bbox = draw.textbbox((0, 0), text, font=font)
    return bbox[2] - bbox[0], bbox[3] - bbox[1]


def draw_centered_multiline(
    draw: ImageDraw.ImageDraw,
    xy: tuple[int, int],
    wh: tuple[int, int],
    text: str,
    font,
    fill=BLACK,
    line_spacing: int = 4,
) -> None:
    x, y = xy
    w, h = wh
    lines = text.split("\n")
    line_boxes = [draw.textbbox((0, 0), line, font=font) for line in lines]
    line_heights = [box[3] - box[1] for box in line_boxes]
    total_h = sum(line_heights) + line_spacing * max(0, len(lines) - 1)
    yy = y + (h - total_h) // 2
    for line, box, lh in zip(lines, line_boxes, line_heights):
        tw = box[2] - box[0]
        draw.text((x + (w - tw) // 2, yy - box[1]), line, font=font, fill=fill)
        yy += lh + line_spacing


def draw_rect_outline(draw: ImageDraw.ImageDraw, rect: tuple[int, int, int, int], color, width: int) -> None:
    x0, y0, x1, y1 = rect
    for i in range(width):
        draw.rectangle((x0 - i, y0 - i, x1 + i, y1 + i), outline=color)


def resize_panel(image: Image.Image, size: tuple[int, int], resample=RESAMPLE_BILINEAR) -> Image.Image:
    return image.resize(size, resample)


def draw_panel_pair(
    canvas: Image.Image,
    image: Image.Image,
    crop: tuple[int, int, int, int],
    x: int,
    y: int,
    layout: LayoutSpec,
    zoom_resample,
) -> None:
    draw = ImageDraw.Draw(canvas)
    src_w, src_h = image.size
    full = resize_panel(image, (layout.panel_w, layout.row_h), RESAMPLE_BILINEAR)
    crop = clip_crop(crop, (src_h, src_w))
    cx, cy, cw, ch = crop

    scale_x = layout.panel_w / max(1, src_w)
    scale_y = layout.row_h / max(1, src_h)
    rect = (
        x + int(round(cx * scale_x)),
        y + int(round(cy * scale_y)),
        x + int(round((cx + cw) * scale_x)),
        y + int(round((cy + ch) * scale_y)),
    )

    zoom_x = x + layout.panel_w + layout.connector_gap
    zoom_y = y
    zoom = image.crop((cx, cy, cx + cw, cy + ch)).resize((layout.zoom_w, layout.row_h), zoom_resample)

    canvas.paste(full, (x, y))
    canvas.paste(zoom, (zoom_x, zoom_y))

    # Panel borders.
    draw_rect_outline(draw, (x, y, x + layout.panel_w - 1, y + layout.row_h - 1), BLACK, layout.panel_border_w)
    draw_rect_outline(draw, (zoom_x, zoom_y, zoom_x + layout.zoom_w - 1, zoom_y + layout.row_h - 1), RED, layout.zoom_border_w)

    # Red crop box and connectors.
    draw_rect_outline(draw, rect, RED, layout.rect_w)
    src_anchor_x = rect[2]
    src_top_y = rect[1]
    src_bottom_y = rect[3]
    dst_left_x = zoom_x
    draw.line((src_anchor_x, src_top_y, dst_left_x, zoom_y), fill=RED, width=layout.line_w)
    draw.line((src_anchor_x, src_bottom_y, dst_left_x, zoom_y + layout.row_h - 1), fill=RED, width=layout.line_w)


def compute_layout(num_samples: int, args: argparse.Namespace) -> LayoutSpec:
    if args.no_auto_layout:
        return LayoutSpec(
            label_w=args.label_width,
            panel_w=args.panel_width,
            zoom_w=args.zoom_width,
            row_h=args.row_height,
            title_h=args.title_height,
            top_margin=args.top_margin,
            bottom_margin=args.bottom_margin,
            right_margin=args.right_margin,
            row_gap=args.row_gap,
            connector_gap=args.connector_gap,
            group_gap=args.group_gap,
            line_w=args.line_width,
            panel_border_w=args.panel_border_width,
            zoom_border_w=args.zoom_border_width,
            rect_w=args.rect_width,
        )

    # A 3-sample figure needs compact groups; a 2-sample figure can use wider panorama panels.
    if num_samples >= 3:
        return LayoutSpec(
            label_w=args.label_width if args.label_width > 0 else 150,
            panel_w=args.panel_width if args.panel_width > 0 else 520,
            zoom_w=args.zoom_width if args.zoom_width > 0 else 220,
            row_h=args.row_height if args.row_height > 0 else 210,
            title_h=args.title_height if args.title_height > 0 else 70,
            top_margin=args.top_margin,
            bottom_margin=args.bottom_margin,
            right_margin=args.right_margin,
            row_gap=args.row_gap if args.row_gap >= 0 else 14,
            connector_gap=args.connector_gap if args.connector_gap >= 0 else 24,
            group_gap=args.group_gap if args.group_gap >= 0 else 52,
            line_w=args.line_width,
            panel_border_w=args.panel_border_width,
            zoom_border_w=args.zoom_border_width,
            rect_w=args.rect_width,
        )
    return LayoutSpec(
        label_w=args.label_width if args.label_width > 0 else 150,
        panel_w=args.panel_width if args.panel_width > 0 else 760,
        zoom_w=args.zoom_width if args.zoom_width > 0 else 310,
        row_h=args.row_height if args.row_height > 0 else 200,
        title_h=args.title_height if args.title_height > 0 else 70,
        top_margin=args.top_margin,
        bottom_margin=args.bottom_margin,
        right_margin=args.right_margin,
        row_gap=args.row_gap if args.row_gap >= 0 else 14,
        connector_gap=args.connector_gap if args.connector_gap >= 0 else 24,
        group_gap=args.group_gap if args.group_gap >= 0 else 70,
        line_w=args.line_width,
        panel_border_w=args.panel_border_width,
        zoom_border_w=args.zoom_border_width,
        rect_w=args.rect_width,
    )


def render_dataset_figure(dataset: str, items: list[RenderItem], methods: list[str], args: argparse.Namespace) -> Image.Image:
    layout = compute_layout(len(items), args)
    rows: list[tuple[str, str]] = [("RGB", "__rgb__"), ("Ground\nTruth", "__gt__")]
    rows.extend((method, method) for method in methods)

    n_rows = len(rows)
    n_groups = len(items)
    group_w = layout.panel_w + layout.connector_gap + layout.zoom_w
    fig_w = layout.label_w + n_groups * group_w + max(0, n_groups - 1) * layout.group_gap + layout.right_margin
    fig_h = layout.top_margin + layout.title_h + n_rows * layout.row_h + max(0, n_rows - 1) * layout.row_gap + layout.bottom_margin

    canvas = Image.new("RGB", (fig_w, fig_h), WHITE)
    draw = ImageDraw.Draw(canvas)

    title_font = find_font(["Times New Roman.ttf", "Times New Roman", "DejaVuSerif.ttf", "LiberationSerif-Regular.ttf"], args.title_font_size)
    row_font = find_font(["Times New Roman.ttf", "Times New Roman", "DejaVuSerif.ttf", "LiberationSerif-Regular.ttf"], args.row_font_size)

    title = DATASET_TITLES.get(dataset, dataset)
    bbox = draw.textbbox((0, 0), title, font=title_font)
    tw = bbox[2] - bbox[0]
    draw.text(((fig_w - tw) // 2, layout.top_margin + (layout.title_h - (bbox[3] - bbox[1])) // 2 - bbox[1]), title, fill=BLACK, font=title_font)

    zoom_resample = {
        "nearest": RESAMPLE_NEAREST,
        "bilinear": RESAMPLE_BILINEAR,
        "bicubic": RESAMPLE_BICUBIC,
        "lanczos": RESAMPLE_LANCZOS,
    }[args.zoom_resample]

    y0 = layout.top_margin + layout.title_h
    for row_idx, (row_label, key) in enumerate(rows):
        y = y0 + row_idx * (layout.row_h + layout.row_gap)
        draw_centered_multiline(draw, (0, y), (layout.label_w - 10, layout.row_h), row_label, row_font, BLACK)

        for group_idx, item in enumerate(items):
            x = layout.label_w + group_idx * (group_w + layout.group_gap)
            if key == "__rgb__":
                image = item.rgb
            elif key == "__gt__":
                image = item.gt_image
            else:
                image = item.pred_images.get(key)
                if image is None:
                    # Missing method placeholder; normally avoided unless --allow-missing-methods is set.
                    image = Image.new("RGB", item.gt_image.size, WHITE)
                    placeholder_draw = ImageDraw.Draw(image)
                    placeholder_draw.text((20, 20), f"Missing: {key}", fill=BLACK, font=row_font)
            draw_panel_pair(canvas, image, item.crop, x, y, layout, zoom_resample)

    return canvas


# ------------------------------ dataset rendering ------------------------------


def make_render_item(
    scored: ScoredSample,
    data_root: Path,
    pred_dirs: dict[str, Path],
    methods: list[str],
    args: argparse.Namespace,
) -> RenderItem | None:
    dataset = scored.dataset
    min_depth, max_depth = DATASET_DEPTH_RANGES[dataset]
    if args.min_depth is not None:
        min_depth = float(args.min_depth)
    if args.max_depth is not None:
        max_depth = float(args.max_depth)
    vmin = min_depth if args.vmin is None else float(args.vmin)
    vmax = max_depth if args.vmax is None else float(args.vmax)

    try:
        gt = load_depth(data_root / scored.sample.depth_rel, dataset)
        valid = np.isfinite(gt) & (gt >= min_depth) & (gt <= max_depth)
        rgb = load_rgb(data_root / scored.sample.rgb_rel, gt.shape)
    except Exception as exc:
        print(f"[QualViz] Failed to reload {dataset}/{scored.sample.sample_id}: {exc}")
        return None

    pred_arrays = load_pred_arrays(pred_dirs, methods, scored.sample.sample_id, gt, valid, args.align_mode, min_depth, max_depth)
    pred_images = {
        method: colorize_depth(
            pred,
            valid,
            vmin,
            vmax,
            args.cmap,
            args.invalid_color,
            args.invalid_fill,
            args.smooth_depth_sigma,
            invert=args.invert_depth_colormap,
        )
        for method, pred in pred_arrays.items()
    }
    gt_image = colorize_depth(
        gt,
        valid,
        vmin,
        vmax,
        args.cmap,
        args.invalid_color,
        args.invalid_fill,
        args.smooth_depth_sigma,
        invert=args.invert_depth_colormap,
    )
    return RenderItem(dataset, scored.sample, scored.crop, rgb, gt_image, pred_images, scored.score)


def save_selection_csv(path: Path, selected: list[ScoredSample]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["rank", "dataset", "sample_id", "rgb_rel", "depth_rel", "crop_x", "crop_y", "crop_w", "crop_h", "score", "valid_ratio", "method_count"],
        )
        writer.writeheader()
        for rank, item in enumerate(selected, 1):
            x, y, w, h = item.crop
            writer.writerow(
                {
                    "rank": rank,
                    "dataset": item.dataset,
                    "sample_id": item.sample.sample_id,
                    "rgb_rel": item.sample.rgb_rel,
                    "depth_rel": item.sample.depth_rel,
                    "crop_x": x,
                    "crop_y": y,
                    "crop_w": w,
                    "crop_h": h,
                    "score": f"{item.score:.8f}",
                    "valid_ratio": f"{item.valid_ratio:.6f}",
                    "method_count": item.method_count,
                }
            )


def render_one_dataset(dataset: str, args: argparse.Namespace, counts: dict[str, int], sample_files: dict[str, str], data_roots: dict[str, str], list_files: dict[str, str], output_dir: Path) -> Path | None:
    root = Path.cwd()
    data_root = Path(data_roots.get(dataset, args.data_root or DATASET_ROOTS[dataset])).expanduser()
    if not data_root.is_absolute():
        data_root = root / data_root

    list_file = None
    if dataset in list_files:
        list_file = Path(list_files[dataset]).expanduser()
        if not list_file.is_absolute():
            list_file = root / list_file
    elif args.list:
        list_file = Path(args.list).expanduser()
        if not list_file.is_absolute():
            list_file = root / list_file

    sample_file = None
    if dataset in sample_files:
        sample_file = Path(sample_files[dataset]).expanduser()
        if not sample_file.is_absolute():
            sample_file = root / sample_file

    pred_dirs = resolve_pred_dirs(args, root, dataset)
    methods = resolve_methods(args, pred_dirs)
    if not methods:
        print(f"[QualViz] Skip {dataset}: no prediction methods resolved.")
        return None

    print(f"\n[QualViz] Dataset: {dataset}")
    print(f"[QualViz] Data root: {data_root}")
    print("[QualViz] Methods:", ", ".join(methods))
    for method in methods:
        pred_dir = pred_dirs.get(method)
        npy_count = count_npy_files(pred_dir)
        print(f"  {method}: {pred_dir} ({npy_count} npy files)")
        if npy_count == 0:
            print(f"    [QualViz] Warning: no .npy predictions found for {method}.")

    samples = load_dataset_samples(dataset, root, data_root, list_file, sample_file)
    if args.scan_limit > 0:
        samples = samples[: args.scan_limit]
    if not samples:
        print(f"[QualViz] Skip {dataset}: no samples found.")
        return None

    count = counts.get(dataset, DEFAULT_COUNTS[dataset])
    layout_for_scoring = compute_layout(count, args)

    scored: list[ScoredSample] = []
    for idx, sample in enumerate(samples, 1):
        item = score_sample(dataset, sample, data_root, pred_dirs, methods, layout_for_scoring, args)
        if item is not None:
            scored.append(item)
        if idx % max(1, args.progress_every) == 0:
            print(f"[QualViz] {dataset}: scanned {idx}/{len(samples)}, usable {len(scored)}")

    if not scored:
        print(f"[QualViz] Skip {dataset}: no usable scored samples.")
        return None

    selected = select_diverse_samples(scored, count, args)
    if len(selected) < count:
        print(f"[QualViz] Warning: {dataset} requested {count} samples but only selected {len(selected)}.")

    dataset_dir = output_dir / dataset
    ensure_dir(dataset_dir)
    save_selection_csv(dataset_dir / f"{dataset}_selected_samples.csv", selected)

    items: list[RenderItem] = []
    for selected_item in selected:
        render_item = make_render_item(selected_item, data_root, pred_dirs, methods, args)
        if render_item is not None:
            items.append(render_item)

    if not items:
        print(f"[QualViz] Skip {dataset}: selected samples could not be rendered.")
        return None

    figure = render_dataset_figure(dataset, items, methods, args)
    png_path = dataset_dir / f"{dataset}_paper_qualitative_comparison.png"
    figure.save(png_path, dpi=(args.dpi, args.dpi))
    print(f"[QualViz] Saved: {png_path}")

    if args.save_tiff:
        tiff_path = dataset_dir / f"{dataset}_paper_qualitative_comparison.tif"
        figure.save(tiff_path, dpi=(args.dpi, args.dpi), compression="tiff_lzw")
        print(f"[QualViz] Saved: {tiff_path}")
    if args.save_pdf:
        pdf_path = dataset_dir / f"{dataset}_paper_qualitative_comparison.pdf"
        figure.save(pdf_path, resolution=args.dpi)
        print(f"[QualViz] Saved: {pdf_path}")
    return png_path


# ------------------------------ CLI ------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate paper-ready qualitative comparison figures for Matterport3D, Stanford2D3D and HoliCity.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--datasets", default="matterport3d,stanford2d3d,holicity", help="Comma-separated datasets to render.")
    parser.add_argument("--counts", default="matterport3d=3,stanford2d3d=2,holicity=2", help="Number of selected samples per dataset.")
    parser.add_argument("--data-root", default=None, help="Global data root override.")
    parser.add_argument("--data-roots", nargs="*", default=[], help="Dataset-specific roots: DATASET=PATH")
    parser.add_argument("--list", default=None, help="Global list file override.")
    parser.add_argument("--lists", nargs="*", default=[], help="Dataset-specific list files: DATASET=PATH")
    parser.add_argument("--sample-files", nargs="*", default=[], help="Dataset-specific selected/ranked sample files: DATASET=CSV_OR_TXT")
    parser.add_argument("--output-dir", default="paper_qualitative_figures", help="Output directory.")

    parser.add_argument("--methods", default=DEFAULT_METHODS, help="Comma-separated method row order after Ground Truth.")
    parser.add_argument("--ours-method", default="Ours")
    parser.add_argument("--ours-dir", default=None, help="Global Ours prediction dir.")
    parser.add_argument("--ours-dirs", nargs="*", default=[], help="Dataset-specific Ours dirs: DATASET=PATH")
    parser.add_argument("--pred-dirs", nargs="*", default=[], help="Prediction dirs: METHOD=PATH or DATASET:METHOD=PATH")
    parser.add_argument("--no-auto-discover", dest="auto_discover", action="store_false", help="Disable discover_pred_dirs.")
    parser.set_defaults(auto_discover=True)
    parser.add_argument("--allow-missing-methods", action="store_true", help="Render samples even if some method predictions are missing.")
    parser.add_argument("--min-methods-for-scoring", type=int, default=2)
    parser.add_argument("--align-mode", default="median_scale", choices=["none", "median", "median_scale"])

    parser.add_argument("--scan-limit", type=int, default=300, help="Max samples scanned per dataset. Use 0 for all.")
    parser.add_argument("--keep-sample-order", action="store_true", help="Use input sample order instead of automatic score ranking.")
    parser.add_argument("--progress-every", type=int, default=50)
    parser.add_argument("--sample-min-valid-ratio", type=float, default=0.35)

    parser.add_argument("--min-depth", type=float, default=None)
    parser.add_argument("--max-depth", type=float, default=None)
    parser.add_argument("--vmin", type=float, default=None)
    parser.add_argument("--vmax", type=float, default=None)
    parser.add_argument("--cmap", default="turbo")
    parser.add_argument("--invert-depth-colormap", action="store_true")
    parser.add_argument("--invalid-color", default="white", choices=["white", "min", "black", "keep"])
    parser.add_argument("--invalid-fill", default="nearest", choices=["mask", "nearest", "median", "none"], help="nearest is usually cleaner for paper figures.")
    parser.add_argument("--smooth-depth-sigma", type=float, default=0.45)

    # Crop scoring parameters.
    parser.add_argument("--crop-width", type=int, default=0)
    parser.add_argument("--crop-height", type=int, default=0)
    parser.add_argument("--crop-height-ratio", type=float, default=0.30)
    parser.add_argument("--patch-min-valid-ratio", type=float, default=0.78)
    parser.add_argument("--max-crop-candidates", type=int, default=400)
    parser.add_argument("--score-gt-edge", type=float, default=1.00)
    parser.add_argument("--score-rgb-edge", type=float, default=0.35)
    parser.add_argument("--score-ours-advantage", type=float, default=1.15)
    parser.add_argument("--score-method-disagreement", type=float, default=0.25)
    parser.add_argument("--score-depth-contrast", type=float, default=1.25)
    parser.add_argument("--crop-y-center", type=float, default=0.48)
    parser.add_argument("--crop-y-sigma", type=float, default=0.28)
    parser.add_argument("--ignore-top-fraction", type=float, default=0.03)
    parser.add_argument("--ignore-bottom-fraction", type=float, default=0.03)
    parser.add_argument("--crop-margin-x-fraction", type=float, default=0.01)
    parser.add_argument("--crop-margin-y-fraction", type=float, default=0.01)

    # Layout parameters. Leave width/height at 0 for automatic per-dataset layout.
    parser.add_argument("--no-auto-layout", action="store_true")
    parser.add_argument("--label-width", type=int, default=0)
    parser.add_argument("--panel-width", type=int, default=0)
    parser.add_argument("--zoom-width", type=int, default=0)
    parser.add_argument("--row-height", type=int, default=0)
    parser.add_argument("--title-height", type=int, default=0)
    parser.add_argument("--top-margin", type=int, default=18)
    parser.add_argument("--bottom-margin", type=int, default=34)
    parser.add_argument("--right-margin", type=int, default=34)
    parser.add_argument("--row-gap", type=int, default=-1, help="Use -1 for auto.")
    parser.add_argument("--connector-gap", type=int, default=-1, help="Use -1 for auto.")
    parser.add_argument("--group-gap", type=int, default=-1, help="Use -1 for auto.")
    parser.add_argument("--line-width", type=int, default=3)
    parser.add_argument("--panel-border-width", type=int, default=2)
    parser.add_argument("--zoom-border-width", type=int, default=4)
    parser.add_argument("--rect-width", type=int, default=3)
    parser.add_argument("--title-font-size", type=int, default=34)
    parser.add_argument("--row-font-size", type=int, default=25)
    parser.add_argument("--zoom-resample", default="bicubic", choices=["nearest", "bilinear", "bicubic", "lanczos"])

    parser.add_argument("--dpi", type=int, default=600)
    parser.add_argument("--save-tiff", action="store_true")
    parser.add_argument("--save-pdf", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    requested_datasets = [ds.strip().lower() for ds in args.datasets.split(",") if ds.strip()]
    for ds in requested_datasets:
        if ds not in DATASETS:
            raise ValueError(f"Unsupported dataset: {ds}. Allowed: {', '.join(DATASETS)}")

    counts = parse_counts(args.counts)
    data_roots = parse_dataset_key_value(args.data_roots)
    list_files = parse_dataset_key_value(args.lists)
    sample_files = parse_dataset_key_value(args.sample_files)
    output_dir = Path(args.output_dir).expanduser()
    ensure_dir(output_dir)

    saved: list[Path] = []
    for dataset in requested_datasets:
        path = render_one_dataset(dataset, args, counts, sample_files, data_roots, list_files, output_dir)
        if path is not None:
            saved.append(path)

    print("\n[QualViz] Done. Generated paper-ready comparison figures:")
    for path in saved:
        print(f"  {path}")
    if not saved:
        raise SystemExit(
            "[QualViz] No figures were generated. Check that the selected dataset lists match "
            "the saved prediction filenames, and that prediction directories contain "
            "sample_id.npy files under baseline/result/<model>-<dataset>/preds or "
            "tmp/eval_<dataset>/preds."
        )


if __name__ == "__main__":
    main()
