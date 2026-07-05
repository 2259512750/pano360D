from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

try:
    from tqdm.auto import tqdm
except ImportError:
    tqdm = None

from rank_qualitative_samples_plus import (
    DATASET_DEPTH_RANGES,
    DATASET_LISTS,
    DATASET_ROOTS,
    align_prediction,
    discover_pred_dirs,
    load_depth,
    load_prediction,
    make_edge_mask,
    make_visual_detail_map,
    parse_method_dir,
    read_pairs,
    sample_id_from_path,
    select_local_patches,
)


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


def make_progress(iterable, enabled: bool, **kwargs):
    if not enabled:
        return iterable
    if tqdm is None:
        print("tqdm is not installed; running without a progress bar. Install with: pip install tqdm")
        return iterable
    return tqdm(iterable, **kwargs)


def parse_samples(path: Path) -> list[dict[str, str]]:
    samples = []
    if path.suffix.lower() == ".csv":
        with open(path, "r", newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row.get("sample_id") and row.get("rgb_rel") and row.get("depth_rel"):
                    samples.append(
                        {
                            "sample_id": row["sample_id"],
                            "rgb_rel": row["rgb_rel"],
                            "depth_rel": row["depth_rel"],
                            "patch_boxes": row.get("patch_boxes", ""),
                        }
                    )
    else:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.rstrip("\n").split("\t")
                if len(parts) >= 3:
                    samples.append({"sample_id": parts[0], "rgb_rel": parts[1], "depth_rel": parts[2]})
    return samples


def parse_patch_boxes(raw: str | None) -> list[tuple[int, int, int, int]]:
    boxes: list[tuple[int, int, int, int]] = []
    if not raw:
        return boxes
    for item in raw.split(";"):
        values = [v for v in re.split(r"[, ]+", item.strip()) if v]
        if len(values) < 4:
            continue
        try:
            x, y, w, h = [int(float(v)) for v in values[:4]]
        except ValueError:
            continue
        if w > 0 and h > 0:
            boxes.append((x, y, w, h))
    return boxes


def crop_center(crop: tuple[int, int, int, int]) -> tuple[float, float]:
    x, y, w, h = crop
    return x + w * 0.5, y + h * 0.5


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


def crops_are_too_close(
    a: tuple[int, int, int, int],
    b: tuple[int, int, int, int],
    image_shape: tuple[int, int],
    min_center_distance: float,
    min_x_fraction: float,
    max_overlap: float,
) -> bool:
    h, w = image_shape
    acx, acy = crop_center(a)
    bcx, bcy = crop_center(b)
    center_dist = ((acx - bcx) ** 2 + (acy - bcy) ** 2) ** 0.5
    x_dist = abs(acx - bcx)
    min_dim = min(h, w)
    return (
        center_dist < min_center_distance * min_dim
        or x_dist < min_x_fraction * w
        or crop_overlap_ratio(a, b) > max_overlap
    )


def filter_spread_crops(
    crops: list[tuple[int, int, int, int]],
    image_shape: tuple[int, int],
    min_center_distance: float,
    min_x_fraction: float,
    max_overlap: float,
) -> list[tuple[int, int, int, int]]:
    selected: list[tuple[int, int, int, int]] = []
    for crop in crops:
        if any(
            crops_are_too_close(crop, prev, image_shape, min_center_distance, min_x_fraction, max_overlap)
            for prev in selected
        ):
            continue
        selected.append(crop)
    return selected


def select_structure_crops(
    valid: np.ndarray,
    edge: np.ndarray,
    crop_w: int,
    crop_h: int,
    existing: list[tuple[int, int, int, int]],
    num_crops: int,
    min_center_distance: float,
    min_x_fraction: float,
    max_overlap: float,
) -> list[tuple[int, int, int, int]]:
    h, w = valid.shape
    crop_w = max(8, min(int(crop_w), w))
    crop_h = max(8, min(int(crop_h), h))
    # Fallback crop score: prefer dense structural/edge regions rather than plain valid areas.
    score = np.where(valid, edge.astype(np.float32), 0.0)
    sums = box_sum(score, crop_h, crop_w)
    valid_sum = box_sum(valid.astype(np.float32), crop_h, crop_w)
    patch_score = sums / np.maximum(valid_sum, 1.0)
    patch_score *= 1.0 + 0.30 * patch_score
    patch_score[valid_sum < crop_h * crop_w * 0.60] = -np.inf

    selected = list(existing)
    for flat_idx in np.argsort(patch_score.ravel())[::-1]:
        raw_score = float(patch_score.ravel()[flat_idx])
        if not np.isfinite(raw_score):
            break
        y, x = np.unravel_index(int(flat_idx), patch_score.shape)
        crop = (int(x), int(y), crop_w, crop_h)
        if any(crops_are_too_close(crop, prev, (h, w), min_center_distance, min_x_fraction, max_overlap) for prev in selected):
            continue
        selected.append(crop)
        if len(selected) >= num_crops:
            break
    return selected


def load_rgb(path: Path, shape: tuple[int, int]) -> Image.Image:
    target_h, target_w = shape
    img = Image.open(path).convert("RGB")
    if img.size != (target_w, target_h):
        img = img.resize((target_w, target_h), Image.BILINEAR)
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
    except ImportError:
        pass

    known = valid.copy()
    # Iterative neighbor propagation fills small mask holes without drawing mask noise.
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
    except ImportError:
        from PIL import ImageFilter

        image = Image.fromarray(depth.astype(np.float32), mode="F")
        return np.asarray(image.filter(ImageFilter.GaussianBlur(radius=float(sigma))), dtype=np.float32)


def sharpen_depth_for_display(depth: np.ndarray, amount: float, sigma: float) -> np.ndarray:
    if amount <= 0:
        return depth
    sigma = max(float(sigma), 0.4)
    blurred = smooth_depth_for_display(depth, sigma)
    enhanced = depth.astype(np.float32) + float(amount) * (depth.astype(np.float32) - blurred.astype(np.float32))
    return enhanced.astype(np.float32, copy=False)


def colorize_depth(
    depth: np.ndarray,
    valid: np.ndarray | None,
    vmin: float,
    vmax: float,
    cmap_name: str,
    invalid_color: str,
    invalid_fill: str,
    smooth_sigma: float,
    sharpen_amount: float = 0.0,
    sharpen_sigma: float = 1.0,
) -> Image.Image:
    import matplotlib.cm as cm

    display_depth = fill_invalid_depth(depth, valid, invalid_fill)
    display_depth = smooth_depth_for_display(display_depth, smooth_sigma)
    display_depth = sharpen_depth_for_display(display_depth, sharpen_amount, sharpen_sigma)
    denom = max(float(vmax) - float(vmin), 1e-6)
    norm = np.clip((display_depth.astype(np.float32) - float(vmin)) / denom, 0.0, 1.0)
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


def parse_crop(crop: str | None) -> tuple[int, int, int, int] | None:
    if not crop:
        return None
    values = [int(v) for v in re.split(r"[, ]+", crop.strip()) if v]
    if len(values) != 4:
        raise argparse.ArgumentTypeError("--crop must be x,y,w,h")
    return values[0], values[1], values[2], values[3]


def box_sum(arr: np.ndarray, box_h: int, box_w: int) -> np.ndarray:
    padded = np.pad(arr, ((1, 0), (1, 0)), mode="constant")
    integral = padded.cumsum(axis=0).cumsum(axis=1)
    return (
        integral[box_h:, box_w:]
        - integral[:-box_h, box_w:]
        - integral[box_h:, :-box_w]
        + integral[:-box_h, :-box_w]
    )


def auto_crop(
    gt: np.ndarray,
    valid: np.ndarray,
    edge: np.ndarray,
    preds: dict[str, np.ndarray],
    ours_method: str,
    crop_w: int,
    crop_h: int,
) -> tuple[int, int, int, int]:
    h, w = gt.shape
    crop_w = max(8, min(int(crop_w), w))
    crop_h = max(8, min(int(crop_h), h))
    ours = preds.get(ours_method)
    baselines = [pred for method, pred in preds.items() if method != ours_method]
    if ours is not None and baselines:
        base_err = np.mean([np.abs(pred - gt) for pred in baselines], axis=0)
        ours_err = np.abs(ours - gt)
        score = np.maximum(base_err - ours_err, 0.0)
        score = np.where(valid & edge, score, 0.0)
    else:
        fill = float(np.median(gt[valid])) if valid.any() else 0.0
        safe_gt = np.where(valid, gt, fill)
        gy, gx = np.gradient(safe_gt.astype(np.float32))
        score = np.sqrt(gx * gx + gy * gy)
        score = np.where(valid, score, 0.0)

    sums = box_sum(score.astype(np.float32), crop_h, crop_w)
    if sums.size == 0 or float(np.max(sums)) <= 0:
        return max(0, (w - crop_w) // 2), max(0, (h - crop_h) // 2), crop_w, crop_h
    y, x = np.unravel_index(np.argmax(sums), sums.shape)
    return int(x), int(y), crop_w, crop_h


def gradient_magnitude(depth: np.ndarray, valid: np.ndarray) -> np.ndarray:
    if valid.any():
        fill = float(np.median(depth[valid & np.isfinite(depth)])) if np.any(valid & np.isfinite(depth)) else 0.0
    else:
        fill = 0.0
    safe = np.where(valid & np.isfinite(depth), depth, fill).astype(np.float32, copy=False)
    gy, gx = np.gradient(safe)
    return np.where(valid, np.sqrt(gx * gx + gy * gy), 0.0).astype(np.float32, copy=False)


def normalize_map(values: np.ndarray, valid: np.ndarray, percentile: float = 95.0) -> np.ndarray:
    values = np.where(valid & np.isfinite(values), np.maximum(values, 0.0), 0.0).astype(np.float32, copy=False)
    scale_values = values[valid]
    if scale_values.size == 0:
        return values
    scale = float(np.percentile(scale_values, percentile))
    if not np.isfinite(scale) or scale <= 1e-6:
        scale = 1.0
    return np.clip(values / scale, 0.0, 1.0).astype(np.float32, copy=False)


def prediction_visual_quality(pred: np.ndarray, gt: np.ndarray, valid: np.ndarray, edge: np.ndarray) -> float:
    if not valid.any():
        return -float("inf")
    eps = 1e-6
    abs_rel = np.abs(pred - gt) / np.maximum(gt, eps)
    gt_grad = gradient_magnitude(gt, valid)
    pred_grad = gradient_magnitude(pred, valid)
    grad_scale = float(np.percentile(gt_grad[valid], 95.0)) if np.any(valid) else 1.0
    grad_scale = grad_scale if np.isfinite(grad_scale) and grad_scale > 1e-6 else 1.0
    grad_err = np.abs(pred_grad - gt_grad) / grad_scale
    focus = edge if edge.any() else valid
    detail_strength = float(np.mean(normalize_map(pred_grad, valid)[focus])) if focus.any() else 0.0
    return float(-0.65 * np.mean(abs_rel[focus]) - 0.55 * np.mean(grad_err[focus]) + 0.20 * detail_strength)


def order_methods_by_visual_quality(
    methods: list[str],
    pred_arrays: dict[str, np.ndarray],
    gt: np.ndarray,
    valid: np.ndarray,
    edge: np.ndarray,
    ours_method: str,
    enabled: bool,
) -> list[str]:
    available = [method for method in methods if method in pred_arrays]
    if not enabled:
        return available
    ours = [method for method in available if is_ours_method(method, ours_method)]
    baselines = [method for method in available if not is_ours_method(method, ours_method)]
    quality = {method: prediction_visual_quality(pred_arrays[method], gt, valid, edge) for method in available}
    baselines.sort(key=lambda method: quality.get(method, -float("inf")))
    # Baselines go from blurry/less faithful to clearer/more faithful; Ours is placed last
    # to create a visible quality jump before Ground Truth.
    return baselines + ours


def build_visual_crop_score_map(
    gt: np.ndarray,
    valid: np.ndarray,
    edge: np.ndarray,
    preds: dict[str, np.ndarray],
    ours_method: str,
) -> np.ndarray:
    detail = make_visual_detail_map(gt, valid)
    ours = preds.get(ours_method)
    baselines = [pred for method, pred in preds.items() if method != ours_method]
    if ours is None or not baselines:
        return np.where(valid, detail + 0.35 * edge.astype(np.float32), 0.0).astype(np.float32, copy=False)

    depth_scale = float(np.percentile(np.abs(gt[valid]), 95.0)) if valid.any() else 1.0
    depth_scale = depth_scale if np.isfinite(depth_scale) and depth_scale > 1e-6 else 1.0
    ours_err = np.abs(ours - gt)
    base_err = np.stack([np.abs(pred - gt) for pred in baselines], axis=0)
    depth_improve = np.maximum(base_err.mean(axis=0) - ours_err, 0.0) / depth_scale

    gt_grad = gradient_magnitude(gt, valid)
    ours_grad = gradient_magnitude(ours, valid)
    base_grads = np.stack([gradient_magnitude(pred, valid) for pred in baselines], axis=0)
    grad_scale = float(np.percentile(gt_grad[valid], 95.0)) if valid.any() else 1.0
    grad_scale = grad_scale if np.isfinite(grad_scale) and grad_scale > 1e-6 else 1.0
    grad_improve = np.maximum(
        np.abs(base_grads - gt_grad).mean(axis=0) - np.abs(ours_grad - gt_grad),
        0.0,
    ) / grad_scale
    disagreement = normalize_map(np.std(np.stack([ours] + baselines, axis=0), axis=0), valid, 95.0)
    score = (0.60 * depth_improve + 0.90 * grad_improve + 0.25 * disagreement)
    score *= 0.30 + 0.70 * detail + 0.35 * edge.astype(np.float32)
    return np.where(valid, score, 0.0).astype(np.float32, copy=False)


def score_crop(crop: tuple[int, int, int, int], score_map: np.ndarray, valid: np.ndarray) -> float:
    x, y, w, h = crop
    h_img, w_img = valid.shape
    x0 = max(0, min(int(x), w_img - 1))
    y0 = max(0, min(int(y), h_img - 1))
    x1 = max(x0 + 1, min(int(x + w), w_img))
    y1 = max(y0 + 1, min(int(y + h), h_img))
    patch_valid = valid[y0:y1, x0:x1]
    if patch_valid.size == 0 or float(patch_valid.mean()) < 0.50:
        return -float("inf")
    return float(np.mean(score_map[y0:y1, x0:x1][patch_valid]))


def rank_visual_crops(
    crops: list[tuple[int, int, int, int]],
    gt: np.ndarray,
    valid: np.ndarray,
    edge: np.ndarray,
    preds: dict[str, np.ndarray],
    ours_method: str,
    num_crops: int,
    min_center_distance: float,
    min_x_fraction: float,
    max_overlap: float,
) -> list[tuple[int, int, int, int]]:
    if not crops:
        return []
    score_map = build_visual_crop_score_map(gt, valid, edge, preds, ours_method)
    unique: list[tuple[int, int, int, int]] = []
    seen = set()
    for crop in crops:
        key = tuple(int(v) for v in crop)
        if key in seen:
            continue
        seen.add(key)
        unique.append(key)
    ranked = sorted(unique, key=lambda crop: score_crop(crop, score_map, valid), reverse=True)
    selected: list[tuple[int, int, int, int]] = []
    for crop in ranked:
        if not np.isfinite(score_crop(crop, score_map, valid)):
            continue
        if any(crops_are_too_close(crop, prev, valid.shape, min_center_distance, min_x_fraction, max_overlap) for prev in selected):
            continue
        selected.append(crop)
        if len(selected) >= num_crops:
            break
    return selected


def draw_rect(img: Image.Image, crop: tuple[int, int, int, int], scale_x: float, scale_y: float, color=(255, 0, 0)):
    x, y, w, h = crop
    rect = [
        int(round(x * scale_x)),
        int(round(y * scale_y)),
        int(round((x + w) * scale_x)),
        int(round((y + h) * scale_y)),
    ]
    draw = ImageDraw.Draw(img)
    for offset in range(3):
        draw.rectangle(
            [rect[0] - offset, rect[1] - offset, rect[2] + offset, rect[3] + offset],
            outline=color,
        )


def draw_rects(
    img: Image.Image,
    crops: list[tuple[int, int, int, int]],
    scale_x: float,
    scale_y: float,
    colors: list[tuple[int, int, int]],
):
    for idx, crop in enumerate(crops):
        draw_rect(img, crop, scale_x, scale_y, colors[idx % len(colors)])


def make_row(
    label: str,
    image: Image.Image,
    crop: tuple[int, int, int, int],
    label_w: int,
    full_w: int,
    zoom_w: int,
    gap: int,
    font,
) -> Image.Image:
    src_w, src_h = image.size
    full_h = max(1, int(round(src_h * full_w / src_w)))
    full = image.resize((full_w, full_h), Image.BICUBIC)
    scale_x = full_w / src_w
    scale_y = full_h / src_h
    draw_rect(full, crop, scale_x, scale_y)

    x, y, w, h = crop
    zoom_h = max(1, int(round(zoom_w * h / max(w, 1))))
    zoom = image.crop((x, y, x + w, y + h)).resize((zoom_w, zoom_h), Image.BILINEAR)
    draw = ImageDraw.Draw(zoom)
    for offset in range(3):
        draw.rectangle([offset, offset, zoom_w - 1 - offset, zoom_h - 1 - offset], outline=(255, 0, 0))

    row_h = max(full_h, zoom_h)
    row = Image.new("RGB", (label_w + full_w + gap + zoom_w, row_h), "white")
    draw = ImageDraw.Draw(row)
    text_bbox = draw.textbbox((0, 0), label, font=font)
    text_h = text_bbox[3] - text_bbox[1]
    draw.text((8, max(0, (row_h - text_h) // 2)), label, fill=(0, 0, 0), font=font)
    row.paste(full, (label_w, 0))
    row.paste(zoom, (label_w + full_w + gap, 0))
    return row


def make_zoom_strip(
    image: Image.Image,
    crops: list[tuple[int, int, int, int]],
    cell_w: int,
    cell_h: int,
    colors: list[tuple[int, int, int]],
    resample,
    gap: int = 4,
) -> Image.Image:
    if not crops:
        return Image.new("RGB", (cell_w, cell_h), "white")
    patch_w = max(1, (cell_w - gap * (len(crops) - 1)) // len(crops))
    strip = Image.new("RGB", (cell_w, cell_h), "white")
    for idx, (x, y, w, h) in enumerate(crops):
        crop = image.crop((x, y, x + w, y + h)).resize((patch_w, cell_h), resample)
        draw = ImageDraw.Draw(crop)
        color = colors[idx % len(colors)]
        for offset in range(3):
            draw.rectangle([offset, offset, patch_w - 1 - offset, cell_h - 1 - offset], outline=color)
        strip.paste(crop, (idx * (patch_w + gap), 0))
    return strip


def make_paper_cell(
    title: str,
    image: Image.Image,
    crops: list[tuple[int, int, int, int]],
    panel_w: int,
    panel_h: int,
    zoom_h: int,
    font,
    colors: list[tuple[int, int, int]],
    title_h: int,
    zoom_resample,
    patch_gap: int,
) -> Image.Image:
    src_w, src_h = image.size
    full = image.resize((panel_w, panel_h), Image.BICUBIC)
    draw_rects(full, crops, panel_w / src_w, panel_h / src_h, colors)
    zoom = make_zoom_strip(image, crops, panel_w, zoom_h, colors, zoom_resample, gap=patch_gap)

    cell = Image.new("RGB", (panel_w, panel_h + zoom_h + title_h), "white")
    cell.paste(full, (0, 0))
    cell.paste(zoom, (0, panel_h))
    draw = ImageDraw.Draw(cell)
    bbox = draw.textbbox((0, 0), title, font=font)
    text_w = bbox[2] - bbox[0]
    draw.text(((panel_w - text_w) // 2, panel_h + zoom_h + 2), title, fill=(0, 0, 0), font=font)
    return cell


def is_ours_method(method: str, ours_method: str) -> bool:
    normalized = method.strip().lower()
    ours = ours_method.strip().lower()
    aliases = {
        ours,
        "ours",
        "pano360d",
        "pano360d (ours)",
        "panocrf (ours)",
    }
    return normalized in aliases


def make_paper_block(
    dataset_label: str,
    sample_id: str,
    rgb: Image.Image,
    gt_image: Image.Image,
    pred_images: dict[str, Image.Image],
    methods: list[str],
    crops: list[tuple[int, int, int, int]],
    panel_w: int,
    panel_h: int,
    zoom_h: int,
    label_w: int,
    gap: int,
    font,
    label_font,
    colors: list[tuple[int, int, int]],
    ours_method: str,
    gt_position: str,
    zoom_resample,
    vertical_label: bool,
    title_h: int,
    patch_gap: int,
) -> Image.Image:
    method_titles = [m for m in methods if m in pred_images]
    titles = ["RGB"]
    images = [rgb]
    if gt_position == "after-rgb":
        titles.append("Ground Truth")
        images.append(gt_image)
    for method in method_titles:
        titles.append(method)
        images.append(pred_images[method])
        if gt_position == "after-ours" and is_ours_method(method, ours_method):
            titles.append("Ground Truth")
            images.append(gt_image)
    if "Ground Truth" not in titles:
        titles.append("Ground Truth")
        images.append(gt_image)

    cells = [
        make_paper_cell(title, image, crops, panel_w, panel_h, zoom_h, font, colors, title_h, zoom_resample, patch_gap)
        for title, image in zip(titles, images)
    ]
    block_w = label_w + sum(cell.width for cell in cells) + gap * (len(cells) - 1)
    block_h = max(cell.height for cell in cells)
    block = Image.new("RGB", (block_w, block_h), "white")

    label = dataset_label or sample_id
    label_img = Image.new("RGB", (label_w, block_h), "white")
    if vertical_label:
        tmp = Image.new("RGB", (block_h, label_w), "white")
        tmp_draw = ImageDraw.Draw(tmp)
        bbox = tmp_draw.textbbox((0, 0), label, font=label_font)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        tmp_draw.text(((block_h - tw) // 2, (label_w - th) // 2), label, fill=(0, 0, 0), font=label_font)
        label_img = tmp.rotate(90, expand=True)
    else:
        label_draw = ImageDraw.Draw(label_img)
        bbox = label_draw.textbbox((0, 0), label, font=label_font)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        label_draw.text(((label_w - tw) // 2, (block_h - th) // 2), label, fill=(0, 0, 0), font=label_font)
    block.paste(label_img, (0, 0))

    x = label_w
    for cell in cells:
        block.paste(cell, (x, 0))
        x += cell.width + gap
    return block


def resolve_pred_dirs(args, root: Path, dataset: str) -> dict[str, Path]:
    pred_dirs = discover_pred_dirs(root, dataset) if args.auto_discover else {}
    for item in args.pred_dirs:
        method, path = parse_method_dir(item)
        pred_dirs[method] = path if path.is_absolute() else root / path
    if args.ours_dir:
        path = Path(args.ours_dir).expanduser()
        pred_dirs[args.ours_method] = path if path.is_absolute() else root / path
    return pred_dirs


def normalize_method_name(method: str) -> str:
    return re.sub(r"[^0-9a-z]+", "", method.lower())


def resolve_methods(args, pred_dirs: dict[str, Path]) -> list[str]:
    if args.methods:
        requested = [m.strip() for m in args.methods.split(",") if m.strip()]
        by_normalized = {normalize_method_name(method): method for method in pred_dirs}
        methods = []
        missing = []
        for method in requested:
            resolved = by_normalized.get(normalize_method_name(method))
            if resolved is None:
                missing.append(method)
                continue
            methods.append(resolved)
        if missing:
            print("[QualViz] Requested methods not found and will be skipped:", ", ".join(missing))
            print("[QualViz] Available methods:", ", ".join(sorted(pred_dirs)))
        return methods
    methods = sorted([m for m in pred_dirs if m != args.ours_method])
    if args.ours_method in pred_dirs:
        methods.append(args.ours_method)
    return methods


def main():
    parser = argparse.ArgumentParser(description="Render qualitative RGB/GT/prediction comparison figures.")
    parser.add_argument("--dataset", required=True, choices=["matterport3d", "stanford2d3d", "holicity"])
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--list", default=None)
    parser.add_argument("--samples", default=None, help="Top txt or candidates CSV from rank_qualitative_samples.py.")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--max-samples", type=int, default=8)
    parser.add_argument("--min-depth", type=float, default=None)
    parser.add_argument("--max-depth", type=float, default=None)
    parser.add_argument("--vmin", type=float, default=None)
    parser.add_argument("--vmax", type=float, default=None)
    parser.add_argument("--cmap", default="turbo")
    parser.add_argument(
        "--invalid-color",
        default="white",
        choices=["white", "min", "black", "keep"],
        help="Color for invalid GT-mask pixels in depth heatmaps.",
    )
    parser.add_argument("--align-mode", default="median_scale", choices=["none", "median", "median_scale"])
    parser.add_argument("--ours-method", default="Ours")
    parser.add_argument("--ours-dir", default=None)
    parser.add_argument("--pred-dirs", nargs="*", default=[], help="Extra/override prediction dirs: METHOD=PATH")
    parser.add_argument("--no-auto-discover", dest="auto_discover", action="store_false")
    parser.add_argument("--methods", default="", help="Comma-separated method order, excluding RGB/GT.")
    parser.add_argument("--layout", default="paper", choices=["paper", "vertical"])
    parser.add_argument(
        "--paper-preset",
        default="default",
        choices=["default", "compact"],
        help="compact approximates common paper qualitative layouts with tight gaps and vertical dataset labels.",
    )
    parser.add_argument(
        "--gt-position",
        default="after-ours",
        choices=["after-ours", "after-rgb", "end"],
        help="Column placement of Ground Truth in paper layout.",
    )
    parser.add_argument("--crop", default=None, help="Manual crop box: x,y,w,h in GT/image pixel coordinates.")
    parser.add_argument("--crop-width", type=int, default=0)
    parser.add_argument("--crop-height", type=int, default=0)
    parser.add_argument("--num-crops", type=int, default=2)
    parser.add_argument("--min-crop-center-distance", type=float, default=0.0)
    parser.add_argument("--min-crop-x-fraction", type=float, default=0.0)
    parser.add_argument("--max-crop-overlap", type=float, default=0.2)
    parser.add_argument("--patch-stride", type=int, default=8)
    parser.add_argument("--patch-structure-weight", type=float, default=0.8)
    parser.add_argument("--patch-edge-weight", type=float, default=0.6)
    parser.add_argument("--patch-min-valid-ratio", type=float, default=0.75)
    parser.add_argument("--edge-percentile", type=float, default=85.0)
    parser.add_argument("--panel-width", type=int, default=512)
    parser.add_argument("--panel-height", type=int, default=0)
    parser.add_argument("--zoom-width", type=int, default=256)
    parser.add_argument("--zoom-height", type=int, default=160)
    parser.add_argument(
        "--zoom-resample",
        default="bicubic",
        choices=["nearest", "bilinear", "bicubic"],
        help="Resampling for zoomed heatmap patches. nearest preserves colors best.",
    )
    parser.add_argument(
        "--invalid-fill",
        default="mask",
        choices=["mask", "nearest", "median", "none"],
        help="How to handle invalid mask pixels before colorizing. nearest is best for smooth paper figures.",
    )
    parser.add_argument("--smooth-depth-sigma", type=float, default=0.25)
    parser.add_argument("--display-sharpen", type=float, default=0.28, help="Uniform unsharp enhancement for all depth heatmaps.")
    parser.add_argument("--display-sharpen-sigma", type=float, default=1.0)
    parser.add_argument(
        "--method-order",
        default="quality",
        choices=["quality", "given"],
        help="quality sorts baselines from blurry/less faithful to clearer/more faithful and keeps Ours last.",
    )
    parser.add_argument("--label-width", type=int, default=150)
    parser.add_argument("--vertical-label", action="store_true")
    parser.add_argument("--title-height", type=int, default=24)
    parser.add_argument("--patch-gap", type=int, default=4)
    parser.add_argument("--row-gap", type=int, default=10)
    parser.add_argument("--column-gap", type=int, default=12)
    parser.add_argument("--dataset-label", default=None)
    parser.add_argument("--combined-name", default="qualitative_overview.png")
    parser.add_argument("--no-progress", dest="progress", action="store_false", help="Disable tqdm progress bar.")
    parser.set_defaults(auto_discover=True)
    parser.set_defaults(progress=True)
    args = parser.parse_args()

    if args.paper_preset == "compact":
        if args.panel_width == 512:
            args.panel_width = 270
        if args.panel_height == 0:
            args.panel_height = 135
        if args.zoom_height == 160:
            args.zoom_height = 112
        if args.label_width == 150:
            args.label_width = 82
        if args.title_height == 24:
            args.title_height = 18
        if args.patch_gap == 4:
            args.patch_gap = 2
        if args.min_crop_center_distance == 0.0:
            args.min_crop_center_distance = 0.38
        if args.min_crop_x_fraction == 0.0:
            args.min_crop_x_fraction = 0.18
        if args.column_gap == 12:
            args.column_gap = 2
        if args.row_gap == 10:
            args.row_gap = 4
        if args.invalid_fill == "mask":
            args.invalid_fill = "nearest"
        if args.smooth_depth_sigma == 0.25:
            args.smooth_depth_sigma = 0.35
        if args.display_sharpen == 0.28:
            args.display_sharpen = 0.35
        args.vertical_label = True

    root = Path.cwd()
    dataset = args.dataset.lower()
    data_root = Path(args.data_root or DATASET_ROOTS[dataset]).expanduser()
    min_depth, max_depth = DATASET_DEPTH_RANGES[dataset]
    if args.min_depth is not None:
        min_depth = float(args.min_depth)
    if args.max_depth is not None:
        max_depth = float(args.max_depth)
    vmin = min_depth if args.vmin is None else float(args.vmin)
    vmax = max_depth if args.vmax is None else float(args.vmax)

    if args.samples:
        samples = parse_samples(Path(args.samples))
    else:
        list_path = Path(args.list or DATASET_LISTS[dataset]).expanduser()
        if not list_path.is_absolute():
            list_path = root / list_path
        pairs = read_pairs(list_path)
        samples = [
            {"sample_id": sample_id_from_path(rgb_rel, i), "rgb_rel": rgb_rel, "depth_rel": depth_rel}
            for i, (rgb_rel, depth_rel) in enumerate(pairs)
        ]
    samples = samples[: args.max_samples]
    if not samples:
        raise RuntimeError("No samples to render.")

    pred_dirs = resolve_pred_dirs(args, root, dataset)
    methods = resolve_methods(args, pred_dirs)
    if not methods:
        raise RuntimeError("No prediction methods found. Pass --pred-dirs METHOD=PATH ...")
    print("[QualViz] Prediction dirs:")
    for method, pred_dir in sorted(pred_dirs.items()):
        print(f"  {method}: {pred_dir}")
    print("[QualViz] Rendering methods:", ", ".join(methods))

    output_dir = Path(args.output_dir or root / "tmp" / "qualitative" / dataset / "figures")
    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        font = ImageFont.truetype("Times New Roman.ttf", 22)
        label_font = ImageFont.truetype("Times New Roman.ttf", 24)
    except OSError:
        font = ImageFont.load_default()
        label_font = font
    manual_crop = parse_crop(args.crop)
    colors = [(255, 0, 0), (235, 210, 0), (0, 180, 255), (0, 180, 0)]
    resample_modes = {
        "nearest": Image.NEAREST,
        "bilinear": Image.BILINEAR,
        "bicubic": Image.BICUBIC,
    }
    zoom_resample = resample_modes[args.zoom_resample]

    saved = []
    combined_blocks = []
    progress_stats = {"missing_pred": 0}
    sample_iter = make_progress(
        enumerate(samples, 1),
        enabled=args.progress,
        total=len(samples),
        desc=f"Rendering {dataset}",
        unit="sample",
        dynamic_ncols=True,
    )

    def update_progress_postfix() -> None:
        if not hasattr(sample_iter, "set_postfix"):
            return
        sample_iter.set_postfix(saved=len(saved), missing_pred=progress_stats["missing_pred"], refresh=False)

    def progress_write(message: str) -> None:
        if args.progress and tqdm is not None:
            tqdm.write(message)
        else:
            print(message)

    for rank, sample in sample_iter:
        sample_id = sample["sample_id"]
        gt = load_depth(data_root / sample["depth_rel"], dataset)
        valid = np.isfinite(gt) & (gt >= min_depth) & (gt <= max_depth)
        edge = make_edge_mask(gt, valid, args.edge_percentile)
        rgb = load_rgb(data_root / sample["rgb_rel"], gt.shape)

        pred_arrays: dict[str, np.ndarray] = {}
        pred_images: dict[str, Image.Image] = {}
        for method in methods:
            pred = load_prediction(pred_dirs[method], sample_id, gt.shape)
            if pred is None:
                continue
            pred = align_prediction(pred, gt, valid, args.align_mode)
            pred = np.clip(pred, min_depth, max_depth)
            pred_arrays[method] = pred
            pred_images[method] = colorize_depth(
                pred,
                valid,
                vmin,
                vmax,
                args.cmap,
                args.invalid_color,
                args.invalid_fill,
                args.smooth_depth_sigma,
                args.display_sharpen,
                args.display_sharpen_sigma,
            )

        render_methods = order_methods_by_visual_quality(
            methods,
            pred_arrays,
            gt,
            valid,
            edge,
            args.ours_method,
            args.method_order == "quality",
        )

        if manual_crop is not None:
            crops = [manual_crop]
        else:
            crop_w = args.crop_width or max(64, int(gt.shape[1] * 0.22))
            crop_h = args.crop_height or max(48, int(gt.shape[0] * 0.22))
            candidate_crops: list[tuple[int, int, int, int]] = []
            if sample.get("patch_boxes"):
                candidate_crops.extend(parse_patch_boxes(sample.get("patch_boxes")))

            patches, _ = select_local_patches(
                gt=gt,
                valid=valid,
                edge=edge,
                preds=pred_arrays,
                ours_method=args.ours_method,
                patch_w=crop_w,
                patch_h=crop_h,
                num_patches=max(args.num_crops * 12, args.num_crops),
                stride=args.patch_stride,
                structure_weight=args.patch_structure_weight,
                edge_weight=args.patch_edge_weight,
                min_valid_ratio=args.patch_min_valid_ratio,
                overlap_threshold=min(args.max_crop_overlap, 0.05),
            )
            candidate_crops.extend((x, y, w, h) for x, y, w, h, _ in patches)

            if len(candidate_crops) < args.num_crops:
                candidate_crops.extend(
                    select_structure_crops(
                        valid,
                        edge,
                        crop_w,
                        crop_h,
                        [],
                        max(args.num_crops * 3, args.num_crops),
                        args.min_crop_center_distance,
                        args.min_crop_x_fraction,
                        args.max_crop_overlap,
                    )
                )

            crops = rank_visual_crops(
                candidate_crops,
                gt,
                valid,
                edge,
                pred_arrays,
                args.ours_method,
                args.num_crops,
                args.min_crop_center_distance,
                args.min_crop_x_fraction,
                args.max_crop_overlap,
            )
            if not crops:
                crops = [auto_crop(gt, valid, edge, pred_arrays, args.ours_method, crop_w, crop_h)]

        crops = crops[: max(1, args.num_crops)]
        gt_image = colorize_depth(
            gt,
            valid,
            vmin,
            vmax,
            args.cmap,
            args.invalid_color,
            args.invalid_fill,
            args.smooth_depth_sigma,
            args.display_sharpen,
            args.display_sharpen_sigma,
        )
        missing_for_sample = [method for method in methods if method not in pred_images]
        progress_stats["missing_pred"] += len(missing_for_sample)
        if args.layout == "paper":
            panel_h = args.panel_height or max(1, int(round(args.panel_width * gt.shape[0] / gt.shape[1])))
            if missing_for_sample:
                progress_write(f"[QualViz] {sample_id}: missing predictions: {', '.join(missing_for_sample)}")
            figure = make_paper_block(
                dataset_label=args.dataset_label or dataset,
                sample_id=sample_id,
                rgb=rgb,
                gt_image=gt_image,
                pred_images=pred_images,
                methods=render_methods,
                crops=crops,
                panel_w=args.panel_width,
                panel_h=panel_h,
                zoom_h=args.zoom_height,
                label_w=args.label_width,
                gap=args.column_gap,
                font=font,
                label_font=label_font,
                colors=colors,
                ours_method=args.ours_method,
                gt_position=args.gt_position,
                zoom_resample=zoom_resample,
                vertical_label=args.vertical_label,
                title_h=args.title_height,
                patch_gap=args.patch_gap,
            )
            combined_blocks.append(figure)
        else:
            crop = crops[0]
            rows = [
                make_row("RGB", rgb, crop, args.label_width, args.panel_width, args.zoom_width, args.column_gap, font),
                make_row(
                    "Ground Truth",
                    gt_image,
                    crop,
                    args.label_width,
                    args.panel_width,
                    args.zoom_width,
                    args.column_gap,
                    font,
                ),
            ]
            for method in render_methods:
                image = pred_images.get(method)
                if image is None:
                    continue
                rows.append(
                    make_row(method, image, crop, args.label_width, args.panel_width, args.zoom_width, args.column_gap, font)
                )

            fig_w = max(row.width for row in rows)
            fig_h = sum(row.height for row in rows) + args.row_gap * (len(rows) - 1)
            figure = Image.new("RGB", (fig_w, fig_h), "white")
            y = 0
            for row in rows:
                figure.paste(row, (0, y))
                y += row.height + args.row_gap

        out_path = output_dir / f"{rank:02d}_{sample_id}.png"
        figure.save(out_path)
        saved.append(out_path)
        update_progress_postfix()

    if args.layout == "paper" and combined_blocks:
        combined_w = max(block.width for block in combined_blocks)
        combined_h = sum(block.height for block in combined_blocks) + args.row_gap * (len(combined_blocks) - 1)
        combined = Image.new("RGB", (combined_w, combined_h), "white")
        y = 0
        for block in combined_blocks:
            combined.paste(block, (0, y))
            y += block.height + args.row_gap
        combined_path = output_dir / args.combined_name
        combined.save(combined_path)
        saved.insert(0, combined_path)

    print(f"Rendered {len(saved)} qualitative figures to: {output_dir}")
    for path in saved[:10]:
        print(f"  {path}")


if __name__ == "__main__":
    main()
