from __future__ import annotations

import argparse
import csv
import math
import os
import re
from pathlib import Path

import numpy as np


DATASET_ROOTS = {
    "matterport3d": "/workspace/datasets/Matterport3D_panorama",
    "stanford2d3d": "/workspace/datasets/stanford2d3d/compat",
    "holicity": "/workspace/datasets/holicity",
}

DATASET_LISTS = {
    "matterport3d": "datasets/matterport3d_val.txt",
    "stanford2d3d": "datasets/stanford2d3d_test.txt",
    "holicity": "datasets/holicity_val.txt",
}

DATASET_DEPTH_RANGES = {
    "matterport3d": (0.1, 10.0),
    "stanford2d3d": (0.1, 8.0),
    "holicity": (0.1, 40.0),
}

DISPLAY_NAMES = {
    "fixed_panocrf": "Ours",
    "searched_panocrf": "Ours",
    "hybrid_panocrf": "Ours",
    "crf360d": "CRF360D",
    "panoformer": "PanoFormer",
    "bifuse": "BiFuse",
    "newcrfs": "NeWCRFs",
    "omnifusion": "OmniFusion",
    "distortion-aware": "Distortion-Aware",
    "distortion_aware": "Distortion-Aware",
    "distortionaware": "Distortion-Aware",
}


def sample_id_from_path(path: str, fallback_index: int | None = None) -> str:
    first = str(path).strip().split()[0]
    stem = os.path.splitext(first)[0].strip("/\\")
    stem = stem.replace("\\", "/").replace("/", "_")
    stem = re.sub(r"[^0-9A-Za-z._-]+", "_", stem).strip("_")
    if not stem:
        stem = f"{fallback_index:06d}" if fallback_index is not None else "sample"
    return stem


def read_pairs(list_path: Path) -> list[tuple[str, str]]:
    pairs = []
    with open(list_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 2:
                pairs.append((parts[0], parts[1]))
    return pairs


def load_holicity_depth(path: Path) -> np.ndarray:
    with np.load(path) as raw:
        preferred = ("depth", "dpth", "arr_0", "data")
        key = next((k for k in preferred if k in raw.files), raw.files[0])
        depth = np.asarray(raw[key], dtype=np.float32)
    if depth.ndim == 3:
        if depth.shape[-1] == 1:
            depth = depth[..., 0]
        elif depth.shape[0] == 1:
            depth = depth[0]
        else:
            depth = depth[..., 0]
    return np.nan_to_num(depth.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)


def load_png_depth(path: Path, dataset: str) -> np.ndarray:
    try:
        import cv2

        depth = cv2.imread(str(path), cv2.IMREAD_ANYDEPTH)
        if depth is None:
            raise FileNotFoundError(path)
        depth = depth.astype(np.float32)
    except ImportError:
        from PIL import Image

        depth = np.asarray(Image.open(path), dtype=np.float32)

    if dataset == "matterport3d":
        depth = depth / 4000.0
    elif dataset == "stanford2d3d":
        depth = np.where(depth == 65535, 0.0, depth / 512.0)
    return depth.astype(np.float32, copy=False)


def load_depth(path: Path, dataset: str) -> np.ndarray:
    if dataset == "holicity":
        return load_holicity_depth(path)
    return load_png_depth(path, dataset)


def resize_depth(depth: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    target_h, target_w = shape
    if depth.shape[-2:] == (target_h, target_w):
        return depth.astype(np.float32, copy=False)
    try:
        import cv2

        return cv2.resize(depth.astype(np.float32), (target_w, target_h), interpolation=cv2.INTER_LINEAR)
    except ImportError:
        from PIL import Image

        img = Image.fromarray(depth.astype(np.float32))
        return np.asarray(img.resize((target_w, target_h), Image.BILINEAR), dtype=np.float32)


def load_prediction(pred_dir: Path, sample_id: str, shape: tuple[int, int]) -> np.ndarray | None:
    path = pred_dir / f"{sample_id}.npy"
    if not path.is_file():
        return None
    pred = np.asarray(np.load(path), dtype=np.float32)
    pred = np.squeeze(pred)
    if pred.ndim != 2:
        raise ValueError(f"Unsupported prediction shape {pred.shape}: {path}")
    return resize_depth(pred, shape)


def median_scale_align(pred: np.ndarray, gt: np.ndarray, mask: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    valid_pred = pred[mask]
    valid_gt = gt[mask]
    if valid_pred.size == 0 or valid_gt.size == 0:
        return pred
    pred_med = np.median(valid_pred)
    gt_med = np.median(valid_gt)
    if not np.isfinite(pred_med) or pred_med <= eps:
        return pred
    return pred * (gt_med / pred_med)


def align_prediction(pred: np.ndarray, gt: np.ndarray, mask: np.ndarray, mode: str) -> np.ndarray:
    mode = str(mode).lower()
    if mode in {"none", "off", "false"}:
        return pred
    if mode in {"median", "median_scale"}:
        return median_scale_align(pred, gt, mask)
    raise ValueError(f"Unsupported align mode: {mode}")


def make_edge_mask(gt: np.ndarray, valid: np.ndarray, percentile: float) -> np.ndarray:
    if not valid.any():
        return valid
    fill_value = float(np.median(gt[valid]))
    safe_gt = np.where(valid, gt, fill_value)
    gy, gx = np.gradient(safe_gt.astype(np.float32))
    grad = np.sqrt(gx * gx + gy * gy)
    valid_grad = grad[valid]
    if valid_grad.size == 0:
        return valid
    threshold = np.percentile(valid_grad, percentile)
    edge = valid & (grad >= threshold)
    return edge if edge.any() else valid


def box_sum(arr: np.ndarray, box_h: int, box_w: int) -> np.ndarray:
    padded = np.pad(arr, ((1, 0), (1, 0)), mode="constant")
    integral = padded.cumsum(axis=0).cumsum(axis=1)
    return (
        integral[box_h:, box_w:]
        - integral[:-box_h, box_w:]
        - integral[box_h:, :-box_w]
        + integral[:-box_h, :-box_w]
    )


def make_structure_map(gt: np.ndarray, valid: np.ndarray) -> np.ndarray:
    if not valid.any():
        return np.zeros_like(gt, dtype=np.float32)
    fill_value = float(np.median(gt[valid]))
    safe_gt = np.where(valid, gt, fill_value)
    gy, gx = np.gradient(safe_gt.astype(np.float32))
    grad = np.sqrt(gx * gx + gy * gy)
    grad = np.where(valid, grad, 0.0)
    valid_grad = grad[valid]
    if valid_grad.size == 0:
        return grad.astype(np.float32, copy=False)
    scale = np.percentile(valid_grad, 95.0)
    if not np.isfinite(scale) or scale <= 1e-6:
        return grad.astype(np.float32, copy=False)
    return np.clip(grad / scale, 0.0, 1.0).astype(np.float32, copy=False)


def boxes_overlap(box_a: tuple[int, int, int, int], box_b: tuple[int, int, int, int], threshold: float) -> bool:
    ax, ay, aw, ah = box_a
    bx, by, bw, bh = box_b
    ix0 = max(ax, bx)
    iy0 = max(ay, by)
    ix1 = min(ax + aw, bx + bw)
    iy1 = min(ay + ah, by + bh)
    inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
    if inter <= 0:
        return False
    area_a = max(1, aw * ah)
    area_b = max(1, bw * bh)
    return inter / float(min(area_a, area_b)) >= threshold


def select_local_patches(
    gt: np.ndarray,
    valid: np.ndarray,
    edge: np.ndarray,
    preds: dict[str, np.ndarray],
    ours_method: str,
    patch_w: int,
    patch_h: int,
    num_patches: int,
    stride: int,
    structure_weight: float,
    edge_weight: float,
    min_valid_ratio: float,
    overlap_threshold: float,
) -> tuple[list[tuple[int, int, int, int, float]], float]:
    h, w = gt.shape
    patch_w = max(8, min(int(patch_w), w))
    patch_h = max(8, min(int(patch_h), h))
    stride = max(1, int(stride))
    num_patches = max(1, int(num_patches))

    ours = preds.get(ours_method)
    baselines = [pred for method, pred in preds.items() if method != ours_method]
    if ours is None or not baselines:
        return [], float("nan")

    gt_safe = gt.astype(np.float32)
    ours_err = np.abs(ours - gt_safe)
    baseline_errs = np.stack([np.abs(pred - gt_safe) for pred in baselines], axis=0)
    mean_improve = baseline_errs.mean(axis=0) - ours_err
    min_improve = baseline_errs.min(axis=0) - ours_err

    structure = make_structure_map(gt_safe, valid)
    positive_mean = np.maximum(mean_improve, 0.0)
    positive_min = np.maximum(min_improve, 0.0)
    score_map = positive_mean + 0.35 * positive_min
    score_map *= 1.0 + float(structure_weight) * structure + float(edge_weight) * edge.astype(np.float32)
    score_map = np.where(valid, score_map, 0.0).astype(np.float32, copy=False)

    score_sum = box_sum(score_map, patch_h, patch_w)
    valid_sum = box_sum(valid.astype(np.float32), patch_h, patch_w)
    denom = np.maximum(valid_sum, 1.0)
    patch_score = score_sum / denom
    patch_score[valid_sum < (patch_h * patch_w * float(min_valid_ratio))] = -np.inf

    selected: list[tuple[int, int, int, int, float]] = []
    flat_order = np.argsort(patch_score.ravel())[::-1]
    for flat_idx in flat_order:
        raw_score = float(patch_score.ravel()[flat_idx])
        if not np.isfinite(raw_score) or raw_score <= 0:
            break
        y, x = np.unravel_index(int(flat_idx), patch_score.shape)
        if y % stride != 0 or x % stride != 0:
            continue
        box = (int(x), int(y), patch_w, patch_h)
        if any(boxes_overlap(box, prev[:4], overlap_threshold) for prev in selected):
            continue
        selected.append((box[0], box[1], box[2], box[3], raw_score))
        if len(selected) >= num_patches:
            break

    best_score = selected[0][4] if selected else float("nan")
    return selected, best_score


def format_patches(patches: list[tuple[int, int, int, int, float]]) -> str:
    return ";".join(f"{x},{y},{w},{h},{score:.8f}" for x, y, w, h, score in patches)


def compute_metrics(pred: np.ndarray, gt: np.ndarray, valid: np.ndarray, edge: np.ndarray) -> dict[str, float]:
    eps = 1e-6
    pred = np.clip(pred.astype(np.float32), eps, None)
    gt = gt.astype(np.float32)
    diff = pred - gt
    abs_diff = np.abs(diff)
    valid_count = int(valid.sum())
    if valid_count == 0:
        return {key: float("nan") for key in ("abs_rel", "rmse", "sq_rel", "mae", "edge_mae")}
    return {
        "abs_rel": float(np.mean(abs_diff[valid] / np.maximum(gt[valid], eps))),
        "rmse": float(np.sqrt(np.mean((diff[valid]) ** 2))),
        "sq_rel": float(np.mean((diff[valid] ** 2) / np.maximum(gt[valid], eps))),
        "mae": float(np.mean(abs_diff[valid])),
        "edge_mae": float(np.mean(abs_diff[edge])) if edge.any() else float(np.mean(abs_diff[valid])),
    }


def parse_method_dir(item: str) -> tuple[str, Path]:
    if "=" not in item:
        raise argparse.ArgumentTypeError("Prediction dirs must be METHOD=PATH")
    method, path = item.split("=", 1)
    method = method.strip()
    if not method:
        raise argparse.ArgumentTypeError("Prediction dir METHOD cannot be empty")
    return method, Path(path).expanduser()


def infer_method_from_dir(pred_dir: Path, dataset: str) -> str:
    folder = pred_dir.parent.name
    suffix = f"-{dataset}"
    if folder.lower().endswith(suffix):
        name = folder[: -len(suffix)]
    elif folder.lower() == f"eval_{dataset}":
        name = "fixed_panocrf"
    else:
        name = folder
    return DISPLAY_NAMES.get(name.lower(), name)


def discover_pred_dirs(root: Path, dataset: str) -> dict[str, Path]:
    pred_dirs: dict[str, Path] = {}
    candidates = []
    candidates.extend((root / "baseline" / "result").glob(f"*-{dataset}/preds"))
    candidates.append(root / "tmp" / f"eval_{dataset}" / "preds")
    for pred_dir in candidates:
        if pred_dir.is_dir():
            method = infer_method_from_dir(pred_dir, dataset)
            pred_dirs[method] = pred_dir
    return pred_dirs


def resolve_pred_dirs(args, root: Path, dataset: str) -> dict[str, Path]:
    pred_dirs = discover_pred_dirs(root, dataset) if args.auto_discover else {}
    for item in args.pred_dirs:
        method, path = parse_method_dir(item)
        pred_dirs[method] = path if path.is_absolute() else root / path
    if args.ours_dir:
        path = Path(args.ours_dir).expanduser()
        pred_dirs[args.ours_method] = path if path.is_absolute() else root / path
    return pred_dirs


def finite_mean(values: list[float]) -> float:
    values = [v for v in values if math.isfinite(v)]
    return float(np.mean(values)) if values else float("nan")


def safe_delta(base: float, ours: float) -> float:
    if not math.isfinite(base) or not math.isfinite(ours):
        return float("nan")
    return base - ours


def build_score(ours: dict[str, float], baselines: list[dict[str, float]], edge_weight: float) -> dict[str, float]:
    base_abs = finite_mean([m["abs_rel"] for m in baselines])
    base_rmse = finite_mean([m["rmse"] for m in baselines])
    base_sq = finite_mean([m["sq_rel"] for m in baselines])
    base_edge = finite_mean([m["edge_mae"] for m in baselines])

    d_abs = safe_delta(base_abs, ours["abs_rel"])
    d_rmse = safe_delta(base_rmse, ours["rmse"])
    d_sq = safe_delta(base_sq, ours["sq_rel"])
    d_edge = safe_delta(base_edge, ours["edge_mae"])

    eps = 1e-6
    composite = 0.0
    count = 0
    for delta, base, weight in (
        (d_abs, base_abs, 1.0),
        (d_rmse, base_rmse, 0.5),
        (d_sq, base_sq, 0.5),
        (d_edge, base_edge, edge_weight),
    ):
        if math.isfinite(delta) and math.isfinite(base):
            composite += weight * delta / max(abs(base), eps)
            count += 1
    composite = composite / max(count, 1)
    return {
        "score": composite,
        "delta_abs_rel": d_abs,
        "delta_rmse": d_rmse,
        "delta_sq_rel": d_sq,
        "delta_edge_mae": d_edge,
        "baseline_mean_abs_rel": base_abs,
        "baseline_mean_rmse": base_rmse,
        "baseline_mean_sq_rel": base_sq,
        "baseline_mean_edge_mae": base_edge,
    }


def fmt(value: float) -> str:
    return f"{value:.8f}" if math.isfinite(value) else "nan"


def main():
    parser = argparse.ArgumentParser(
        description="Rank qualitative samples by how much Ours improves over saved baseline predictions."
    )
    parser.add_argument("--dataset", required=True, choices=["matterport3d", "stanford2d3d", "holicity"])
    parser.add_argument("--data-root", default=None, help="Dataset root. Defaults to the known server path.")
    parser.add_argument("--list", default=None, help="Split txt file. Defaults to the evaluation split for the dataset.")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--min-depth", type=float, default=None)
    parser.add_argument("--max-depth", type=float, default=None)
    parser.add_argument("--align-mode", default="median_scale", choices=["none", "median", "median_scale"])
    parser.add_argument("--edge-percentile", type=float, default=85.0)
    parser.add_argument("--edge-weight", type=float, default=1.0)
    parser.add_argument("--patch-width", type=int, default=0, help="Local patch width for visual discriminativeness ranking.")
    parser.add_argument("--patch-height", type=int, default=0, help="Local patch height for visual discriminativeness ranking.")
    parser.add_argument("--num-patches", type=int, default=2, help="Number of non-overlapping local patches to save per sample.")
    parser.add_argument("--patch-stride", type=int, default=8, help="Stride used when selecting local patches.")
    parser.add_argument("--patch-structure-weight", type=float, default=0.8)
    parser.add_argument("--patch-edge-weight", type=float, default=0.6)
    parser.add_argument("--patch-min-valid-ratio", type=float, default=0.75)
    parser.add_argument("--patch-overlap-threshold", type=float, default=0.35)
    parser.add_argument(
        "--rank-by",
        default="patch",
        choices=["patch", "global", "combined"],
        help="Use local patch advantage, global metrics, or both for sorting.",
    )
    parser.add_argument("--ours-method", default="Ours")
    parser.add_argument("--ours-dir", default=None)
    parser.add_argument("--pred-dirs", nargs="*", default=[], help="Extra/override prediction dirs: METHOD=PATH")
    parser.add_argument("--no-auto-discover", dest="auto_discover", action="store_false")
    parser.add_argument("--min-baselines", type=int, default=1)
    parser.add_argument("--require-ours-better", action="store_true")
    parser.set_defaults(auto_discover=True)
    args = parser.parse_args()

    root = Path.cwd()
    dataset = args.dataset.lower()
    data_root = Path(args.data_root or DATASET_ROOTS[dataset]).expanduser()
    list_path = Path(args.list or DATASET_LISTS[dataset]).expanduser()
    if not list_path.is_absolute():
        list_path = root / list_path
    output_dir = Path(args.output_dir or root / "tmp" / "qualitative" / dataset)
    output_dir.mkdir(parents=True, exist_ok=True)

    min_depth, max_depth = DATASET_DEPTH_RANGES[dataset]
    if args.min_depth is not None:
        min_depth = float(args.min_depth)
    if args.max_depth is not None:
        max_depth = float(args.max_depth)

    pred_dirs = resolve_pred_dirs(args, root, dataset)
    if args.ours_method not in pred_dirs:
        raise RuntimeError(
            f"Could not find ours prediction dir. Pass --ours-dir PATH or METHOD=PATH in --pred-dirs. "
            f"Discovered: {pred_dirs}"
        )
    baseline_methods = [m for m in pred_dirs if m != args.ours_method]
    if not baseline_methods:
        raise RuntimeError("No baseline prediction dirs found. Pass --pred-dirs Baseline=PATH ...")

    pairs = read_pairs(list_path)
    rows = []
    missing_counts = {method: 0 for method in pred_dirs}

    for idx, (rgb_rel, depth_rel) in enumerate(pairs):
        sample_id = sample_id_from_path(rgb_rel, idx)
        gt_path = data_root / depth_rel
        if not gt_path.is_file():
            continue
        gt = load_depth(gt_path, dataset)
        valid = np.isfinite(gt) & (gt >= min_depth) & (gt <= max_depth)
        if not valid.any():
            continue
        edge = make_edge_mask(gt, valid, args.edge_percentile)

        metrics_by_method = {}
        pred_by_method = {}
        for method, pred_dir in pred_dirs.items():
            pred = load_prediction(pred_dir, sample_id, gt.shape)
            if pred is None:
                missing_counts[method] += 1
                continue
            pred = align_prediction(pred, gt, valid, args.align_mode)
            pred = np.clip(pred, min_depth, max_depth)
            pred_by_method[method] = pred
            metrics_by_method[method] = compute_metrics(pred, gt, valid, edge)

        if args.ours_method not in metrics_by_method:
            continue
        available_baselines = [metrics_by_method[m] for m in baseline_methods if m in metrics_by_method]
        if len(available_baselines) < args.min_baselines:
            continue

        ours_metrics = metrics_by_method[args.ours_method]
        score_info = build_score(ours_metrics, available_baselines, args.edge_weight)
        if args.require_ours_better and score_info["delta_abs_rel"] <= 0:
            continue

        patch_w = args.patch_width or max(96, int(gt.shape[1] * 0.16))
        patch_h = args.patch_height or max(64, int(gt.shape[0] * 0.24))
        patches, best_patch_score = select_local_patches(
            gt=gt,
            valid=valid,
            edge=edge,
            preds=pred_by_method,
            ours_method=args.ours_method,
            patch_w=patch_w,
            patch_h=patch_h,
            num_patches=args.num_patches,
            stride=args.patch_stride,
            structure_weight=args.patch_structure_weight,
            edge_weight=args.patch_edge_weight,
            min_valid_ratio=args.patch_min_valid_ratio,
            overlap_threshold=args.patch_overlap_threshold,
        )
        global_score = score_info["score"]
        if args.rank_by == "patch":
            final_score = best_patch_score
        elif args.rank_by == "global":
            final_score = global_score
        else:
            final_score = 0.65 * best_patch_score + 0.35 * global_score if math.isfinite(best_patch_score) else global_score

        row = {
            "rank": "",
            "sample_id": sample_id,
            "rgb_rel": rgb_rel,
            "depth_rel": depth_rel,
            "score": fmt(final_score),
            "global_score": fmt(global_score),
            "best_patch_score": fmt(best_patch_score),
            "patch_boxes": format_patches(patches),
            "delta_abs_rel": fmt(score_info["delta_abs_rel"]),
            "delta_rmse": fmt(score_info["delta_rmse"]),
            "delta_sq_rel": fmt(score_info["delta_sq_rel"]),
            "delta_edge_mae": fmt(score_info["delta_edge_mae"]),
            "ours_abs_rel": fmt(ours_metrics["abs_rel"]),
            "ours_rmse": fmt(ours_metrics["rmse"]),
            "ours_sq_rel": fmt(ours_metrics["sq_rel"]),
            "ours_edge_mae": fmt(ours_metrics["edge_mae"]),
            "baseline_mean_abs_rel": fmt(score_info["baseline_mean_abs_rel"]),
            "baseline_mean_rmse": fmt(score_info["baseline_mean_rmse"]),
            "baseline_mean_sq_rel": fmt(score_info["baseline_mean_sq_rel"]),
            "baseline_mean_edge_mae": fmt(score_info["baseline_mean_edge_mae"]),
            "num_baselines": str(len(available_baselines)),
        }
        for method, metrics in metrics_by_method.items():
            prefix = re.sub(r"[^0-9A-Za-z]+", "_", method).strip("_").lower()
            row[f"{prefix}_abs_rel"] = fmt(metrics["abs_rel"])
            row[f"{prefix}_rmse"] = fmt(metrics["rmse"])
            row[f"{prefix}_sq_rel"] = fmt(metrics["sq_rel"])
            row[f"{prefix}_edge_mae"] = fmt(metrics["edge_mae"])
        rows.append(row)

    rows.sort(key=lambda r: float(r["score"]) if r["score"] != "nan" else -float("inf"), reverse=True)
    for rank, row in enumerate(rows, 1):
        row["rank"] = str(rank)

    csv_path = output_dir / f"{dataset}_candidates.csv"
    top_txt_path = output_dir / f"{dataset}_top{args.top_k}.txt"
    summary_path = output_dir / f"{dataset}_prediction_dirs.txt"

    fieldnames = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    with open(top_txt_path, "w", encoding="utf-8") as f:
        for row in rows[: args.top_k]:
            f.write(f"{row['sample_id']}\t{row['rgb_rel']}\t{row['depth_rel']}\n")

    with open(summary_path, "w", encoding="utf-8") as f:
        print(f"dataset={dataset}", file=f)
        print(f"list={list_path}", file=f)
        print(f"data_root={data_root}", file=f)
        print(f"align_mode={args.align_mode}", file=f)
        print(f"valid_depth=[{min_depth}, {max_depth}]", file=f)
        for method, pred_dir in pred_dirs.items():
            print(f"{method}={pred_dir} missing={missing_counts.get(method, 0)}", file=f)

    print(f"Discovered prediction dirs: {len(pred_dirs)}")
    for method, pred_dir in pred_dirs.items():
        print(f"  {method}: {pred_dir}")
    print(f"Ranked samples: {len(rows)}")
    print(f"Saved candidates CSV to: {csv_path}")
    print(f"Saved top-{args.top_k} sample list to: {top_txt_path}")
    if rows:
        print("Top 5:")
        for row in rows[:5]:
            print(
                f"  #{row['rank']} score={row['score']} "
                f"delta_abs_rel={row['delta_abs_rel']} sample={row['sample_id']}"
            )


if __name__ == "__main__":
    main()
