import os
import re
import numpy as np
import torch


DATASET_DEPTH_RANGE = {
    "matterport3d": (0.1, 10.0),
    "stanford2d3d": (0.1, 8.0),
    "structured3d": (0.1, 10.0),
    "holicity": (0.1, 40.0),
}


DATASET_VALID_DEPTH_RANGE = {
    **DATASET_DEPTH_RANGE,
    "holicity": (0.1, 80.0),
}


def dataset_depth_range(dataset, min_depth=None, max_depth=None):
    default_min, default_max = DATASET_DEPTH_RANGE.get(str(dataset).lower(), (0.1, 10.0))
    return (
        default_min if min_depth is None else float(min_depth),
        default_max if max_depth is None else float(max_depth),
    )


def dataset_valid_depth_range(dataset, min_depth=None, max_depth=None):
    default_min, default_max = DATASET_VALID_DEPTH_RANGE.get(str(dataset).lower(), (0.1, 10.0))
    return (
        default_min if min_depth is None else float(min_depth),
        default_max if max_depth is None else float(max_depth),
    )


def default_result_dir(model_name, dataset_name, start_file=None, result_root=None):
    """Return baseline/result/<model>-<dataset> regardless of launch cwd."""
    model_name = str(model_name).strip().replace(" ", "-")
    dataset_name = str(dataset_name).strip().lower()
    folder_name = f"{model_name}-{dataset_name}"
    if result_root is not None:
        out_dir = os.path.join(result_root, folder_name)
    else:
        cur = os.path.abspath(start_file or __file__)
        cur = os.path.dirname(cur) if os.path.isfile(cur) else cur
        while os.path.basename(cur) != "baseline" and os.path.dirname(cur) != cur:
            cur = os.path.dirname(cur)
        baseline_root = cur if os.path.basename(cur) == "baseline" else os.path.dirname(__file__)
        out_dir = os.path.join(baseline_root, "result", folder_name)
    os.makedirs(out_dir, exist_ok=True)
    return out_dir


def sample_id_from_path(path, fallback_index=None):
    if path is None:
        return f"{int(fallback_index):06d}" if fallback_index is not None else "sample"
    first = str(path).strip().split()[0]
    stem = os.path.splitext(first)[0].strip("/\\")
    stem = stem.replace("\\", "/").replace("/", "_")
    stem = re.sub(r"[^0-9A-Za-z._-]+", "_", stem).strip("_")
    if not stem:
        stem = f"{int(fallback_index):06d}" if fallback_index is not None else "sample"
    return stem


def sample_ids_from_pairs(pairs, start_index, count):
    ids = []
    for offset in range(count):
        idx = start_index + offset
        path = None
        if pairs is not None and idx < len(pairs):
            item = pairs[idx]
            path = item[0] if isinstance(item, (list, tuple)) else str(item).split()[0]
        ids.append(sample_id_from_path(path, idx))
    return ids


def save_prediction_batch(pred_depth, pred_dir, sample_ids=None, start_index=0):
    os.makedirs(pred_dir, exist_ok=True)
    if isinstance(pred_depth, torch.Tensor):
        pred = pred_depth.detach().cpu().float().numpy()
    else:
        pred = np.asarray(pred_depth, dtype=np.float32)
    if pred.ndim == 2:
        pred = pred[None]
    elif pred.ndim == 3:
        pass
    elif pred.ndim == 4:
        pred = pred[:, 0] if pred.shape[1] == 1 else np.squeeze(pred, axis=1)
    else:
        raise ValueError(f"Unsupported prediction shape for saving: {pred.shape}")

    if sample_ids is None:
        sample_ids = [f"{start_index + i:06d}" for i in range(pred.shape[0])]
    saved = []
    for i in range(pred.shape[0]):
        sample_id = sample_ids[i] if i < len(sample_ids) else f"{start_index + i:06d}"
        path = os.path.join(pred_dir, f"{sample_id}.npy")
        np.save(path, pred[i].astype(np.float32, copy=False))
        saved.append(path)
    return saved


def default_align_config(dataset, mode=None, enabled=True):
    if not enabled:
        return False, "none", None, None
    if mode is not None and str(mode).lower() in {"none", "off", "false"}:
        return False, "none", None, None
    return True, "median_scale", None, None


def _median_scale_align(pred: torch.Tensor, gt: torch.Tensor, eps: float = 1e-6):
    pred_median = torch.median(pred)
    gt_median = torch.median(gt)
    if pred_median <= eps:
        scale = pred.new_tensor(1.0)
    else:
        scale = gt_median / pred_median
    return scale * pred, scale, pred.new_tensor(0.0)


def align_prediction(
    pred,
    gt,
    align_mode="median_scale",
    min_depth=0.1,
    max_depth=None,
    fit_min_depth=None,
    fit_max_depth=None,
    eps=1e-6,
):
    align_mode = str(align_mode or "none").lower()
    if align_mode in {"none", "off", "false"}:
        return pred
    if align_mode in {"median_scale", "median"}:
        pred, _, _ = _median_scale_align(pred, gt, eps)
        return pred
    raise ValueError(f"Unsupported align_mode={align_mode!r}")


def compute_depth_metrics(
    gt,
    pred,
    mask=None,
    median_align=False,
    align_mode="median_scale",
    min_depth=0.1,
    max_depth=10.0,
    align_fit_min_depth=None,
    align_fit_max_depth=None,
):
    if mask is None:
        mask = gt > 0
    else:
        mask = mask > 0

    valid = (
        mask
        & torch.isfinite(gt)
        & torch.isfinite(pred)
        & (gt >= min_depth)
        & (gt <= max_depth)
    )
    gt = gt[valid]
    pred = pred[valid]
    if pred.numel() == 0:
        nan = torch.tensor(float("nan"), device=pred.device)
        return nan, nan, nan, nan, nan, nan, nan, nan, nan

    gt = gt.clamp(min_depth, max_depth)
    pred = pred.clamp(min_depth, max_depth)

    if median_align:
        pred = align_prediction(
            pred,
            gt,
            align_mode=align_mode,
            min_depth=min_depth,
            max_depth=max_depth,
            fit_min_depth=align_fit_min_depth,
            fit_max_depth=align_fit_max_depth,
        )

    pred = pred.clamp(min_depth, max_depth)
    gt = gt.clamp(min_depth, max_depth)

    thresh = torch.max((gt / pred), (pred / gt))
    a1 = (thresh < 1.25).float().mean()
    a2 = (thresh < 1.25 ** 2).float().mean()
    a3 = (thresh < 1.25 ** 3).float().mean()

    rmse = torch.sqrt(((gt - pred) ** 2).mean())
    rmse_log = torch.sqrt(((torch.log10(gt) - torch.log10(pred)) ** 2).mean())
    abs_ = torch.mean(torch.abs(gt - pred))
    abs_rel = torch.mean(torch.abs(gt - pred) / gt)
    sq_rel = torch.mean((gt - pred) ** 2 / gt)
    log10 = torch.mean(torch.abs(torch.log10(pred / gt)))

    return abs_, abs_rel, sq_rel, rmse, rmse_log, log10, a1, a2, a3


class AverageMeter(object):
    def __init__(self):
        self.vals = []
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.vals.append(val)
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


class Evaluator(object):
    def __init__(
        self,
        median_align=True,
        align_mode="median_scale",
        min_depth=0.1,
        max_depth=10.0,
        align_fit_min_depth=None,
        align_fit_max_depth=None,
    ):
        self.median_align = median_align
        self.align_mode = align_mode
        self.min_depth = float(min_depth)
        self.max_depth = float(max_depth)
        self.align_fit_min_depth = align_fit_min_depth
        self.align_fit_max_depth = align_fit_max_depth
        self.metrics = {}
        for key in (
            "err/abs_",
            "err/abs_rel",
            "err/sq_rel",
            "err/rms",
            "err/log_rms",
            "err/log10",
            "acc/a1",
            "acc/a2",
            "acc/a3",
        ):
            self.metrics[key] = AverageMeter()

    def reset_eval_metrics(self):
        for meter in self.metrics.values():
            meter.reset()

    def compute_eval_metrics(self, gt_depth, pred_depth, mask=None):
        if gt_depth.dim() == 2:
            gt_depth = gt_depth.unsqueeze(0)
            pred_depth = pred_depth.unsqueeze(0)
            if mask is not None:
                mask = mask.unsqueeze(0)

        for i in range(gt_depth.shape[0]):
            sample_mask = mask[i] if mask is not None else None
            depth_errors = compute_depth_metrics(
                gt_depth[i],
                pred_depth[i],
                sample_mask,
                self.median_align,
                align_mode=self.align_mode,
                min_depth=self.min_depth,
                max_depth=self.max_depth,
                align_fit_min_depth=self.align_fit_min_depth,
                align_fit_max_depth=self.align_fit_max_depth,
            )
            if not all(torch.isfinite(v).all() for v in depth_errors):
                continue
            for key, value in zip(self.metrics.keys(), depth_errors):
                self.metrics[key].update(value, 1)

    def print(self, dir=None, verbose=True):
        values = [self.metrics[key].avg for key in self.metrics]
        names = ["abs_", "abs_rel", "sq_rel", "rms", "rms_log", "log10", "a1", "a2", "a3"]
        if verbose:
            print("\n  " + ("{:>9} | " * 9).format(*names))
            print(("&  {: 8.5f} " * 9).format(*values))

        if dir is not None:
            path = os.path.join(dir, "result.txt")
            with open(path, "w") as f:
                print("\n  " + ("{:>9} | " * 9).format(*names), file=f)
                print(("&  {: 8.5f} " * 9).format(*values), file=f)


def build_evaluator_from_config(config, dataset_name=None, default_median_align=True):
    eval_cfg = config.get("eval_align", {}) or {}
    if dataset_name is None:
        dataset_name = (
            config.get("test_dataset", {}).get("name")
            or config.get("val_dataset", {}).get("name")
            or config.get("train_dataset", {}).get("name")
        )

    eval_depth_cfg = config.get("eval_depth", {}) or {}
    default_min_depth, default_max_depth = dataset_depth_range(dataset_name)
    min_depth = float(eval_depth_cfg.get("min_depth", default_min_depth))
    max_depth = float(eval_depth_cfg.get("max_depth", default_max_depth))
    median_align, align_mode, fit_min, fit_max = default_align_config(
        dataset_name,
        eval_cfg.get("mode", None),
        bool(eval_cfg.get("enabled", config.get("median_align", default_median_align))),
    )
    if eval_cfg.get("fit_min_depth", None) is not None:
        fit_min = float(eval_cfg["fit_min_depth"])
    if eval_cfg.get("fit_max_depth", None) is not None:
        fit_max = float(eval_cfg["fit_max_depth"])

    return Evaluator(
        median_align=median_align,
        align_mode=align_mode,
        min_depth=min_depth,
        max_depth=max_depth,
        align_fit_min_depth=fit_min,
        align_fit_max_depth=fit_max,
    )
