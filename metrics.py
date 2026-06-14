import os
import torch


# ==========================
# Depth Prediction Metrics
# ==========================
def _median_scale_align(pred: torch.Tensor, gt: torch.Tensor, eps: float = 1e-6):
    pred_median = torch.median(pred)
    gt_median = torch.median(gt)
    if pred_median <= eps:
        scale = pred.new_tensor(1.0)
    else:
        scale = gt_median / pred_median
    return scale * pred, scale, pred.new_tensor(0.0)


def scale_only_align(pred: torch.Tensor, gt: torch.Tensor, eps: float = 1e-6):
    denom = torch.sum(pred * pred)
    if torch.abs(denom) < eps:
        return _median_scale_align(pred, gt, eps)
    scale = torch.sum(pred * gt) / denom
    if scale <= 0:
        return _median_scale_align(pred, gt, eps)
    return scale * pred, scale, pred.new_tensor(0.0)


def scale_and_shift_align(pred: torch.Tensor, gt: torch.Tensor, weight: torch.Tensor = None, eps: float = 1e-6):
    """
    Solve:
        min_{s,t} || s * pred + t - gt ||^2

    pred, gt: 1D valid tensors after masking
    returns:
        pred_aligned, scale, shift
    """
    pred = pred.reshape(-1).float()
    gt = gt.reshape(-1).float()

    valid = torch.isfinite(pred) & torch.isfinite(gt)
    if weight is not None:
        weight = weight.reshape(-1).float()
        valid = valid & torch.isfinite(weight) & (weight > 0)
    pred = pred[valid]
    gt = gt[valid]
    if weight is not None:
        weight = weight[valid]

    if pred.numel() < 2:
        return pred, pred.new_tensor(1.0), pred.new_tensor(0.0)

    if weight is None:
        weight = torch.ones_like(pred)

    a00 = torch.sum(weight * pred * pred)
    a01 = torch.sum(weight * pred)
    a11 = torch.sum(weight)

    b0 = torch.sum(weight * pred * gt)
    b1 = torch.sum(weight * gt)

    det = a00 * a11 - a01 * a01

    if torch.abs(det) < eps:
        return _median_scale_align(pred, gt, eps)
    else:
        scale = (a11 * b0 - a01 * b1) / det
        shift = (-a01 * b0 + a00 * b1) / det

        if scale <= 0:
            return _median_scale_align(pred, gt, eps)

    pred_aligned = scale * pred + shift
    return pred_aligned, scale, shift


def mae_scale_and_shift_align(
    pred: torch.Tensor,
    gt: torch.Tensor,
    eps: float = 1e-6,
    iters: int = 8,
):
    """
    Approximately solve:
        min_{s,t} |s * pred + t - gt|

    This uses IRLS, so it keeps the same affine alignment form as scale_shift
    while making the fitted scale/shift more directly favor abs_ / MAE.
    """
    pred = pred.reshape(-1).float()
    gt = gt.reshape(-1).float()

    valid = torch.isfinite(pred) & torch.isfinite(gt)
    pred = pred[valid]
    gt = gt[valid]

    if pred.numel() < 2:
        return pred, pred.new_tensor(1.0), pred.new_tensor(0.0)

    _, scale, shift = scale_and_shift_align(pred, gt, eps=eps)
    if scale <= 0:
        return _median_scale_align(pred, gt, eps)

    for _ in range(int(iters)):
        residual = scale * pred + shift - gt
        weight = 1.0 / residual.abs().clamp_min(eps)
        _, new_scale, new_shift = scale_and_shift_align(pred, gt, weight=weight, eps=eps)
        if new_scale <= 0:
            break
        if torch.abs(new_scale - scale) < eps and torch.abs(new_shift - shift) < eps:
            scale, shift = new_scale, new_shift
            break
        scale, shift = new_scale, new_shift

    pred_aligned = scale * pred + shift
    return pred_aligned, scale, shift


def align_prediction(
    pred,
    gt,
    align_mode="scale_shift",
    min_depth=0.1,
    max_depth=None,
    fit_min_depth=None,
    fit_max_depth=None,
    eps=1e-6,
):
    align_mode = str(align_mode or "none").lower()
    if align_mode in {"none", "off", "false"}:
        return pred
    if align_mode in {"scale_shift", "least_squares", "ls"}:
        pred, _, _ = scale_and_shift_align(pred, gt, eps=eps)
        return pred
    if align_mode in {"robust_scale_shift", "range_scale_shift", "holicity_scale_shift"}:
        fit_min = min_depth if fit_min_depth is None else float(fit_min_depth)
        fit_max = max_depth if fit_max_depth is None else float(fit_max_depth)
        fit_mask = torch.isfinite(pred) & torch.isfinite(gt) & (gt >= fit_min)
        if fit_max is not None:
            fit_mask = fit_mask & (gt <= fit_max)
        if fit_mask.sum() < 2:
            pred, _, _ = scale_and_shift_align(pred, gt, eps=eps)
            return pred
        _, scale, shift = scale_and_shift_align(pred[fit_mask], gt[fit_mask], eps=eps)
        return scale * pred + shift
    if align_mode in {"mae_scale_shift", "l1_scale_shift", "abs_scale_shift"}:
        fit_min = min_depth if fit_min_depth is None else float(fit_min_depth)
        fit_max = max_depth if fit_max_depth is None else float(fit_max_depth)
        fit_mask = torch.isfinite(pred) & torch.isfinite(gt) & (gt >= fit_min)
        if fit_max is not None:
            fit_mask = fit_mask & (gt <= fit_max)
        if fit_mask.sum() < 2:
            pred, _, _ = mae_scale_and_shift_align(pred, gt, eps=eps)
            return pred
        _, scale, shift = mae_scale_and_shift_align(pred[fit_mask], gt[fit_mask], eps=eps)
        return scale * pred + shift
    if align_mode in {"weighted_scale_shift", "weighted_ls", "sq_rel"}:
        weight = 1.0 / gt.clamp_min(min_depth)
        pred, _, _ = scale_and_shift_align(pred, gt, weight=weight, eps=eps)
        return pred
    if align_mode in {"scale_only", "scale"}:
        pred, _, _ = scale_only_align(pred, gt, eps=eps)
        return pred
    if align_mode in {"median_scale", "median"}:
        pred, _, _ = _median_scale_align(pred, gt, eps=eps)
        return pred
    raise ValueError(f"Unsupported align_mode={align_mode!r}")


def compute_depth_metrics(
    gt,
    pred,
    mask=None,
    median_align=False,
    align_mode="scale_shift",
    min_depth=0.1,
    max_depth=10.0,
    align_fit_min_depth=None,
    align_fit_max_depth=None,
):
    """Computation of metrics between predicted and ground truth depths
    """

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

    # gt[gt>8] = 8
    # gt[pred>8] = 8

    if pred.numel() == 0:
        nan = torch.tensor(float("nan"), device=gt.device if torch.is_tensor(gt) else pred.device)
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

    rmse = (gt - pred) ** 2
    rmse = torch.sqrt(rmse.mean())

    rmse_log = (torch.log10(gt) - torch.log10(pred)) ** 2
    rmse_log = torch.sqrt(rmse_log.mean())

    abs_ = torch.mean(torch.abs(gt - pred))

    abs_rel = torch.mean(torch.abs(gt - pred) / gt)

    sq_rel = torch.mean((gt - pred) ** 2 / gt)

    log10 = torch.mean(torch.abs(torch.log10(pred / gt)))

    return abs_, abs_rel, sq_rel, rmse, rmse_log, log10, a1, a2, a3


# From https://github.com/fyu/drn
class AverageMeter(object):
    """Computes and stores the average and current value"""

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

    def to_dict(self):
        return {
            'val': self.val,
            'sum': self.sum,
            'count': self.count,
            'avg': self.avg
        }

    def from_dict(self, meter_dict):
        self.val = meter_dict['val']
        self.sum = meter_dict['sum']
        self.count = meter_dict['count']
        self.avg = meter_dict['avg']


class Evaluator(object):

    def __init__(
        self,
        median_align=True,
        align_mode="scale_shift",
        min_depth=0.1,
        max_depth=10.0,
        align_fit_min_depth=None,
        align_fit_max_depth=None,
    ):
        self.median_align = median_align
        self.align_mode = align_mode
        self.min_depth = min_depth
        self.max_depth = max_depth
        self.align_fit_min_depth = align_fit_min_depth
        self.align_fit_max_depth = align_fit_max_depth
        # Error and Accuracy metric trackers
        self.metrics = {}
        self.metrics["err/abs_"] = AverageMeter()
        self.metrics["err/abs_rel"] = AverageMeter()
        self.metrics["err/sq_rel"] = AverageMeter()
        self.metrics["err/rms"] = AverageMeter()
        self.metrics["err/log_rms"] = AverageMeter()
        self.metrics["err/log10"] = AverageMeter()
        self.metrics["acc/a1"] = AverageMeter()
        self.metrics["acc/a2"] = AverageMeter()
        self.metrics["acc/a3"] = AverageMeter()

    def reset_eval_metrics(self):
        """
        Resets metrics used to evaluate the model
        """
        self.metrics["err/abs_"].reset()
        self.metrics["err/abs_rel"].reset()
        self.metrics["err/sq_rel"].reset()
        self.metrics["err/rms"].reset()
        self.metrics["err/log_rms"].reset()
        self.metrics["err/log10"].reset()
        self.metrics["acc/a1"].reset()
        self.metrics["acc/a2"].reset()
        self.metrics["acc/a3"].reset()

    def compute_eval_metrics(self, gt_depth, pred_depth, mask):
        """
        Computes metrics used to evaluate the model
        """
        if gt_depth.dim() == 2:
            gt_depth = gt_depth.unsqueeze(0)
            pred_depth = pred_depth.unsqueeze(0)
            if mask is not None:
                mask = mask.unsqueeze(0)

        n = gt_depth.shape[0]
        for i in range(n):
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

            abs_, abs_rel, sq_rel, rms, rms_log, log10, a1, a2, a3 = depth_errors
            self.metrics["err/abs_"].update(abs_, 1)
            self.metrics["err/abs_rel"].update(abs_rel, 1)
            self.metrics["err/sq_rel"].update(sq_rel, 1)
            self.metrics["err/rms"].update(rms, 1)
            self.metrics["err/log_rms"].update(rms_log, 1)
            self.metrics["err/log10"].update(log10, 1)
            self.metrics["acc/a1"].update(a1, 1)
            self.metrics["acc/a2"].update(a2, 1)
            self.metrics["acc/a3"].update(a3, 1)

    def print(self, dir=None):
        avg_metrics = []
        avg_metrics.append(self.metrics["err/abs_"].avg)
        avg_metrics.append(self.metrics["err/abs_rel"].avg)
        avg_metrics.append(self.metrics["err/sq_rel"].avg)
        avg_metrics.append(self.metrics["err/rms"].avg)
        avg_metrics.append(self.metrics["err/log_rms"].avg)
        avg_metrics.append(self.metrics["err/log10"].avg)
        avg_metrics.append(self.metrics["acc/a1"].avg)
        avg_metrics.append(self.metrics["acc/a2"].avg)
        avg_metrics.append(self.metrics["acc/a3"].avg)

        print(
            "\n  " + ("{:>9} | " * 9).format("abs_", "abs_rel", "sq_rel", "rms", "rms_log", "log10", "a1", "a2", "a3"))
        print(("&  {: 8.5f} " * 9).format(*avg_metrics))

        if dir is not None:
            file = os.path.join(dir, "result.txt")
            with open(file, 'w') as f:
                print("\n  " + ("{:>9} | " * 9).format("abs_", "abs_rel", "sq_rel", "rms", "rms_log",
                                                       "log10", "a1", "a2", "a3"), file=f)
                print(("&  {: 8.5f} " * 9).format(*avg_metrics), file=f)


def build_evaluator(config, default_median_align=True):
    eval_cfg = config.get("eval_align", {}) or {}
    eval_depth_cfg = config.get("eval_depth", {}) or {}
    model_args = config.get("model", {}).get("args", {})

    median_align = bool(eval_cfg.get("enabled", config.get("median_align", default_median_align)))
    align_mode = str(eval_cfg.get("mode", "scale_shift" if median_align else "none"))
    min_depth = float(eval_depth_cfg.get("min_depth", model_args.get("min_depth", 0.1)))
    max_depth = float(eval_depth_cfg.get("max_depth", model_args.get("max_depth", 10.0)))
    align_fit_min_depth = eval_cfg.get("fit_min_depth", None)
    align_fit_max_depth = eval_cfg.get("fit_max_depth", None)
    if align_fit_min_depth is not None:
        align_fit_min_depth = float(align_fit_min_depth)
    if align_fit_max_depth is not None:
        align_fit_max_depth = float(align_fit_max_depth)

    return Evaluator(
        median_align=median_align,
        align_mode=align_mode,
        min_depth=min_depth,
        max_depth=max_depth,
        align_fit_min_depth=align_fit_min_depth,
        align_fit_max_depth=align_fit_max_depth,
    )
