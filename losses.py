from __future__ import absolute_import, division, print_function

import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(10)
torch.cuda.manual_seed(10)


class L1Loss(nn.Module):
    def __init__(self):
        super(L1Loss, self).__init__()

    def forward(self, target, pred, mask=None):
        assert pred.dim() == target.dim(), "inconsistent dimensions"

        valid_mask = (target > 0).detach()

        if mask is not None:
            valid_mask *= mask.detach()

        diff = target - pred
        diff = diff[valid_mask]
        loss = diff.abs().mean()
        return loss


class L2Loss(nn.Module):
    def __init__(self):
        super(L2Loss, self).__init__()

    def forward(self, target, pred, mask=None):
        assert pred.dim() == target.dim(), "inconsistent dimensions"
        valid_mask = (target > 0).detach()
        if mask is not None:
            valid_mask *= mask.detach()

        diff = target - pred
        diff = diff[valid_mask]
        loss = (diff**2).mean()
        return loss


class BerhuLoss(nn.Module):
    def __init__(self, threshold=0.2):
        super(BerhuLoss, self).__init__()
        self.threshold = threshold

    def forward(self, target, pred, mask=None):
        assert pred.dim() == target.dim(), "inconsistent dimensions"
        valid_mask = (target > 0).detach()
        if mask is not None:
            valid_mask *= mask.detach()

        diff = torch.abs(target - pred)
        diff = diff[valid_mask]
        delta = self.threshold * torch.max(diff).data.cpu().numpy()

        part1 = -F.threshold(-diff, -delta, 0.)
        part2 = F.threshold(diff ** 2 + delta ** 2, 2.0*delta ** 2, 0.)
        part2 = part2 / (2. * delta)
        diff = part1 + part2
        loss = diff.mean()
        return loss
    
class Silog_Loss(nn.Module):
    def __init__(self, variance_focus=0.85):
        super(Silog_Loss, self).__init__()
        self.variance_focus = variance_focus

    def forward(self, target, pred, mask=None):
        d = torch.log(pred[mask]) - torch.log(target[mask])
        return torch.sqrt((d ** 2).mean() - self.variance_focus * (d.mean() ** 2)) * 10.0


class RMSELog(nn.Module):
    def __init__(self):
        super(RMSELog, self).__init__()

    def forward(self, target, pred, mask=None):
        #assert pred.dim() == target.dim(), "inconsistent dimensions"
        valid_mask = (target > 0).detach()
        if mask is not None:
            valid_mask *= mask.detach()
        target = target[valid_mask]
        pred = pred[valid_mask]
        log_error = torch.abs(torch.log(target / (pred + 1e-12)))
        loss = torch.sqrt(torch.mean(log_error**2))
        return loss


def gradient(x):
    """Forward finite differences with padding to keep the input shape."""
    grad_x = x[..., :, 1:] - x[..., :, :-1]
    grad_y = x[..., 1:, :] - x[..., :-1, :]
    grad_x = F.pad(grad_x, (0, 1, 0, 0))
    grad_y = F.pad(grad_y, (0, 0, 0, 1))
    return grad_x, grad_y


def gradient_valid_mask(mask):
    """A gradient target is valid only when both neighboring depth pixels exist."""
    mask = mask.bool()
    mask_x = mask[..., :, 1:] & mask[..., :, :-1]
    mask_y = mask[..., 1:, :] & mask[..., :-1, :]
    mask_x = F.pad(mask_x, (0, 1, 0, 0))
    mask_y = F.pad(mask_y, (0, 0, 0, 1))
    return mask_x, mask_y


class SilogGradientLoss(nn.Module):
    """Silog depth loss plus L1 supervision on x/y depth gradients."""

    def __init__(self, variance_focus=0.85, grad_weight=1.0):
        super().__init__()
        self.depth_loss = Silog_Loss(variance_focus=variance_focus)
        self.grad_weight = float(grad_weight)

    @staticmethod
    def _masked_l1(target, pred, mask):
        mask = mask.bool()
        if not mask.any():
            return pred.sum() * 0.0
        return (target - pred).abs()[mask].mean()

    def forward(self, target, pred, mask=None):
        if mask is None:
            mask = (target > 0).detach()

        depth_loss = self.depth_loss(target.float(), pred, mask)

        target_x, target_y = gradient(target.float())
        pred_x, pred_y = gradient(pred)
        mask_x, mask_y = gradient_valid_mask(mask)

        grad_loss = self._masked_l1(target_x, pred_x, mask_x) + self._masked_l1(target_y, pred_y, mask_y)
        return depth_loss + self.grad_weight * grad_loss


class BerhuGradientLoss(nn.Module):
    """BerHu depth loss plus BerHu-style supervision on x/y depth gradients."""

    def __init__(self, threshold=0.2, grad_weight=1.0):
        super().__init__()
        self.depth_loss = BerhuLoss(threshold=threshold)
        self.threshold = float(threshold)
        self.grad_weight = float(grad_weight)

    def _masked_berhu(self, target, pred, mask):
        mask = mask.bool()
        if not mask.any():
            return pred.sum() * 0.0

        diff = (target - pred).abs()[mask]
        if diff.numel() == 0:
            return pred.sum() * 0.0

        delta = self.threshold * diff.detach().max()
        if delta <= 0:
            return diff.mean()

        l1_part = diff
        l2_part = (diff ** 2 + delta ** 2) / (2.0 * delta)
        return torch.where(diff <= delta, l1_part, l2_part).mean()

    def forward(self, target, pred, mask=None):
        if mask is None:
            mask = (target > 0).detach()

        depth_loss = self.depth_loss(target.float(), pred, mask)

        target_x, target_y = gradient(target.float())
        pred_x, pred_y = gradient(pred)
        mask_x, mask_y = gradient_valid_mask(mask)

        grad_loss = self._masked_berhu(target_x, pred_x, mask_x) + self._masked_berhu(target_y, pred_y, mask_y)
        return depth_loss + self.grad_weight * grad_loss


def build_loss(config):
    loss_name = str(config["loss"]).lower()
    loss_args = dict(config.get("loss_args", {}) or {})

    def pick_args(*keys):
        return {key: loss_args[key] for key in keys if key in loss_args}

    losses_dict = {
        "berhu": lambda: BerhuLoss(**pick_args("threshold")),
        "silog": lambda: Silog_Loss(**pick_args("variance_focus")),
        "silog_gradient": lambda: SilogGradientLoss(**pick_args("variance_focus", "grad_weight")),
        "silog_grad": lambda: SilogGradientLoss(**pick_args("variance_focus", "grad_weight")),
        "berhu_gradient": lambda: BerhuGradientLoss(**pick_args("threshold", "grad_weight")),
        "berhu_grad": lambda: BerhuGradientLoss(**pick_args("threshold", "grad_weight")),
        "rmselog": lambda: RMSELog(),
    }
    if loss_name not in losses_dict:
        raise KeyError(f"Unsupported loss={loss_name!r}. Available losses: {sorted(losses_dict)}")
    return losses_dict[loss_name]()
