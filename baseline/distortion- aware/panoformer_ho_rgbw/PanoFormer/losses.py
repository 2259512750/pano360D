from __future__ import absolute_import, division, print_function

import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np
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

    def forward(self, target, pred, mask=None, d_map=None):
        assert pred.dim() == target.dim(), "inconsistent dimensions"
        #valid_mask = (target > 0).detach()
        #if mask is not None:
            #valid_mask *= mask.detach()

        diff = torch.abs(target - pred)
        #diff = diff[valid_mask]
        #d_map = d_map[valid_mask]
        delta = self.threshold * torch.max(diff).data.cpu().numpy()

        part1 = -F.threshold(-diff, -delta, 0.)
        part2 = F.threshold(diff ** 2 + delta ** 2, 2.0*delta ** 2, 0.)
        part2 = part2 / (2. * delta)
        diff = part1 + part2
        loss = diff.mean()
        return loss

class Binloss(nn.Module):
    def __init__(self, threshold=0.2):
        super(Binloss, self).__init__()
        self.threshold = threshold
    def forward(self, pred, target):

        data1 = pred.detach().cpu().numpy()
        data1 = data1.ravel()

        # nums, bins, patches = plt.hist(data1, bins=20, edgecolor='k', density=True)
        nums, bins = np.histogram(data1, bins=20, density=True)
        mask = []
        diff = target - pred
        # diff = torch.from_numpy(diff)
        diff_all = 0
        diff_area = []

        for i in range(20):
            lef = bins[i]
            right = bins[i + 1]

            mask1 = pred > lef
            mask2 = pred < right
            mask3 = torch.logical_and(mask2, mask1)
            mask.append(mask3)
            diff1 = (diff * mask[i]).abs().mean() * nums[i]
            diff_area.append(diff1)
            diff_all += diff_area[i]

        self.loss = self.threshold * diff_all

        return self.loss
