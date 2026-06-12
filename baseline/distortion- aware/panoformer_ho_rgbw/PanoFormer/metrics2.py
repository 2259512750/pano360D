# import torch
# import math
# import numpy as np
#
# def log10(x):
#     """Convert a new tensor with the base-10 logarithm of the elements of x. """
#     return torch.log(x) / math.log(10)
#
# class Result(object):
#     def __init__(self):
#         self.mae = 0
#         self.mre = 0
#         self.rmse = 0
#         self.delta1 = 0
#         self.delta2 = 0
#         self.delta3 = 0
#
#
#         # self.irmse, self.imae = 0, 0
#         # self.mse  = 0
#         # self.lg10 = 0, 0
#         # self.data_time, self.gpu_time = 0, 0
#
#     def set_to_worst(self):
#         self.mae = np.inf
#         self.mre = np.inf
#         self.rmse = np.inf
#         self.delta1 = 0
#         self.delta2 = 0
#         self.delta3 = 0
#
#         # self.irmse, self.imae = np.inf, np.inf
#         # self.mse = np.inf
#         # self.lg10 = np.inf, np.inf
#         # self.data_time, self.gpu_time = 0, 0
#
#     def update(self, mae, mre, rmse,  delta1, delta2, delta3):
#         self.mae = mae
#         self.mre = mre
#         self.rmse = rmse
#         self.delta1 = delta1
#         self.delta2 = delta2
#         self.delta3 = delta3
#
#         # self.irmse, self.imae = irmse, imae
#         # self.lg10 = lg10
#         # self.data_time, self.gpu_time = data_time, gpu_time
#
#     def evaluate(self, output, gt):
#         gt_depth = gt
#         pred_depth = output
#         gt_depth[gt_depth <= 0.1] = 0.1
#         pred_depth[pred_depth <= 0.1] = 0.1
#         gt_depth[gt_depth >= 80] = 80# TODO：最大深度
#         pred_depth[pred_depth >= 80] = 80
#
#         abs_diff = (pred_depth - gt_depth).abs()
#
#         self.mae = float(abs_diff.mean())
#         self.mre = float((abs_diff / gt_depth).mean())
#         self.mse = float((torch.pow(abs_diff, 2)).mean())
#         self.rmse = math.sqrt(self.mse)
#         maxRatio = torch.max(pred_depth / gt_depth, gt_depth / pred_depth)
#         self.delta1 = float((maxRatio < 1.25).float().mean())
#         self.delta2 = float((maxRatio < 1.25 ** 2).float().mean())
#         self.delta3 = float((maxRatio < 1.25 ** 3).float().mean())
#
#         # self.lg10 = float((log10(pred_depth) - log10(gt_depth)).abs().mean())
#
#
#
#
#         # self.data_time = 0
#         # self.gpu_time = 0
#
#         # inv_output = 1 / pred_depth
#         # inv_target = 1 / gt_depth
#         # abs_inv_diff = (inv_output - inv_target).abs()
#         # self.irmse = math.sqrt((torch.pow(abs_inv_diff, 2)).mean())
#         # self.imae = float(abs_inv_diff.mean())
#
#
# class AverageMeter(object):
#     def __init__(self):
#         self.reset()
#
#     def reset(self):
#         self.count = 0.0
#
#         self.sum_mae = 0
#         self.sum_mre = 0
#         self.sum_rmse = 0
#         self.sum_delta1 = 0
#         self.sum_delta2 = 0
#         self.sum_delta3 = 0
#
#         # self.sum_irmse, self.sum_imae = 0, 0
#         # self.sum_mse, self.sum_rmse, self.sum_mae = 0, 0, 0
#         # self.sum_mre, self.sum_lg10 = 0, 0
#         # self.sum_delta1, self.sum_delta2, self.sum_delta3 = 0, 0, 0
#         # self.sum_data_time, self.sum_gpu_time = 0, 0
#
#     def update(self, result, gpu_time, data_time, n=1):
#         self.count += n
#
#         self.sum_rmse += n * result.rmse
#         self.sum_mae += n * result.mae
#         self.sum_mre += n * result.mre
#         self.sum_delta1 += n * result.delta1
#         self.sum_delta2 += n * result.delta2
#         self.sum_delta3 += n * result.delta3
#
#         # self.sum_irmse += n*result.irmse
#         # self.sum_imae += n*result.imae
#         # self.sum_mse += n*result.mse
#         # self.sum_lg10 += n*result.lg10
#         # self.sum_data_time += n*data_time
#         # self.sum_gpu_time += n*gpu_time
#
#     def average(self):
#         avg = Result()
#         avg.update(
#             self.sum_mae / self.count,
#             self.sum_mre / self.count,
#             self.sum_rmse / self.count,
#             self.sum_delta1 / self.count,
#             self.sum_delta2 / self.count,
#             self.sum_delta3 / self.count)
#
#             # self.sum_irmse / self.count,
#             # self.sum_imae / self.count,
#             # self.sum_mse / self.count,
#             #  self.sum_lg10 / self.count,
#             # self.sum_gpu_time / self.count, self.sum_data_time / self.count)
#         return avg

import torch
import math
import numpy as np

def log10(x):
    """Convert a new tensor with the base-10 logarithm of the elements of x. """
    return torch.log(x) / math.log(10)

class Result(object):
    def __init__(self, max_depth=80.0):
        self.max_depth = max_depth
        self.irmse, self.imae = 0, 0
        self.mse, self.rmse, self.mae = 0, 0, 0
        self.mre, self.lg10, self.absrel = 0, 0, 0
        self.delta1, self.delta2, self.delta3 = 0, 0, 0
        self.data_time, self.gpu_time = 0, 0

    def set_to_worst(self):
        self.irmse, self.imae = np.inf, np.inf
        self.mse, self.rmse, self.mae = np.inf, np.inf, np.inf
        self.mre, self.lg10 , self.absrel = np.inf, np.inf, np.inf
        self.delta1, self.delta2, self.delta3 = 0, 0, 0
        self.data_time, self.gpu_time = 0, 0

    def update(self, mae, mre, rmse, delta1, delta2, delta3, irmse, imae, mse, lg10,  gpu_time, data_time, absrel):
        self.irmse, self.imae = irmse, imae
        self.mse, self.rmse, self.mae = mse, rmse, mae
        self.mre, self.lg10 ,self.absrel= mre, lg10, absrel
        self.delta1, self.delta2, self.delta3 = delta1, delta2, delta3
        self.data_time, self.gpu_time = data_time, gpu_time

    def evaluate(self, output, target):
        gt_depth = target
        pred_depth = output
        # gt_depth = torch.clamp(gt_depth, min=0.1, max=80)
        # pred_depth = torch.clamp(pred_depth, min=0.1, max=80)

        gt_depth[gt_depth <= 0.1] = 0.1
        pred_depth[pred_depth <= 0.1] = 0.1
        gt_depth[gt_depth >= self.max_depth] = self.max_depth
        pred_depth[pred_depth >= self.max_depth] = self.max_depth

        # gt_depth[gt_depth >= 16] = 16  # TODO：最大深度
        # pred_depth[pred_depth >= 16] = 16
        # target[target <= 0.1] = 0.1
        # output[output <= 0.1] = 0.1
        # target[target >= 80] = 80  # 10 or 16
        # output[output >= 80] = 80

        abs_diff = (pred_depth - gt_depth).abs()
        # abs_diff = (output - target).abs()#绝对值

        self.mse = float((torch.pow(abs_diff, 2)).mean())
        self.rmse = math.sqrt(self.mse)
        self.mae = float(abs_diff.mean())
        # self.mae = float(((abs_diff ** 2) / gt_depth).mean())
        self.lg10 = float((log10(pred_depth) - log10(gt_depth)).abs().mean())
        self.mre = float((abs_diff / target).mean())
        self.absrel = float((abs_diff / target).mean())

        maxRatio = torch.max(pred_depth / gt_depth, gt_depth / pred_depth)
        self.delta1 = float((maxRatio < 1.25).float().mean())
        self.delta2 = float((maxRatio < 1.25 ** 2).float().mean())
        self.delta3 = float((maxRatio < 1.25 ** 3).float().mean())
        self.data_time = 0
        self.gpu_time = 0

        inv_output = 1 / pred_depth
        inv_target = 1 / gt_depth
        abs_inv_diff = (inv_output - inv_target).abs()
        self.irmse = math.sqrt((torch.pow(abs_inv_diff, 2)).mean())
        self.imae = float(abs_inv_diff.mean())


class AverageMeter(object):
    def __init__(self):
        self.reset()

    def reset(self):
        self.count = 0.0

        self.sum_irmse, self.sum_imae = 0, 0
        self.sum_mse, self.sum_rmse, self.sum_mae = 0, 0, 0
        self.sum_mre, self.sum_lg10, self.absrel = 0, 0, 0
        self.sum_delta1, self.sum_delta2, self.sum_delta3 = 0, 0, 0
        self.sum_data_time, self.sum_gpu_time = 0, 0

    def update(self, result, gpu_time, data_time, n=1):
        self.count += n

        self.sum_irmse += n*result.irmse
        self.sum_imae += n*result.imae
        self.sum_mse += n*result.mse
        self.sum_rmse += n*result.rmse
        self.sum_mae += n*result.mae
        self.sum_mre += n*result.mre
        self.sum_lg10 += n*result.lg10
        self.sum_delta1 += n*result.delta1
        self.sum_delta2 += n*result.delta2
        self.sum_delta3 += n*result.delta3
        self.sum_data_time += n*data_time
        self.sum_gpu_time += n*gpu_time
        self.absrel += n * result.absrel

    def average(self):
        avg = Result()
        avg.update(

            self.sum_mae / self.count,
            self.sum_mre / self.count,
            self.sum_rmse / self.count,
            self.sum_delta1 / self.count,
            self.sum_delta2 / self.count,
            self.sum_delta3 / self.count,

            self.sum_irmse / self.count,
            self.sum_imae / self.count,
            self.sum_mse / self.count,

            self.sum_lg10 / self.count,

            self.sum_gpu_time / self.count,
            self.sum_data_time / self.count,
            self.absrel / self.count,
        )
        return avg
