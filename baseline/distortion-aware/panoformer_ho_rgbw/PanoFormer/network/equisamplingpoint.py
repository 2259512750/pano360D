import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from PanoFormer.network.GridGenerator import GridGenerator


def genSamplingPattern(h, w, kh, kw, stride=1):#kh,kw采样窗口的高度和宽度
    gridGenerator = GridGenerator(h, w, (kh, kw), stride) # 生成一个王个生成器，用来创建采样模式
    LonLatSamplingPattern = gridGenerator.createSamplingPattern()#生成采样模式

    # generate grid to use `F.grid_sample`
    # lat_grid = (LonLatSamplingPattern[:, :, :, 0] / h) * 2 - 1
    # lon_grid = (LonLatSamplingPattern[:, :, :, 1] / w) * 2 - 1

    grid = LonLatSamplingPattern#np.stack((lon_grid, lat_grid), axis=-1) #TODO：生成一个张量输入网络
    with torch.no_grad():
      grid = torch.FloatTensor(grid)
      grid.requires_grad = False

    return grid