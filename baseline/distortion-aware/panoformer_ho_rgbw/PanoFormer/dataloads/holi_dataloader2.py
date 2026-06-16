import numpy as np
# import dataloaders.transforms as transforms
from PanoFormer.dataloads.holicity2 import Holicity
# from PanoFormer.dataloads.dataloader2 import MyDataloader

class HOLIDataset2(Holicity):


    def __init__(self, rgbpath, gtpath, type, sparsifier=None, modality='rgbd'):
        super(HOLIDataset2, self).__init__(rgbpath, gtpath, type, sparsifier, modality)
        self.output_size = (256, 512) #TODO:输出图像大小


    def train_transform(self, rgb, depth):

        depth_np = depth
        rgb_np = np.asfarray(rgb, dtype='float') / 255
        return rgb_np, depth_np

    def val_transform(self, rgb, depth):

        depth_np = depth
        depth_np = np.asfarray(depth_np, dtype='float32')

        rgb_np = np.asfarray(rgb, dtype='float') / 255

        return rgb_np, depth_np

