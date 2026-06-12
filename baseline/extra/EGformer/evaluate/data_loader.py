import os
from torch.utils import data
from torchvision import transforms
from PIL import ImageEnhance
import random
from PIL import Image
import torch.nn as nn
from torch.autograd import Variable
import torch
from torch.utils.data import RandomSampler
import torchvision.transforms.functional as F
from imageio import imread
import numpy as np
from skimage import io
#import OpenEXR, Imath, array
import math
import os.path as osp
import torch.utils.data
from skimage.transform import rescale,resize


def _read_pano360d_pairs(list_file):
    pairs = []
    with open(list_file, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 2:
                pairs.append(parts[:2])
    return pairs


def _load_holicity_depth(path):
    raw = np.load(path)
    if isinstance(raw, np.lib.npyio.NpzFile):
        preferred_keys = ("depth", "dpth", "arr_0", "data")
        key = next((k for k in preferred_keys if k in raw.files), raw.files[0] if raw.files else None)
        if key is None:
            raise ValueError("Empty Holicity depth file: {}".format(path))
        depth = raw[key]
    else:
        depth = raw
    depth = np.asarray(depth)
    if depth.ndim == 3:
        if depth.shape[-1] == 1:
            depth = depth[..., 0]
        elif depth.shape[0] == 1:
            depth = depth[0]
        else:
            depth = depth[..., 0]
    return np.nan_to_num(depth.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)


class Pano360D_loader(data.Dataset):
    def __init__(self, root, list_file, dataset, height=512, width=1024,
                 transform=None, transform_t=None):
        self.root = root
        self.pairs = _read_pano360d_pairs(list_file)
        self.dataset = dataset
        self.height = int(height)
        self.width = int(width)
        self.transform = transform
        self.transform_t = transform_t

    def __len__(self):
        return len(self.pairs)

    def _read_depth(self, path):
        if self.dataset == "holicity":
            depth = _load_holicity_depth(path)
        else:
            depth = np.asarray(Image.open(path), dtype=np.float32)
            if self.dataset == "matterport3d":
                depth = depth / 4000.0
            elif self.dataset == "stanford2d3d":
                depth = np.where(depth == 65535, 0.0, depth / 512.0)
        if depth.shape != (self.height, self.width):
            depth = resize(depth, (self.height, self.width), order=0,
                           preserve_range=True, anti_aliasing=False).astype(np.float32)
        return depth

    def __getitem__(self, index):
        rgb_rel, depth_rel = self.pairs[index]
        image_path = os.path.join(self.root, rgb_rel)
        depth_path = os.path.join(self.root, depth_rel)

        image = Image.open(image_path).convert("RGB")
        if image.size != (self.width, self.height):
            image = image.resize((self.width, self.height), Image.BILINEAR)
        depth = self._read_depth(depth_path)

        return {
            "color": self.transform(image) if self.transform is not None else image,
            "depth": self.transform_t(depth) if self.transform_t is not None else depth,
        }

class S3D_loader(data.Dataset):
    def __init__(self,root,transform = None,transform_t = None):
            "makes directory list which lies in the root directory"
            if True:
                dir_path = list(map(lambda x:os.path.join(root,x),os.listdir(root)))
                dir_path_deep=[]
                left_path=[]
                right_path=[]
                self.image_paths = []
                self.depth_paths = []
                dir_sub_dir=[]
 

                for dir_sub in dir_path:
                    
                    sub_path = os.path.join(dir_sub,'2D_rendering')
                    sub_path_list = os.listdir(sub_path)
                    

                    for path in sub_path_list:
                        dir_sub_dir.append(os.path.join(sub_path,path,'panorama/full'))
                

                for final_path in dir_sub_dir:
                    self.image_paths.append(os.path.join(final_path,'rgb_rawlight.png'))                    
                    self.depth_paths.append(os.path.join(final_path,'depth.png'))                    



                self.transform = transform
                self.transform_t = transform_t

    def __getitem__(self,index):
           
        if True:
            
            image_path = self.image_paths[index]
            depth_path = self.depth_paths[index]
                
            image = Image.open(image_path).convert('RGB')
            depth = imread(depth_path,as_gray=True).astype(np.float)

            data=[]

        if self.transform is not None:
            data.append(self.transform(image))
            data.append(self.transform_t(depth))
        return data

    def __len__(self):
        
        return len(self.image_paths)


class Sample_loader(data.Dataset):
    def __init__(self,root,transform = None,transform_t = None):
            "makes directory list which lies in the root directory"
            if True:
                dir_path = list(map(lambda x:os.path.join(root,x),os.listdir(root)))
                self.image_paths = []
                self.depth_paths = []
                dir_sub_dir=[]


                index = 0 
                for path in dir_path:
                    file_list = os.listdir(path)
                    for file_name in file_list:
                        self.image_paths.append(os.path.join(path,file_name))

                        index = index + 1

                self.image_paths.sort()
                self.transform = transform
                self.transform_t = transform_t

    def __getitem__(self,index):
           
        if True:
            
            image_path = self.image_paths[index]
                
            image = Image.open(image_path).convert('RGB')

            data=[]

        if self.transform is not None:
            data.append(self.transform(image))
        return data

    def __len__(self):
        
        return len(self.image_paths)

