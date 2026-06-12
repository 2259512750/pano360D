from __future__ import print_function
import os
import cv2
import matplotlib.pyplot as plt
import numpy as np
import random

import torch
from torch.utils import data
from torchvision import transforms
from PIL import Image
import PanoFormer.transforms as transform
to_tensor = transform.ToTensor()
# def read_list(list_file):
#     rgb_depth_list = []
#     with open(list_file) as f:
#         lines = f.readlines()
#         for line in lines:
#             rgb_depth_list.append(line.strip().split(" "))
#     return rgb_depth_list

IMG_EXTENSIONS = ['.jpg',]

def is_image_rgb_file(filename):
    IMG_EXTENSIONS = ['.jpg', ]#holicity
    # IMG_EXTENSIONS = ['.png', ]#matterport
    return any(filename.endswith(extension) for extension in IMG_EXTENSIONS)

def is_image_dep_file(filename):
    IMG_EXTENSIONS = ['.npz', ]
    # IMG_EXTENSIONS = ['.npy', ]#matterport
    return any(filename.endswith(extension) for extension in IMG_EXTENSIONS)
def read_rgb_list(list_file,rgb_path):
    rgb_list = []
    with open(list_file) as f:
        lines = f.readlines()
        for line in lines:
            line = line.strip()
            # p1 = '/workspace/datasets/holicity/panorama2/train'
            p1 = rgb_path
            p = os.path.join(p1, line)
            for i in os.listdir(p):
                rgb_list.append(i)
    return rgb_list

def read_depth_list(list_file,depth_path):
    depth_list = []
    with open(list_file) as f:
        lines = f.readlines()
        for line in lines:
            line = line.strip()
            # p1 = '/workspace/datasets/holicity/panorama-depth/train'
            p1 = depth_path
            p = os.path.join(p1, line)
            # line = p.split(" ")

            for i in os.listdir(p):
                depth_list.append(i)
    return depth_list

# def read_val_rgb_list(list_file):
#     rgb_list = []
#     with open(list_file) as f:
#         lines = f.readlines()
#         for line in lines:
#             line = line.strip()
#             p1 = '/workspace/datasets/holicity/panorama2/val'
#             p = os.path.join(p1, line)
#             # line = p.split(" ")
#
#             for i in os.listdir(p):
#                 rgb_list.append(i)
#     return rgb_list
#
# def read_val_depth_list(list_file):
#     depth_list = []
#     with open(list_file) as f:
#         lines = f.readlines()
#         for line in lines:
#             line = line.strip()
#             p1 = '/workspace/datasets/holicity/panorama-depth/val'
#             p = os.path.join(p1, line)
#             # line = p.split(" ")
#
#             for i in os.listdir(p):
#                 depth_list.append(i)
#     return depth_list

def find_classes(dir):
    classes = [d for d in os.listdir(dir) if os.path.isdir(os.path.join(dir, d))]
    classes.sort()
    class_to_idx = {classes[i]: i for i in range(len(classes))}
    return classes, class_to_idx

def make_rgb_dataset(dir, class_to_idx):
    images = []
    dir = os.path.expanduser(dir)
    for target in sorted(os.listdir(dir)):
        d = os.path.join(dir, target)
        if not os.path.isdir(d):
            continue
        for root, _, fnames in sorted(os.walk(d)):
            for fname in sorted(fnames):
                if is_image_rgb_file(fname):
                    path = os.path.join(root, fname)
                    item = (path, class_to_idx[target])
                    images.append(item)
    return images

def make_dep_dataset(dir, class_to_idx):
    images = []
    dir = os.path.expanduser(dir)
    for target in sorted(os.listdir(dir)):
        d = os.path.join(dir, target)
        if not os.path.isdir(d):
            continue
        for root, _, fnames in sorted(os.walk(d)):
            for fname in sorted(fnames):
                if is_image_dep_file(fname):
                    path = os.path.join(root, fname)
                    item = (path, class_to_idx[target])
                    images.append(item)
    return images

def npy_loader(path):
    npz = np.load(path, allow_pickle=True)
    depth = npz['arr_0'] #holiciyt
    # depth = npz['depth']
    # depth = npz #matterport


    return depth

class Holicity(data.Dataset):
    """The Matterport3D Dataset"""

    # def __init__(self, root_dir, list_file, height=256, width=512, disable_color_augmentation=False,
    #              disable_LR_filp_augmentation=False, disable_yaw_rotation_augmentation=False, is_training=False):
    def __init__(self, rgbpath, gtpath, type, sparsifier=None, height=256, width=512, disable_color_augmentation=False,
                 disable_LR_filp_augmentation=False,
                 disable_yaw_rotation_augmentation=False, is_training=False, loader=npy_loader ):
        """
        Args:
            root_dir (string): Directory of the Stanford2D3D Dataset.
            list_file (string): Path to the txt file contain the list of image and depth files.
            height, width: input size.
            disable_color_augmentation, disable_LR_filp_augmentation,
            disable_yaw_rotation_augmentation: augmentation options.
            is_training (bool): True if the dataset is the training set.
        """

        self.rgb_dir = '/workspace/datasets/holicity/panorama2'#'/workspace/datasets/holicity/panorma2'
        self.depth_dir = '/workspace/datasets/holicity/panorama-depth'#'/workspace/datasets/holicity/panoma-depth'


        classes_rgb, class_to_idx_rgb = find_classes(rgbpath)
        classes_dep, class_to_idx_dep = find_classes(rgbpath)
        imgsrgb = make_rgb_dataset(rgbpath, class_to_idx_rgb)  # TODO:每张图像的RGB
        imgsdepth = make_dep_dataset(gtpath, class_to_idx_dep)  # TODO：每张图像的depth
        assert len(imgsrgb) > 0, "Found 0 images in subfolders of: " + rgbpath + "\n"
        print("Found {} images in {} folder.".format(len(imgsrgb), type))

        self.rgbpath = rgbpath
        self.gtpath = gtpath
        self.imgsrgb = imgsrgb
        self.imgsdepth = imgsdepth
        self.sparsifier = sparsifier

        self.classes_rgb = classes_rgb
        self.class_to_idx_rgb = class_to_idx_rgb

        self.classes_dep = classes_dep
        self.class_to_idx_dep = class_to_idx_dep
        # if type == 'train':
        #     self.transform = self.train_transform
        # elif type == 'val':
        #     self.transform = self.val_transform
        # else:
        #     raise (RuntimeError("Invalid dataset type: " + type + "\n"
        #                                                           "Supported dataset types are: train, val"))
        self.loader = loader  # TODO:h5

        if type == 'train':
            self.transform = self.train_transform
        elif type == 'val':
            self.transform = self.val_transform
        # if type == 'train':
        #     # scene_list_path = read_list(list_file)#训练集的名字，2008-07 2009-01
        #     rgb_path = os.path.join(self.rgb_dir, 'train') #'/workspace/datasets/holicity/panorama2/train'
        #     depth_path = os.path.join(self.depth_dir, 'train')#'/workspace/datasets/holicity/panorama-depth/train'
        #     self.rgb_scenes = read_rgb_list(list_file,rgb_path)
        #     self.depth_scenes = read_depth_list(list_file,depth_path)
        #
        #     # self.rgb_scenes = [rgb_path / folder[:-1] for folder in open(scene_list_path)]#每张rgb的路径
        #     # self.depth_scenes = [depth_path / folder[:-1] for folder in open(scene_list_path)]#每张depth的路径
        #     # scene_list_path = self.root / 'train.txt'
        #     # self.scenes = [self.root / folder[:-1] for folder in open(scene_list_path)]#每张图片的路径路径
        #     # self.transform = self.train_transform
        # elif type == 'val':
        #     # scene_list_path = read_list(list_file)  # 训练集的名字，2008-07 2009-01
        #     rgb_path = os.path.join(self.rgb_dir, 'val')
        #     depth_path = os.path.join(self.depth_dir, 'val')
        #     self.rgb_scenes = read_rgb_list(list_file, rgb_path)
        #     self.depth_scenes = read_depth_list(list_file, depth_path)
        #     # scene_list_path = self.root / 'val.txt'
        #     # self.scenes = [self.root / folder[:-1] for folder in open(scene_list_path)]
        #     # self.transform = self.val_transform
        # else:
        #     raise (RuntimeError("Invalid dataset type: " + type + "\n"
        #                                                           "Supported dataset types are: train, val"))
        # self.crawl_folders()

        self.w = width #TODO：获取图像高和宽
        self.h = height

        self.min_depth_meters = 0.1
        self.max_depth_meters = 40.0#TODO:在这里设置了最大maxdepth,原来是10

        self.color_augmentation = not disable_color_augmentation
        self.LR_filp_augmentation = not disable_LR_filp_augmentation
        self.yaw_rotation_augmentation = not disable_yaw_rotation_augmentation

        self.is_training = is_training

        if self.color_augmentation:
            try:
                self.brightness = (0.8, 1.2)
                self.contrast = (0.8, 1.2)
                self.saturation = (0.8, 1.2)
                self.hue = (-0.1, 0.1)
                self.color_aug= transforms.ColorJitter.get_params(
                    self.brightness, self.contrast, self.saturation, self.hue)
            except TypeError:
                self.brightness = 0.2
                self.contrast = 0.2
                self.saturation = 0.2
                self.hue = 0.1
                self.color_aug = transforms.ColorJitter.get_params(
                    self.brightness, self.contrast, self.saturation, self.hue)

        self.to_tensor = transforms.ToTensor()
        self.normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])#

    def crawl_folders(self):
        sequence_set = []
        for scene in self.rgb_scenes:
             # intrinsics = np.genfromtxt(scene / 'cam.txt').astype(np.float32).reshape((3, 3))
             for s in scene:
                imgs = sorted(scene.files('*.png'))
                depth_path = scene / 'GT'
                depths = sorted(depth_path.files('*.png'))

             for i in range(len(imgs)):
                sample = {'tgt': imgs[i], 'GT': depths[i]}
                sequence_set.append(sample)
        self.imgs = sequence_set
    def create_sparse_depth(self, rgb, depth):
            if self.sparsifier is None:
                return depth
            else:
                mask_keep = self.sparsifier.dense_to_sparse(rgb, depth)
                sparse_depth = np.zeros(depth.shape)

                sparse_depth[mask_keep] = depth[mask_keep]
                return sparse_depth
    def create_rgbd(self, rgb, depth):

            sparse_depth = self.create_sparse_depth(rgb, depth)
            rgbd = np.append(rgb, np.expand_dims(sparse_depth, axis=2), axis=2)
            return rgbd

    def __len__(self):
        return len(self.imgsrgb)

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()

        inputs = {}
        rgb, target = self.imgsrgb[idx]
        image = Image.open(rgb)
        rgb = np.array(image) #（256，512，3）#TODO:读取RGB图像


        path, target = self.imgsdepth[idx]
        gt_depth = self.loader(path)#（256，512）
        if self.transform is not None:
            rgb_np, depth_np = self.transform(rgb, gt_depth)

        rgb_np_tensot = to_tensor(rgb)
        depth_np_tensot = to_tensor(depth_np)
        depth_np_tensot = depth_np_tensot.unsqueeze(0)

        if self.is_training and self.yaw_rotation_augmentation:
            # random yaw rotation
            roll_idx = random.randint(0, self.w)
            rgb = np.roll(rgb, roll_idx, 1)
            gt_depth = np.roll(gt_depth, roll_idx, 1)

        if self.is_training and self.LR_filp_augmentation and random.random() > 0.5:
            rgb = cv2.flip(rgb, 1)
            gt_depth = cv2.flip(gt_depth, 1)

        if self.is_training and self.color_augmentation and random.random() > 0.5:
            aug_rgb = np.asarray(self.color_aug(transforms.ToPILImage()(rgb)))
        else:
            aug_rgb = rgb

        # sd = self.create_sparse_depth(rgb, gt_depth)
        # sd = self.to_tensor(sd)

        # sd = self.create_sparse_depth(rgb, gt_depth)
        # sd = self.to_tensor(sd.copy())
        # inputs["sd"] = sd
        #cube_rgb, cube_gt_depth = self.e2c.run(rgb, gt_depth[..., np.newaxis])

        rgb = self.to_tensor(rgb.copy())# rgb（256 512 3）-----(3 256,512）
        aug_rgb = self.to_tensor(aug_rgb.copy())


        # inputs["sd"] = sd
        inputs["rgb"] = rgb
        inputs["normalized_rgb"] = self.normalize(aug_rgb)
        # inputs["normalized_rgb"] = rgb_np_tensot
        self.max_depth_meters = 40 #TODO: MAX
        # inputs["gt_depth"] = torch.from_numpy(np.expand_dims(gt_depth, axis=0))
        inputs["gt_depth"] = depth_np_tensot
        inputs["val_mask"] = ((inputs["gt_depth"] > self.min_depth_meters) & (inputs["gt_depth"] <= self.max_depth_meters) & ~torch.isnan(inputs["gt_depth"]))

        """
        cube_gt_depth = torch.from_numpy(np.expand_dims(cube_gt_depth[..., 0], axis=0))
        inputs["cube_gt_depth"] = cube_gt_depth
        inputs["cube_val_mask"] = ((cube_gt_depth > 0) & (cube_gt_depth <= self.max_depth_meters)
                                   & ~torch.isnan(cube_gt_depth))
        """

        return inputs


