from __future__ import print_function

import os
import random

import cv2
import numpy as np
import torch
from torch.utils import data
from torchvision import transforms

from .util import Equirec2Cube


def read_list(list_file):
    pairs = []
    with open(list_file, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 2:
                pairs.append(parts[:2])
    return pairs


def _load_npz_depth(path):
    raw = np.load(path)
    if isinstance(raw, np.lib.npyio.NpzFile):
        preferred_keys = ("depth", "dpth", "arr_0", "data")
        key = next((k for k in preferred_keys if k in raw.files), raw.files[0] if raw.files else None)
        if key is None:
            raise ValueError(f"Empty npz depth file: {path}")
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
    if depth.ndim != 2:
        raise ValueError(f"Unsupported Holicity depth shape {depth.shape}: {path}")
    return depth.astype(np.float32)


class Holicity(data.Dataset):
    """HoliCity panoramic RGB/depth dataset.

    Expected list format per line:
      pan512/train/2008-07/name.jpg panorama-depth/train/2008-07/name_LD_dpth.npz

    HoliCity depth renderings are metric depth maps in meters.
    """

    def __init__(
        self,
        root_dir,
        list_file,
        height=512,
        width=1024,
        color_augmentation=True,
        LR_filp_augmentation=True,
        yaw_rotation_augmentation=True,
        repeat=1,
        is_training=False,
        min_depth=0.1,
        max_depth=40.0,
    ):
        self.root_dir = root_dir
        self.rgb_depth_list = read_list(list_file)
        if is_training and repeat > 1:
            self.rgb_depth_list = int(repeat) * self.rgb_depth_list

        self.w = int(width)
        self.h = int(height)
        self.min_depth_meters = float(min_depth)
        self.max_depth_meters = float(max_depth)

        self.color_augmentation = color_augmentation
        self.LR_filp_augmentation = LR_filp_augmentation
        self.yaw_rotation_augmentation = yaw_rotation_augmentation
        self.is_training = is_training

        self.e2c = Equirec2Cube(self.h, self.w, self.h // 2)

        if self.color_augmentation:
            try:
                self.brightness = (0.8, 1.2)
                self.contrast = (0.8, 1.2)
                self.saturation = (0.8, 1.2)
                self.hue = (-0.1, 0.1)
                self.color_aug = transforms.ColorJitter(
                    self.brightness, self.contrast, self.saturation, self.hue)
            except TypeError:
                self.brightness = 0.2
                self.contrast = 0.2
                self.saturation = 0.2
                self.hue = 0.1
                self.color_aug = transforms.ColorJitter(
                    self.brightness, self.contrast, self.saturation, self.hue)

        self.to_tensor = transforms.ToTensor()
        self.normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        print(f"[{'Train' if is_training else 'Val/Test'}] Loaded {len(self.rgb_depth_list)} Holicity pairs from {list_file}")

    def __len__(self):
        return len(self.rgb_depth_list)

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()

        rgb_rel_path, depth_rel_path = self.rgb_depth_list[idx]
        rgb_path = os.path.join(self.root_dir, rgb_rel_path)
        depth_path = os.path.join(self.root_dir, depth_rel_path)

        rgb = cv2.imread(rgb_path)
        if rgb is None:
            raise FileNotFoundError(f"Could not read Holicity RGB: {rgb_path}")
        rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, dsize=(self.w, self.h), interpolation=cv2.INTER_CUBIC)

        gt_depth = _load_npz_depth(depth_path)
        gt_depth = cv2.resize(gt_depth, dsize=(self.w, self.h), interpolation=cv2.INTER_NEAREST)
        gt_depth = np.nan_to_num(gt_depth, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        gt_depth[gt_depth < self.min_depth_meters] = 0.0
        gt_depth[gt_depth > self.max_depth_meters + 1.0] = self.max_depth_meters + 1.0

        if self.is_training and self.yaw_rotation_augmentation:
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

        cube_rgb = self.e2c.run(rgb)
        cube_aug_rgb = self.e2c.run(aug_rgb)

        rgb_tensor = self.to_tensor(rgb.copy())
        cube_rgb_tensor = self.to_tensor(cube_rgb.copy())
        aug_rgb_tensor = self.to_tensor(aug_rgb.copy())
        cube_aug_rgb_tensor = self.to_tensor(cube_aug_rgb.copy())

        gt_depth = torch.from_numpy(np.expand_dims(gt_depth, axis=0)).float()

        inputs = {
            "rgb": rgb_tensor,
            "normalized_rgb": self.normalize(aug_rgb_tensor),
            "cube_rgb": cube_rgb_tensor,
            "normalized_cube_rgb": self.normalize(cube_aug_rgb_tensor),
            "gt_depth": gt_depth,
        }
        inputs["val_mask"] = (
            (inputs["gt_depth"] >= self.min_depth_meters)
            & (inputs["gt_depth"] <= self.max_depth_meters)
            & torch.isfinite(inputs["gt_depth"])
        )
        return inputs
