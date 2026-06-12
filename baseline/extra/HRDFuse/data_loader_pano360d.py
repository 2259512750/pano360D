import os
import random

import cv2
import numpy as np
import torch


def _read_pairs(path_to_img_list):
    pairs = []
    with open(path_to_img_list, "r", encoding="utf-8") as f:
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
            raise ValueError(f"Empty Holicity depth file: {path}")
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


class Dataset(torch.utils.data.Dataset):
    """pano360D split-compatible loader for HRDFuse."""

    def __init__(self, root_path, path_to_img_list, dataset="matterport3d",
                 rotate=False, flip=False, permute_color=False):
        self.root_path = root_path
        self.image_list = _read_pairs(path_to_img_list)
        self.dataset = dataset
        self.rotate = rotate
        self.flip = flip
        self.permute_color = permute_color
        self.pano_w = 1024
        self.pano_h = 512
        self.min_depth = 0.1
        self.max_depth = {"matterport3d": 10.0, "stanford2d3d": 8.0, "holicity": 40.0}[dataset]

    def __len__(self):
        return len(self.image_list)

    def __getitem__(self, idx):
        rgb_rel, depth_rel = self.image_list[idx]
        rgb = self.read_rgb(os.path.join(self.root_path, rgb_rel)).astype(np.float32) / 255.0
        depth = self.read_depth(os.path.join(self.root_path, depth_rel))

        if self.flip and torch.randint(2, size=(1,))[0].item() == 0:
            rgb = np.flip(rgb, axis=1)
            depth = np.flip(depth, axis=1)

        if self.rotate:
            dx = torch.randint(rgb.shape[1], size=(1,))[0].item()
            dx = dx // (rgb.shape[1] // 4) * (rgb.shape[1] // 4)
            rgb = np.roll(rgb, dx, axis=1)
            depth = np.roll(depth, dx, axis=1)

        if self.permute_color and torch.randint(4, size=(1,))[0].item() == 0:
            rgb = rgb[:, :, np.random.permutation(3)]

        depth = np.expand_dims(depth, 0)
        depth_mask = ((depth <= self.max_depth) & (depth > self.min_depth) & ~np.isnan(depth)).astype(np.uint8)
        depth *= depth_mask

        rgb = torch.from_numpy(rgb.transpose(2, 0, 1).copy()).float()
        depth = torch.from_numpy(depth.copy()).float()
        depth_mask = torch.from_numpy(depth_mask)
        return rgb, depth, depth_mask

    def read_rgb(self, path):
        rgb = cv2.imread(path)
        if rgb is None:
            raise FileNotFoundError(f"Could not read RGB: {path}")
        rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
        return cv2.resize(rgb, (self.pano_w, self.pano_h), interpolation=cv2.INTER_AREA)

    def read_depth(self, path):
        if self.dataset == "holicity":
            depth = _load_holicity_depth(path)
        else:
            depth = cv2.imread(path, cv2.IMREAD_ANYDEPTH)
            if depth is None:
                raise FileNotFoundError(f"Could not read depth: {path}")
            depth = depth.astype(np.float32)
            if self.dataset == "matterport3d":
                depth = depth / 4000.0
            elif self.dataset == "stanford2d3d":
                depth = np.where(depth == 65535, 0.0, depth / 512.0)
        return cv2.resize(depth, (self.pano_w, self.pano_h), interpolation=cv2.INTER_NEAREST)
