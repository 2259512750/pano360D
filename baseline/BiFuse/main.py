from __future__ import print_function
import os
import cv2
import tqdm
import json
import argparse
import numpy as np
from PIL import Image
from imageio import imwrite
import torch
from torch.utils import data
from torch.utils.data import DataLoader
from torchvision import transforms
import Utils

parser = argparse.ArgumentParser(description='BiFuse script for 360 depth prediction!',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
parser.add_argument('--path', default='./My_Test_Data', type=str, help='Path of source images')
parser.add_argument('--dataset', default='folder',
                    choices=['folder', 'matterport3d', 'stanford2d3d', 'holicity'],
                    help='Use folder mode or a pano360D RGB/depth split.')
parser.add_argument('--data_path', default='/workspace/datasets/Matterport3D_panorama',
                    type=str, help='Dataset root for pano360D split mode.')
parser.add_argument('--list_path', default=None, type=str,
                    help='pano360D split txt. Each line must start with RGB path.')
parser.add_argument('--checkpoint_dir', default='./save', type=str,
                    help='Directory containing BiFuse .pkl checkpoints.')
parser.add_argument('--output_dir', default='My_Test_Result', type=str,
                    help='Directory for saved predictions.')
parser.add_argument('--max_depth', default=None, type=float,
                    help='Depth cap in meters. Defaults to Matterport3D=10m, Stanford2D3D=8m, Holicity=80m.')
parser.add_argument('--nocrop', action='store_true', help='Disable cropping')
args = parser.parse_args()


def dataset_max_depth(dataset):
    return {'matterport3d': 10.0, 'stanford2d3d': 8.0, 'holicity': 80.0}.get(dataset, 10.0)


def safe_stem(path):
    stem = os.path.splitext(path)[0]
    return stem.replace(os.sep, "__").replace("/", "__")


def read_pano360d_rgb_list(root, list_path):
    samples = []
    with open(list_path, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 1:
                samples.append((os.path.join(root, parts[0]), safe_stem(parts[0])))
    return samples


class MyData(data.Dataset):
    def __init__(self, root, dataset='folder', list_path=None):
        if dataset == 'folder':
            imgs = os.listdir(root)
            self.imgs = [os.path.join(root, k) for k in imgs]
            self.names = [os.path.splitext(k)[0] for k in imgs]
        else:
            assert list_path is not None, '--list_path is required for pano360D split mode'
            samples = read_pano360d_rgb_list(root, list_path)
            self.imgs = [path for path, _ in samples]
            self.names = [name for _, name in samples]
        self.transforms = transforms.Compose([
            transforms.ToTensor()
            ])

    def __getitem__(self, index):
        img_path = self.imgs[index]
        rgb_img = Image.open(img_path).convert("RGB")
        rgb_img = np.array(rgb_img, np.float32) / 255
        rgb_img = cv2.resize(rgb_img, (1024, 512), interpolation=cv2.INTER_AREA)
        data = self.transforms(rgb_img)

        return {'rgb': data, 'name': self.names[index]}

    def __len__(self):
        return len(self.imgs)

def Run(loader, model, crop, max_depth):
    model = model.eval()
    pbar = tqdm.tqdm(loader)
    pbar.set_description('Validation process')
    os.makedirs(args.output_dir, exist_ok=True)
    count = 0

    with torch.no_grad():
        for it, data in enumerate(pbar):
            if isinstance(data, dict):
                inputs = data['rgb'].cuda()
                names = data['name']
            else:
                inputs = data.cuda()
                names = None
            raw_pred_var, pred_cube_var, refine = model(inputs)
            ### Convert to Numpy and Normalize to 0~1 ###
            dep_np = torch.clamp(refine, 0, max_depth).data.cpu().numpy()
            d_tmp = dep_np.copy()
            dep_np = dep_np / max_depth
            rgb_np = inputs.permute(0,2,3,1).detach().cpu().numpy()

            for i in range(dep_np.shape[0]):
                cat_rgb = rgb_np[i]
                cat_dep = dep_np[i, 0][..., None]
                cat_dep = np.repeat(cat_dep, 3, axis=2)
                white = np.ones((5, 1024, 3))
                ### Crop area is 68 to up and down ### 
                area = 68 if crop else 0
                upper = area
                lower = 512 - area

                big = np.concatenate([cat_rgb[upper:lower], white, cat_dep[upper:lower]], axis=0)
                only_dep = cat_dep[upper:lower]
                stem = names[i] if names is not None else '%.3d' % count
                imwrite(os.path.join(args.output_dir, 'Combine_{}.jpg'.format(stem)), (big*255).astype(np.uint8))
                imwrite(os.path.join(args.output_dir, 'Depth_{}.jpg'.format(stem)), (only_dep*255).astype(np.uint8))
                d = {
                            'RGB': cat_rgb,
                            'depth': d_tmp[i, 0, ...]
                        }
                np.save(os.path.join(args.output_dir, 'Data_{}.npy'.format(stem)), d)

                count += 1

def main():
    root = args.path if args.dataset == 'folder' else args.data_path
    max_depth = args.max_depth if args.max_depth is not None else dataset_max_depth(args.dataset)
    test_img = MyData(root, dataset=args.dataset, list_path=args.list_path)
    print('Test Data Num:', len(test_img))
    dataset_val = DataLoader(
            test_img,
            batch_size=1,
            num_workers=2,
            drop_last=False,
            pin_memory=True,
            shuffle=False
            )

    saver = Utils.ModelSaver(args.checkpoint_dir)
    from models.FCRN import MyModel as ResNet
    model = ResNet(
    		layers=50,
    		decoder="upproj",
    		output_size=None,
    		in_channels=3,
    		pretrained=True
    		).cuda()

    saver.LoadLatestModel(model, None)
    Run(dataset_val, model, not args.nocrop, max_depth)

if __name__ == '__main__':
    main()
