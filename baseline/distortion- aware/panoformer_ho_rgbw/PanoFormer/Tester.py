from __future__ import absolute_import, division, print_function

import csv
import os
import sys

import numpy as np
import time
import tqdm

import torch

from PanoFormer import utils
from utils import *
torch.manual_seed(100)
torch.cuda.manual_seed(100)
from PIL import Image
from torchvision import transforms
from metrics import compute_depth_metrics, Evaluator
from metrics2 import Result, AverageMeter
from losses import BerhuLoss
import loss_gradient as loss_g

from PanoFormer.dataloads.holi_dataloader2 import HOLIDataset2
from utils import *
import cv2
from utils import coords2uv, uv2xyz

PANO360D_BASELINE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if PANO360D_BASELINE_DIR not in sys.path:
    sys.path.insert(0, PANO360D_BASELINE_DIR)
from pano360d_eval import (
    dataset_depth_range,
    dataset_valid_depth_range,
    default_result_dir,
    sample_id_from_path,
    save_prediction_batch,
)

def gradient(x):
    gradient_model = loss_g.Gradient_Net()
    g_x, g_y = gradient_model(x)
    return g_x, g_y


def create_data_loaders(args):
    # Data loading code
    print("=> creating data loaders ...")

    if args.list_path:
        val_dataset = Pano360DSplitDataset(args.data_path, args.list_path, args.data,
                                           args.height, args.width, args.max_depth)
        return None, val_dataset

    if args.data != 'holicity':
        raise ValueError("--list_path is required when evaluating non-Holicity datasets.")

    rgb_path = '/workspace/datasets/holicity/pan512'
    gt_path = '/workspace/datasets/holicity/panorama-depth'

    train_rgb_dir = os.path.join(rgb_path, 'train')
    train_depth_dir = os.path.join(gt_path, 'train')

    val_rgb_dir = os.path.join(rgb_path, 'val')
    val_depth_dir = os.path.join(gt_path, 'val')
    sparsifier = None
    if args.arch != 'transmodel2':
        raise ValueError("Only transmodel2 is kept in this cleaned project.")

    val_dataset = HOLIDataset2(val_rgb_dir, val_depth_dir, type='val', modality='rgbd', sparsifier=sparsifier)
    train_dataset = None
    return train_dataset, val_dataset


def create_weight(height=256, width=512):
    h, w = int(height), int(width)
    late = np.pi / 2
    tensor = torch.zeros(h, w)
    tensor = tensor.cuda()
    tensor1 = torch.zeros(h, w)
    tensor1 = tensor1.cuda()
    for row in range(h):
        for j in range(w):
            per = np.pi / h
            lat = late - (np.pi / h) * row
            weight = np.cos(lat)
            tensor[row, j] = weight
            tensor1[row, j] = 1 - weight
    tensor = tensor.cuda()
    tensor1 = tensor1.cuda()
    tensor = torch.unsqueeze(tensor, 0)
    tensor = torch.unsqueeze(tensor, 0)

    return tensor


def dataset_max_depth(dataset, override=None):
    _, max_depth = dataset_valid_depth_range(dataset, max_depth=override)
    return max_depth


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


class Pano360DSplitDataset(torch.utils.data.Dataset):
    def __init__(self, root_dir, list_file, dataset, height=256, width=512, max_depth=None):
        self.root_dir = root_dir
        self.pairs = _read_pano360d_pairs(list_file)
        self.dataset = dataset
        self.height = int(height)
        self.width = int(width)
        self.to_tensor = transforms.ToTensor()
        self.normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                             std=[0.229, 0.224, 0.225])
        self.min_depth_meters = 0.1
        self.max_depth_meters = dataset_max_depth(dataset, max_depth)

    def __len__(self):
        return len(self.pairs)

    def _read_depth(self, path):
        if self.dataset == "holicity":
            depth = _load_holicity_depth(path)
        else:
            depth = cv2.imread(path, cv2.IMREAD_ANYDEPTH)
            if depth is None:
                raise FileNotFoundError("Could not read depth: {}".format(path))
            depth = depth.astype(np.float32)
            if self.dataset == "matterport3d":
                depth = depth / 4000.0
            elif self.dataset == "stanford2d3d":
                depth = np.where(depth == 65535, 0.0, depth / 512.0)
        return cv2.resize(depth, (self.width, self.height), interpolation=cv2.INTER_NEAREST)

    def __getitem__(self, idx):
        rgb_rel, depth_rel = self.pairs[idx]
        rgb_path = os.path.join(self.root_dir, rgb_rel)
        depth_path = os.path.join(self.root_dir, depth_rel)

        image = Image.open(rgb_path).convert("RGB")
        rgb = np.asarray(image)
        rgb = cv2.resize(rgb, (self.width, self.height), interpolation=cv2.INTER_CUBIC)
        depth = self._read_depth(depth_path)

        rgb_tensor = self.to_tensor(rgb.copy())
        depth_tensor = self.to_tensor(depth.copy()).float()

        inputs = {
            "rgb": rgb_tensor,
            "normalized_rgb": self.normalize(rgb_tensor),
            "gt_depth": depth_tensor,
            "sample_id": sample_id_from_path(rgb_rel, idx),
        }
        inputs["val_mask"] = (
            (inputs["gt_depth"] > self.min_depth_meters)
            & (inputs["gt_depth"] <= self.max_depth_meters)
            & ~torch.isnan(inputs["gt_depth"])
        )
        return inputs


class Tester:
    def __init__(self, settings):

        self.settings = settings
        self.device = torch.device("cuda" if len(self.settings.gpu_devices) else "cpu")
        self.gpu_devices = ','.join([str(id) for id in settings.gpu_devices])
        os.environ["CUDA_VISIBLE_DEVICES"] = self.gpu_devices

        self.log_path = os.path.join(self.settings.log_dir, self.settings.model_name)

        self.compute_loss = BerhuLoss()
        self.max_depth_meters = dataset_max_depth(self.settings.data, self.settings.max_depth)
        eval_min_depth, eval_max_depth = dataset_depth_range(self.settings.data)
        self.evaluator = Evaluator(min_depth=eval_min_depth, max_depth=eval_max_depth)
        self.weight = create_weight(self.settings.height, self.settings.width)

    def test(self):
        if self.settings.evaluate:
            assert os.path.isfile(self.settings.evaluate), \
                "=> no best model found at '{}'".format(self.settings.evaluate)
            print("=> loading best model '{}'".format(self.settings.evaluate))

            checkpoint = torch.load(self.settings.evaluate)
            args = checkpoint['args']
            args.gpu_devices = [0]
            checkpoint['gpu_devices'] = [0]
            start_epoch = checkpoint['epoch'] + 1
            self.model = checkpoint['model']

            # cal_params_flops(self.model, 256)
            # self.model = checkpoint['model'].module


            self.output_directory = default_result_dir(
                "distortion-aware",
                self.settings.data,
                __file__,
                self.settings.result_root,
            )
            _, val_dataset = create_data_loaders(self.settings)
            self.val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=self.settings.batch_size, num_workers=self.settings.num_workers,
                                                     prefetch_factor=2, shuffle=False, pin_memory=True,
                                                     drop_last=False)
            # if self.settings.data == 'holicity':
            #     self.fieldnames = ['mse', 'rmse', 'mre', 'lg10',  'mae', 'delta1', 'delta2', 'delta3', 'gpu_time',
            #                    'data_time']
            # else:
            self.fieldnames = ['mae', 'mre', 'rmse', 'delta1', 'delta2', 'delta3'

                               ]
            self.test_csv = os.path.join(self.output_directory, 'test.csv')
            self.pred_directory = os.path.join(self.output_directory, "preds") if self.settings.save_preds else None
            self.validate()
            return


    def process_batch(self, inputs):
        for key, ipt in inputs.items():
            if key == "sample_id":
                continue
            # if key not in ["rgb"]:
            inputs[key] = ipt.to(self.device)

        losses = {}
        equi_inputs = inputs["normalized_rgb"]  # * inputs["val_mask"]

        tensor = self.weight.repeat(equi_inputs.shape[0], 1, 1, 1)

        if self.settings.input == 'rgb':
            outputs = self.model(equi_inputs)
        else:
            outputs = self.model(equi_inputs, tensor)

        gt = inputs["gt_depth"] * inputs["val_mask"]
        pred = outputs * inputs["val_mask"]

        op = outputs
        outputs = outputs * inputs["val_mask"]


        G_x, G_y = gradient(gt.float())
        p_x, p_y = gradient(pred)
        # dmap = get_dmap(self.settings.batch_size)
        losses["loss"] = self.compute_loss(inputs["gt_depth"].float
                                           () * inputs["val_mask"], outputs) + \
                         self.compute_loss(G_x, p_x) + \
                         self.compute_loss(G_y, p_y)

        # outputs["pred_depth"] = pred[inputs["val_mask"]]

        return op, losses

    # return outputs, losses

    def validate(self):
        """Validate the model on the validation set
        """
        # self.model.eval()

        self.evaluator.reset_eval_metrics()
        average_meter = AverageMeter()
        pbar = tqdm.tqdm(self.val_loader)
        # pbar.set_description("Validating Epoch_{}".format(self.epoch))
        end = time.time()
        t_all = []
        with torch.no_grad():
            for batch_idx, inputs in enumerate(pbar):
                end1 = time.time()
                data_time = time.time() - end
                outputs, losses = self.process_batch(inputs)
                end2 = time.time()
                t_all.append(end2 - end1)
                # print(torch.max(outputs).item())

                if self.pred_directory is not None:
                    sample_ids = inputs.get("sample_id")
                    if sample_ids is None:
                        sample_ids = [f"{batch_idx * self.settings.batch_size + i:06d}"
                                      for i in range(outputs.shape[0])]
                    save_prediction_batch(outputs.detach(), self.pred_directory, sample_ids)
                pred_depth = outputs.detach() * inputs["val_mask"]
                gt_depth = inputs["gt_depth"] * inputs["val_mask"]
                # mask = inputs["val_mask"]
                gpu_time = time.time() - end
                # print(batch_idx)
                # print(gpu_time)
                self.result = Result(max_depth=self.max_depth_meters)
                self.result.evaluate(pred_depth, gt_depth)
                average_meter.update(self.result, 1, 0, 256)
                self.evaluator.compute_eval_metrics(gt_depth, pred_depth)

                # bs, _, h, w = inputs["rgb"].shape
                # coords = np.stack(np.meshgrid(range(w), range(h)), -1)
                # coords = np.reshape(coords, [-1, 2])
                # coords += 1
                # uv = coords2uv(coords, w, h)
                # xyz = uv2xyz(uv)
                # xyz = torch.from_numpy(xyz).to(inputs["rgb"].device)
                # xyz = xyz.unsqueeze(0).repeat(bs, 1, 1)
                # gtxyz = xyz * inputs["gt_depth"].reshape(bs, w * h, 1)
                # predxyz = xyz * outputs.reshape(bs, w * h, 1)
                # gtxyz = gtxyz.detach().cpu().numpy()
                # gtxyz_np = gtxyz[0, ...]
                # predxyz = predxyz.detach().cpu().numpy()
                # plt.imshow(gtxyz)
                # plt.show()




                #可视化
                skip = 1
                # img_merge = None
                if batch_idx == 0:
                    img_merge = utils.merge_into_row(inputs['rgb'], inputs["gt_depth"], outputs)
                elif (batch_idx < 8 * skip) and (batch_idx % skip == 0):
                    row = utils.merge_into_row(inputs['rgb'], inputs["gt_depth"], outputs)
                    img_merge = utils.add_row(img_merge, row)
                elif batch_idx == 8 * skip:
                    filename = self.output_directory + '/comparisons_' + str(batch_idx) + '.png'
                    utils.save_image(img_merge, filename)
            self.avg = average_meter.average()
        print('平均推理时间:', np.mean(t_all))
        print('平均推理帧率:', 1 / np.mean(t_all))
        # gpu_time = time.time() - end
        # print(gpu_time)

        self.evaluator.print(self.output_directory)
        print("Saved result to:", os.path.join(self.output_directory, "result.txt"))
        if self.pred_directory is not None:
            print("Saved predictions to:", self.pred_directory)

        for i, key in enumerate(self.evaluator.metrics.keys()):
            losses[key] = np.array(self.evaluator.metrics[key].avg.cpu())

        write_to_file = True
        if write_to_file:
            # print(1111111111111111111111111111)
            with open(self.test_csv, 'a') as csvfile:
                writer = csv.DictWriter(csvfile, fieldnames=self.fieldnames)
                # writer.writerow({'mae': losses["err/mae"],
                #                  'mre': losses["err/mre"],
                #                  'rmse': losses["err/rms"],
                #                  'delta1': losses["acc/a1"],
                #                  'delta2': losses["acc/a2"],
                #                  'delta3': losses["acc/a3"]})
                # writer.writerow({'mse': self.avg.mse,
                #                  'rmse': self.avg.rmse,
                #                  'absrel': self.avg.mre,
                #                  'lg10': self.avg.lg10,
                #                  'mae': self.avg.mae,
                #                  'delta1': self.avg.delta1,
                #                  'delta2': self.avg.delta2,
                #                  'delta3': self.avg.delta3,
                #                  'data_time': self.avg.data_time,
                #                  'gpu_time': self.avg.gpu_time
                #                  })
                writer.writerow({'mae': self.avg.mae,
                                 'mre': self.avg.mre,
                                 'rmse': self.avg.rmse,
                                 'delta1': self.avg.delta1,
                                 'delta2': self.avg.delta2,
                                 'delta3': self.avg.delta3
                                 # 'data_time': self.avg.data_time,
                                 # 'gpu_time': self.avg.gpu_time
                                 })

        del inputs, outputs, losses

    def log(self, mode, inputs, outputs, losses):
        """Write an event to the tensorboard events file
        """
        outputs["pred_depth"] = outputs["pred_depth"] * inputs["val_mask"]
        inputs["gt_depth"] = inputs["gt_depth"] * inputs["val_mask"]
        writer = self.writers[mode]
        for l, v in losses.items():
            writer.add_scalar("{}".format(l), v, self.step)

        for j in range(min(4, self.settings.batch_size)):  # write a maxmimum of four images
            a = inputs["rgb"][j].data
            writer.add_image("rgb/{}".format(j), inputs["rgb"][j].data, self.step)
            # writer.add_image("cube_rgb/{}".format(j), inputs["cube_rgb"][j].data, self.step)
            writer.add_image("gt_depth/{}".format(j),
                             inputs["gt_depth"][j].data / inputs["gt_depth"][j].data.max(), self.step)
            writer.add_image("pred_depth/{}".format(j),
                             outputs["pred_depth"][j].data / outputs["pred_depth"][j].data.max(), self.step)

    def save_settings(self):
        """Save settings to disk so we know what we ran this experiment with
        """
        models_dir = os.path.join(self.log_path, "models")
        if not os.path.exists(models_dir):
            os.makedirs(models_dir)
        to_save = self.settings.__dict__.copy()

        with open(os.path.join(models_dir, 'settings.json'), 'w') as f:
            json.dump(to_save, f, indent=2)

    def save_model(self):
        """Save model weights to disk
        """
        save_folder = os.path.join(self.output_directory, "models", "weights_{}".format(self.epoch))
        # save_folder = os.path.join(self.log_path, "models", "weights_{}".format(self.epoch))
        if not os.path.exists(save_folder):
            os.makedirs(save_folder)

        save_path = os.path.join(save_folder, "{}.pth".format("model"))
        to_save = self.model.state_dict()
        torch.save(to_save, save_path)

        save_path = os.path.join(save_folder, "{}.pth".format("adam"))
        torch.save(self.optimizer.state_dict(), save_path)

    def load_model(self):
        """Load model from disk
        """
        self.settings.load_weights_dir = os.path.expanduser(self.settings.load_weights_dir)

        assert os.path.isdir(self.settings.load_weights_dir), \
            "Cannot find folder {}".format(self.settings.load_weights_dir)
        print("loading model from folder {}".format(self.settings.load_weights_dir))

        path = os.path.join(self.settings.load_weights_dir, "{}.pth".format("model"))
        model_dict = self.model.state_dict()
        pretrained_dict = torch.load(path)
        pretrained_dict.pop('input_proj.proj.0.weight')  # gai
        pretrained_dict = {k: v for k, v in pretrained_dict.items() if k in model_dict}
        model_dict.update(pretrained_dict)
        self.model.load_state_dict(model_dict, strict=False)

        # loading adam state
        optimizer_load_path = os.path.join(self.settings.load_weights_dir, "adam.pth")
        if os.path.isfile(optimizer_load_path):
            print("Loading Adam weights")
            optimizer_dict = torch.load(optimizer_load_path)
            # self.optimizer.load_state_dict(optimizer_dict)
            # optimizer_dict['state'].pop(0)
        else:
            print("Cannot find Adam weights so Adam is randomly initialized")
