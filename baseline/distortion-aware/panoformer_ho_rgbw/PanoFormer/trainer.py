from __future__ import absolute_import, division, print_function

import csv
import os
import numpy as np
import time
import json
import tqdm
import sys
import random
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(base_dir)
import torch
import torch.optim as optim
from torch.cuda.amp import autocast, GradScaler
from PIL import Image
if not hasattr(Image, "ANTIALIAS"):
    Image.ANTIALIAS = getattr(Image, "Resampling", Image).LANCZOS
from tensorboardX import SummaryWriter
from torchvision import transforms

torch.manual_seed(100)
torch.cuda.manual_seed(100)
from metrics import (
    compute_depth_metrics,
    Evaluator,
    dataset_depth_range,
    dataset_valid_depth_range,
    default_align_config,
)
from metrics2 import AverageMeter, Result
from losses import BerhuLoss
import loss_gradient as loss_g
from network.binetwork.transmodel21 import Panoformer as transmodel2
import math


from PanoFormer.dataloads.holi_dataloader import HOLIDataset
import utils
import cv2


CSV_METRICS = [
    ("abs_", "err/abs_"),
    ("abs_rel", "err/abs_rel"),
    ("sq_rel", "err/sq_rel"),
    ("rms", "err/rms"),
    ("log_rms", "err/log_rms"),
    ("log10", "err/log10"),
    ("a1", "acc/a1"),
    ("a2", "acc/a2"),
    ("a3", "acc/a3"),
]


def metric_to_float(value):
    if hasattr(value, "avg"):
        value = value.avg
    if torch.is_tensor(value):
        return float(value.detach().cpu())
    return float(value)


def metric_row(metrics):
    return {name: metric_to_float(metrics[key]) for name, key in CSV_METRICS}


def gradient(x):
    gradient_model = loss_g.Gradient_Net()
    g_x, g_y = gradient_model(x)
    return g_x, g_y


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
    def __init__(
        self,
        root_dir,
        list_file,
        dataset,
        height=256,
        width=512,
        max_depth=None,
        is_training=False,
        color_augmentation=True,
        lr_flip_augmentation=True,
        yaw_rotation_augmentation=True,
    ):
        self.root_dir = root_dir
        self.pairs = _read_pano360d_pairs(list_file)
        self.dataset = dataset
        self.height = int(height)
        self.width = int(width)
        self.is_training = is_training
        self.color_augmentation = color_augmentation
        self.lr_flip_augmentation = lr_flip_augmentation
        self.yaw_rotation_augmentation = yaw_rotation_augmentation
        self.to_tensor = transforms.ToTensor()
        self.normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                             std=[0.229, 0.224, 0.225])
        self.color_jitter = transforms.ColorJitter(0.2, 0.2, 0.2, 0.05)
        self.min_depth_meters, self.max_depth_meters = dataset_valid_depth_range(dataset, max_depth=max_depth)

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

        if self.is_training and self.yaw_rotation_augmentation:
            roll_idx = random.randint(0, self.width - 1)
            rgb = np.roll(rgb, roll_idx, axis=1)
            depth = np.roll(depth, roll_idx, axis=1)
        if self.is_training and self.lr_flip_augmentation and random.random() > 0.5:
            rgb = cv2.flip(rgb, 1)
            depth = cv2.flip(depth, 1)
        if self.is_training and self.color_augmentation and random.random() > 0.5:
            rgb = np.asarray(self.color_jitter(Image.fromarray(rgb.astype(np.uint8))))

        rgb_tensor = self.to_tensor(rgb.copy())
        depth_tensor = self.to_tensor(depth.copy()).float()
        inputs = {
            "rgb": rgb_tensor,
            "normalized_rgb": self.normalize(rgb_tensor),
            "gt_depth": depth_tensor,
        }
        inputs["val_mask"] = (
            (inputs["gt_depth"] > self.min_depth_meters)
            & (inputs["gt_depth"] <= self.max_depth_meters)
            & ~torch.isnan(inputs["gt_depth"])
        )
        return inputs


def create_data_loaders(args):
    print("=> creating data loaders ...")
    if args.data == 'holicity' and not args.train_list and not args.val_list:
        rgb_path = os.path.join(args.data_path, 'pan512')
        gt_path = os.path.join(args.data_path, 'panorama-depth')

        train_rgb_dir = os.path.join(rgb_path, 'train')
        train_depth_dir = os.path.join(gt_path, 'train')
        val_rgb_dir = os.path.join(rgb_path, 'val')
        val_depth_dir = os.path.join(gt_path, 'val')
        sparsifier = None
        train_dataset = HOLIDataset(train_rgb_dir, train_depth_dir, type='train', modality='rgbd',
                                    sparsifier=sparsifier)
        val_dataset = HOLIDataset(val_rgb_dir, val_depth_dir, type='val', modality='rgbd', sparsifier=sparsifier)
        return train_dataset, val_dataset

    if not args.train_list or not args.val_list:
        raise ValueError("--train_list and --val_list are required for {} training.".format(args.data))

    train_dataset = Pano360DSplitDataset(
        args.data_path,
        args.train_list,
        args.data,
        height=args.height,
        width=args.width,
        max_depth=args.max_depth,
        is_training=True,
        color_augmentation=not args.disable_color_augmentation,
        lr_flip_augmentation=not args.disable_LR_filp_augmentation,
        yaw_rotation_augmentation=not args.disable_yaw_rotation_augmentation,
    )
    val_dataset = Pano360DSplitDataset(
        args.data_path,
        args.val_list,
        args.data,
        height=args.height,
        width=args.width,
        max_depth=args.max_depth,
        is_training=False,
    )
    return train_dataset, val_dataset


def create_weight(height=256, width=512, device=None):
    rows = torch.arange(int(height), dtype=torch.float32, device=device)
    lat = np.pi / 2 - (np.pi / int(height)) * rows
    weight = torch.cos(lat).view(1, 1, int(height), 1).repeat(1, 1, 1, int(width))
    return weight


class Trainer:
    def __init__(self, settings):

        self.settings = settings
        self.device = torch.device(
            "cuda:{}".format(self.settings.gpu_devices[0])
            if torch.cuda.is_available() and len(self.settings.gpu_devices)
            else "cpu"
        )
        self.gpu_devices = ','.join([str(id) for id in settings.gpu_devices])
        if "CUDA_VISIBLE_DEVICES" not in os.environ:
            os.environ["CUDA_VISIBLE_DEVICES"] = self.gpu_devices
        if self.settings.width != self.settings.height * 2:
            raise ValueError("distortion-aware expects equirectangular inputs with width = 2 * height.")
        if self.settings.height % 32 != 0:
            raise ValueError("distortion-aware input height must be divisible by 32.")

        self.log_path = os.path.join(self.settings.log_dir, self.settings.model_name)

        train_dataset, val_dataset = create_data_loaders(settings)  # TODO：改
        self.weight = create_weight(self.settings.height, self.settings.width, self.device)
        loader_kwargs = {
            "num_workers": self.settings.num_workers,
            "pin_memory": True,
        }
        if self.settings.num_workers > 0:
            loader_kwargs["prefetch_factor"] = 2
        self.train_loader = torch.utils.data.DataLoader(
            train_dataset, batch_size=self.settings.batch_size,
            shuffle=True,
            drop_last=True,
            sampler=None,
            **loader_kwargs
        )

        self.val_loader = torch.utils.data.DataLoader(
            val_dataset,
            batch_size=self.settings.batch_size,
            shuffle=False,
            drop_last=False,
            **loader_kwargs
        )


        num_train_samples = len(train_dataset)
        # self.num_total_steps = num_train_samples // self.settings.batch_size * self.settings.num_epochs

        # self.model = model()
        self.model = transmodel2(img_size=self.settings.height // 2)

        self.model.to(self.device)
        if self.device.type == "cuda" and len(self.settings.gpu_devices) > 1:
            self.model = torch.nn.DataParallel(self.model, device_ids=self.settings.gpu_devices)

        self.parameters_to_train = list(self.model.parameters())

        self.optimizer = optim.Adam(self.parameters_to_train, self.settings.learning_rate)
        self.use_amp = bool(getattr(self.settings, "amp", True)) and self.device.type == "cuda"
        self.scaler = GradScaler(enabled=self.use_amp)

        # TODO:与训练模型
        # if self.settings.load_weights_dir is not None:
        #     self.load_model()

        print("Training model named:\n ", self.settings.model_name)
        print("Models and tensorboard events files are saved to:\n", self.settings.log_dir)
        print("Training is using:\n ", self.device)
        print("DataParallel devices:\n ", self.settings.gpu_devices if len(self.settings.gpu_devices) > 1 else "disabled")
        print("AMP enabled:\n ", self.use_amp)
        micro_batch_size = int(getattr(self.settings, "micro_batch_size", 0) or self.settings.batch_size)
        print("Micro-batch size:\n ", min(micro_batch_size, self.settings.batch_size))

        self.compute_loss = BerhuLoss()
        eval_min_depth, eval_max_depth = dataset_depth_range(self.settings.data)
        median_align, align_mode, fit_min, fit_max = default_align_config(self.settings.data)
        self.evaluator = Evaluator(
            median_align=median_align,
            align_mode=align_mode,
            min_depth=eval_min_depth,
            max_depth=eval_max_depth,
            align_fit_min_depth=fit_min,
            align_fit_max_depth=fit_max,
        )

        self.writers = {}
        for mode in ["train", "val"]:
            self.writers[mode] = SummaryWriter(os.path.join(self.log_path, mode))

        self.save_settings()

        self.fieldnames = [name for name, _ in CSV_METRICS]
        self.legacy_fieldnames = ['mae', 'mre', 'rmse', 'delta1', 'delta2', 'delta3']
        self.output_directory = utils.get_output_directory(self.settings)
        if not os.path.exists(self.output_directory):
            os.makedirs(self.output_directory)
        self.train_csv = os.path.join(self.output_directory, 'train.csv')
        self.test_csv = os.path.join(self.output_directory, 'test.csv')
        self.test2_csv = os.path.join(self.output_directory, 'test2.csv')
        self.best_txt = os.path.join(self.output_directory, 'best.txt')
        resume = ''
        # create new csv files with only header
        if not resume:
            with open(self.train_csv, 'w') as csvfile:
                writer = csv.DictWriter(csvfile, fieldnames=self.fieldnames)
                writer.writeheader()
            with open(self.test_csv, 'w') as csvfile:
                writer = csv.DictWriter(csvfile, fieldnames=self.fieldnames)
                writer.writeheader()
            with open(self.test2_csv, 'w') as csvfile:
                writer = csv.DictWriter(csvfile, fieldnames=self.legacy_fieldnames)
                writer.writeheader()

    def train(self):
        """Run the entire training pipeline
        """
        self.epoch = 0
        self.step = 0
        self.start_time = time.time()
        # self.validate()
        for self.epoch in range(self.settings.epochs):
            self.train_one_epoch()
            self.validate()
            if (self.epoch + 1) % self.settings.save_frequency == 0:
                # self.save_model()
                model_to_save = self.model.module if isinstance(self.model, torch.nn.DataParallel) else self.model
                utils.save_checkpoint({
                    'args': self.settings,
                    'epoch': self.epoch,
                    'arch': self.settings.arch,
                    'model': model_to_save,
                    'optimizer': self.optimizer,
                }, self.epoch, self.output_directory, self.settings.save_frequency)  #

    def _batch_size_from_inputs(self, inputs):
        return inputs["normalized_rgb"].shape[0]

    def _slice_inputs(self, inputs, start, end, batch_size):
        sliced = {}
        for key, value in inputs.items():
            if torch.is_tensor(value) and value.shape[0] == batch_size:
                sliced[key] = value[start:end]
            elif isinstance(value, (list, tuple)) and len(value) == batch_size:
                sliced[key] = value[start:end]
            else:
                sliced[key] = value
        return sliced

    def _move_inputs_to_device(self, inputs):
        for key, value in inputs.items():
            if torch.is_tensor(value):
                inputs[key] = value.to(self.device)
        return inputs

    def _process_batch_chunks(self, inputs, backward=False):
        batch_size = self._batch_size_from_inputs(inputs)
        micro_batch_size = int(getattr(self.settings, "micro_batch_size", 0) or batch_size)
        micro_batch_size = max(1, min(micro_batch_size, batch_size))
        num_chunks = int(math.ceil(batch_size / float(micro_batch_size)))

        outputs_list = []
        loss_values = []
        for start in range(0, batch_size, micro_batch_size):
            end = min(start + micro_batch_size, batch_size)
            chunk_inputs = self._slice_inputs(inputs, start, end, batch_size)
            with autocast(enabled=self.use_amp):
                chunk_outputs, chunk_losses = self.process_batch(chunk_inputs)
            if backward:
                self.scaler.scale(chunk_losses["loss"] / num_chunks).backward()
            outputs_list.append(chunk_outputs.detach().float())
            loss_values.append(chunk_losses["loss"].detach())

        losses = {"loss": torch.stack(loss_values).mean()}
        outputs = torch.cat(outputs_list, dim=0)
        return outputs, losses

    def train_one_epoch(self):
        """Run a single epoch of training
        """
        self.model.train()

        pbar = tqdm.tqdm(self.train_loader)
        pbar.set_description("Training Epoch_{}".format(self.epoch))

        # print("=====================")
        for batch_idx, inputs in enumerate(pbar):

            self.optimizer.zero_grad(set_to_none=True)
            outputs, losses = self._process_batch_chunks(inputs, backward=True)
            self.scaler.step(self.optimizer)
            self.scaler.update()

            # log less frequently after the first 1000 steps to save time & disk space
            early_phase = batch_idx % self.settings.log_frequency == 0 and self.step < 1000
            late_phase = self.step % 1000 == 0
            if early_phase or late_phase:
                inputs = self._move_inputs_to_device(inputs)
                # pred_depth = outputs["pred_depth"].detach()
                # gt_depth = inputs["gt_depth"]
                mask = inputs["val_mask"]
                pred_depth = outputs.detach() * mask
                gt_depth = inputs["gt_depth"] * mask
                depth_errors = compute_depth_metrics(
                    gt_depth,
                    pred_depth,
                    mask,
                    median_align=self.evaluator.median_align,
                    align_mode=self.evaluator.align_mode,
                    min_depth=self.evaluator.min_depth,
                    max_depth=self.evaluator.max_depth,
                    align_fit_min_depth=self.evaluator.align_fit_min_depth,
                    align_fit_max_depth=self.evaluator.align_fit_max_depth,
                )
                for i, key in enumerate(self.evaluator.metrics.keys()):
                    losses[key] = np.array(depth_errors[i].detach().cpu())

                self.log("train", inputs, outputs, losses)

                write_to_file = True
                if write_to_file:
                    # print(1111111111111111111111111111)
                    with open(self.train_csv, 'a') as csvfile:
                        writer = csv.DictWriter(csvfile, fieldnames=self.fieldnames)
                        writer.writerow(metric_row(losses))

            self.step += 1

    def process_batch(self, inputs):
        inputs = self._move_inputs_to_device(inputs)

        losses = {}
        equi_inputs = inputs["normalized_rgb"]  # * inputs["val_mask"]
        if self.weight.shape[-2:] != equi_inputs.shape[-2:] or self.weight.device != equi_inputs.device:
            self.weight = create_weight(equi_inputs.shape[-2], equi_inputs.shape[-1], equi_inputs.device)
        tensor = self.weight.repeat(equi_inputs.shape[0], 1, 1, 1)
        if self.settings.arch == 'transmodel2':
            outputs = self.model(equi_inputs, tensor)
        else:
            outputs = self.model(equi_inputs, tensor)
        # if self.model.training:
        # tensor = torch.cat((  tensor,  tensor), 0)
        # tensor = tensor.cuda()
        # weight = tensor
        # outputs = self.model(equi_inputs)

        gt = inputs["gt_depth"] * inputs["val_mask"]
        pred = outputs * inputs["val_mask"]
        outputs = outputs * inputs["val_mask"]

        G_x, G_y = gradient(gt.float())
        p_x, p_y = gradient(pred)
        losses["loss"] = self.compute_loss(inputs["gt_depth"].float
                                           () * inputs["val_mask"], outputs) + \
                         self.compute_loss(G_x, p_x) + \
                         self.compute_loss(G_y, p_y)

        # outputs["pred_depth"] = pred[inputs["val_mask"]]

        return outputs, losses

    def validate(self):
        """Validate the model on the validation set
        """
        self.model.eval()

        self.evaluator.reset_eval_metrics()

        average_meter = AverageMeter()
        pbar = tqdm.tqdm(self.val_loader)
        pbar.set_description("Validating Epoch_{}".format(self.epoch))

        with torch.no_grad():
            for batch_idx, inputs in enumerate(pbar):
                outputs, losses = self._process_batch_chunks(inputs, backward=False)
                inputs = self._move_inputs_to_device(inputs)
                pred_depth = outputs.detach() * inputs["val_mask"]
                gt_depth = inputs["gt_depth"] * inputs["val_mask"]
                #me2
                self.result = Result(max_depth=self.evaluator.max_depth)
                self.result.evaluate(pred_depth.clone(), gt_depth.clone())
                average_meter.update(self.result, 1, 0, 256)
                #me1
                self.evaluator.compute_eval_metrics(gt_depth, pred_depth, inputs["val_mask"])

                skip = 1
                if batch_idx == 0:
                    img_merge = utils.merge_into_row(inputs['rgb'], inputs["gt_depth"], pred_depth)
                elif (batch_idx < 8 * skip) and (batch_idx % skip == 0):
                    row = utils.merge_into_row(inputs['rgb'], inputs["gt_depth"], pred_depth)
                    img_merge = utils.add_row(img_merge, row)
                elif batch_idx == 8 * skip:
                    filename = self.output_directory + '/comparisons_' + str(batch_idx) + '.png'
                    utils.save_image(img_merge, filename)
            self.avg = average_meter.average()
        self.evaluator.print()
        for i, key in enumerate(self.evaluator.metrics.keys()):
            losses[key] = np.array(self.evaluator.metrics[key].avg.cpu())
        self.log("val", inputs, outputs, losses)

        write_to_file = True
        if write_to_file:
            with open(self.test_csv, 'a') as csvfile:
                writer = csv.DictWriter(csvfile, fieldnames=self.fieldnames)
                writer.writerow(metric_row(losses))
            with open(self.test2_csv, 'a') as csvfile:
                writer = csv.DictWriter(csvfile, fieldnames=self.legacy_fieldnames)
                writer.writerow({'mae': self.avg.mae,
                                 'mre': self.avg.mre,
                                 'rmse': self.avg.rmse,
                                 'delta1': self.avg.delta1,
                                 'delta2': self.avg.delta2,
                                 'delta3': self.avg.delta3

                                 })
        del inputs, outputs, losses

    def log(self, mode, inputs, outputs, losses):
        """Write an event to the tensorboard events file
        """
        outputs = outputs * inputs["val_mask"]
        inputs["gt_depth"] = inputs["gt_depth"] * inputs["val_mask"]
        writer = self.writers[mode]
        for l, v in losses.items():
            writer.add_scalar("{}".format(l), v, self.step)

        batch_size = inputs["rgb"].shape[0]
        for j in range(min(4, batch_size)):  # write a maxmimum of four images
            a = inputs["rgb"][j].data
            writer.add_image("rgb/{}".format(j), inputs["rgb"][j].data, self.step)
            # writer.add_image("cube_rgb/{}".format(j), inputs["cube_rgb"][j].data, self.step)
            writer.add_image("gt_depth/{}".format(j),
                             inputs["gt_depth"][j].data / inputs["gt_depth"][j].data.max(), self.step)
            writer.add_image("pred_depth/{}".format(j),
                             outputs[j].data / outputs[j].data.max(), self.step)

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
