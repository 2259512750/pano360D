from __future__ import absolute_import, division, print_function
import os

import numpy as np
import time
import json
import tqdm

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torch.backends.cudnn as cudnn
from torch.cuda.amp import autocast, GradScaler
from PIL import Image
if not hasattr(Image, "ANTIALIAS"):
    Image.ANTIALIAS = getattr(Image, "Resampling", Image).LANCZOS
from tensorboardX import SummaryWriter
torch.manual_seed(100)
torch.cuda.manual_seed(100)
from metrics import compute_depth_metrics, Evaluator, dataset_depth_range, dataset_valid_depth_range, default_align_config
from losses import BerhuLoss
import loss_gradient as loss_g
from network.model import Panoformer as PanoBiT
from stanford2d3d import Stanford2D3D
from matterport3d import Matterport3D
from holicity import Holicity


def gradient(x):
    gradient_model = loss_g.Gradient_Net()
    g_x, g_y = gradient_model(x)
    return g_x, g_y


def nan_to_num_compat(tensor, nan=0.0, posinf=0.0, neginf=0.0):
    if hasattr(torch, "nan_to_num"):
        return torch.nan_to_num(tensor, nan=nan, posinf=posinf, neginf=neginf)
    finite = torch.isfinite(tensor)
    pos = tensor == float("inf")
    neg = tensor == float("-inf")
    out = torch.where(finite, tensor, tensor.new_full((), nan))
    out = torch.where(pos, tensor.new_full((), posinf), out)
    out = torch.where(neg, tensor.new_full((), neginf), out)
    return out


class Trainer:
    def __init__(self, settings):
        self.settings = settings
        cuda_available = torch.cuda.is_available()
        if cuda_available:
            if self.settings.gpu_devices is None:
                self.device_ids = list(range(torch.cuda.device_count()))
            else:
                self.device_ids = [int(device_id) for device_id in self.settings.gpu_devices]
            self.device = torch.device("cuda:{}".format(self.device_ids[0]))
        else:
            self.device_ids = []
            self.device = torch.device("cpu")

        self.log_path = os.path.join(self.settings.log_dir, self.settings.model_name)

        datasets_dict = {
            "matterport3d": Matterport3D,
            "stanford2d3d": Stanford2D3D,
            "holicity": Holicity,
        }
        dataset = datasets_dict[self.settings.dataset]
        self.min_depth, self.max_depth = dataset_valid_depth_range(
            self.settings.dataset,
            self.settings.min_depth,
            self.settings.max_depth,
        )
        self.eval_min_depth, self.eval_max_depth = dataset_depth_range(self.settings.dataset)

        train_dataset = dataset(self.settings.data_path, self.settings.train_list, self.settings.height, self.settings.width, self.settings.disable_color_augmentation, self.settings.disable_LR_filp_augmentation,
                                     self.settings.disable_yaw_rotation_augmentation, is_training=True,
                                     min_depth=self.min_depth, max_depth=self.max_depth)

        self.train_loader = DataLoader(train_dataset, self.settings.batch_size, True,
                                       num_workers=self.settings.num_workers, pin_memory=True, drop_last=True)
        num_train_samples = len(train_dataset)
        self.num_total_steps = num_train_samples // self.settings.batch_size * self.settings.num_epochs
        val_dataset = dataset(self.settings.data_path, self.settings.val_list, self.settings.height, self.settings.width, self.settings.disable_color_augmentation, self.settings.disable_LR_filp_augmentation,
                                    self.settings.disable_yaw_rotation_augmentation, is_training=False,
                                    min_depth=self.min_depth, max_depth=self.max_depth)
        self.val_loader = DataLoader(val_dataset, self.settings.batch_size, False,
                                     num_workers=self.settings.num_workers, pin_memory=True, drop_last=False)
                                     
        if self.settings.width != self.settings.height * 2:
            raise ValueError("PanoFormer expects equirectangular inputs with width = 2 * height.")
        if self.settings.height % 32 != 0 or self.settings.width % 32 != 0:
            raise ValueError("PanoFormer input height/width must be divisible by 32.")

        self.use_amp = bool(getattr(self.settings, "amp", True)) and self.device.type == "cuda"
        self.model = PanoBiT(
            img_size=self.settings.height // 2,
            use_checkpoint=bool(getattr(self.settings, "use_checkpoint", True)),
            checkpoint_amp=self.use_amp,
        )

        self.model.to(self.device)
        if len(self.device_ids) > 1:
            self.model = nn.DataParallel(
                self.model,
                device_ids=self.device_ids,
                output_device=self.device_ids[0],
            )
        self.parameters_to_train = list(self.model.parameters())

        self.optimizer = optim.Adam(self.parameters_to_train, self.settings.learning_rate)
        self.scaler = GradScaler(enabled=self.use_amp)
        self.grad_accum_steps = max(1, int(getattr(self.settings, "grad_accum_steps", 1)))
        self.best_metric = getattr(self.settings, "best_metric", "err/rms")
        self.best_score = float("inf")

        if self.settings.load_weights_dir not in (None, "", "none", "None"):
            self.load_model()

        print("Training model named:\n ", self.settings.model_name)
        print("Models and tensorboard events files are saved to:\n", self.settings.log_dir)
        print("Training is using:\n ", self.device)
        print("DataParallel devices:\n ", self.device_ids if len(self.device_ids) > 1 else "disabled")
        print("AMP enabled:\n ", self.use_amp)
        print("Gradient checkpointing enabled:\n ", bool(getattr(self.settings, "use_checkpoint", True)))
        print("Gradient accumulation steps:\n ", self.grad_accum_steps)
        print("Best checkpoint metric:\n ", self.best_metric)

        self.compute_loss = BerhuLoss()
        median_align, align_mode, fit_min, fit_max = default_align_config(
            self.settings.dataset,
            self.settings.align_mode,
            enabled=not self.settings.no_align,
        )
        self.evaluator = Evaluator(
            median_align=median_align,
            align_mode=align_mode,
            min_depth=self.eval_min_depth,
            max_depth=self.eval_max_depth,
            align_fit_min_depth=fit_min,
            align_fit_max_depth=fit_max,
        )

        self.writers = {}
        for mode in ["train", "val"]:
            self.writers[mode] = SummaryWriter(os.path.join(self.log_path, mode))

        self.save_settings()

    def train(self):
        """Run the entire training pipeline
        """
        self.epoch = 0
        self.step = 0
        self.start_time = time.time()
        for self.epoch in range(self.settings.num_epochs):
            self.train_one_epoch()
            val_score = self.validate()
            if val_score is not None and val_score < self.best_score:
                self.best_score = val_score
                self.save_model(folder_name="best")
                print("Saved new best checkpoint at epoch {} with {}={:.5f}".format(
                    self.epoch, self.best_metric, self.best_score
                ))
            if (self.epoch + 1) % self.settings.save_frequency == 0:
                self.save_model()

    def train_one_epoch(self):
        """Run a single epoch of training
        """
        self.model.train()

        pbar = tqdm.tqdm(self.train_loader)
        pbar.set_description("Training Epoch_{}".format(self.epoch))

        self.optimizer.zero_grad()
        for batch_idx, inputs in enumerate(pbar):

            with autocast(enabled=self.use_amp):
                outputs, losses = self.process_batch(inputs)

            if not torch.isfinite(losses["loss"]).all():
                print("Skip non-finite loss at epoch {} batch {}".format(self.epoch, batch_idx))
                self.optimizer.zero_grad()
                continue

            loss = losses["loss"] / self.grad_accum_steps
            self.scaler.scale(loss).backward()
            should_step = (
                (batch_idx + 1) % self.grad_accum_steps == 0
                or (batch_idx + 1) == len(self.train_loader)
            )
            if should_step:
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad()

            # log less frequently after the first 1000 steps to save time & disk space
            early_phase = batch_idx % self.settings.log_frequency == 0 and self.step < 1000
            late_phase = self.step % 1000 == 0

            if early_phase or late_phase:

                pred_depth = outputs["pred_depth"].detach().float()
                gt_depth = inputs["gt_depth"].float()
                mask = inputs["val_mask"]
                
                pred_depth = pred_depth * mask
                gt_depth = gt_depth * mask
                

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
                    if torch.isfinite(depth_errors[i]).all():
                        losses[key] = np.array(depth_errors[i].cpu())

                self.log("train", inputs, outputs, losses)

            self.step += 1

    def process_batch(self, inputs):
        for key, ipt in inputs.items():
            if key not in ["rgb"]:
                inputs[key] = ipt.to(self.device)

        losses = {}
        #print(inputs["val_mask"].size())

        equi_inputs = inputs["normalized_rgb"]# * inputs["val_mask"]

        # cube_inputs = inputs["normalized_cube_rgb"]

        outputs = self.model(equi_inputs)
        outputs["pred_depth"] = nan_to_num_compat(
            outputs["pred_depth"],
            nan=0.0,
            posinf=self.max_depth,
            neginf=0.0,
        )

        gt = inputs["gt_depth"] * inputs["val_mask"]
        pred = outputs["pred_depth"] * inputs["val_mask"]
        outputs["pred_depth"] = outputs["pred_depth"] * inputs["val_mask"]

        G_x, G_y = gradient(gt.float())
        p_x, p_y = gradient(pred)
        #dmap = get_dmap(self.settings.batch_size)
        mask = inputs["val_mask"]
        losses["loss"] = self.compute_loss(inputs["gt_depth"], outputs["pred_depth"], mask) +\
                         self.compute_loss(G_x, p_x, mask) +\
                         self.compute_loss(G_y, p_y, mask)

        #outputs["pred_depth"] = pred[inputs["val_mask"]]

        return outputs, losses

    def validate(self):
        """Validate the model on the validation set
        """
        self.model.eval()

        self.evaluator.reset_eval_metrics()

        pbar = tqdm.tqdm(self.val_loader)
        pbar.set_description("Validating Epoch_{}".format(self.epoch))

        with torch.no_grad():
            for batch_idx, inputs in enumerate(pbar):
                with autocast(enabled=self.use_amp):
                    outputs, losses = self.process_batch(inputs)
                pred_depth = outputs["pred_depth"].detach().float() * inputs["val_mask"]
                gt_depth = inputs["gt_depth"].float() * inputs["val_mask"]
                #mask = inputs["val_mask"]
                self.evaluator.compute_eval_metrics(gt_depth, pred_depth)

        self.evaluator.print()

        for i, key in enumerate(self.evaluator.metrics.keys()):
            losses[key] = np.array(self.evaluator.metrics[key].avg.cpu())
        self.log("val", inputs, outputs, losses)
        val_score = self.evaluator.metrics[self.best_metric].avg
        del inputs, outputs, losses
        return float(val_score.cpu())

    def log(self, mode, inputs, outputs, losses):
        """Write an event to the tensorboard events file
        """
        outputs["pred_depth"] = outputs["pred_depth"] * inputs["val_mask"]
        inputs["gt_depth"] = inputs["gt_depth"] * inputs["val_mask"]
        writer = self.writers[mode]
        for l, v in losses.items():
            if isinstance(v, torch.Tensor):
                if not torch.isfinite(v.detach()).all():
                    continue
                v = v.detach().float().cpu().item() if v.numel() == 1 else v.detach().float().cpu().mean().item()
            elif not np.isfinite(v).all():
                continue
            writer.add_scalar("{}".format(l), v, self.step)

        for j in range(min(4, self.settings.batch_size)):  # write a maxmimum of four images
            writer.add_image("rgb/{}".format(j), self._safe_image(inputs["rgb"][j].data), self.step)
            # writer.add_image("cube_rgb/{}".format(j), inputs["cube_rgb"][j].data, self.step)
            writer.add_image("gt_depth/{}".format(j),
                             self._safe_image(inputs["gt_depth"][j].data, normalize=True), self.step)
            writer.add_image("pred_depth/{}".format(j),
                             self._safe_image(outputs["pred_depth"][j].data, normalize=True), self.step)

    def _safe_image(self, tensor, normalize=False):
        tensor = nan_to_num_compat(tensor.detach().float().cpu(), nan=0.0, posinf=0.0, neginf=0.0)
        if normalize:
            denom = tensor.max().clamp_min(1e-6)
            tensor = tensor / denom
        return tensor.clamp(0.0, 1.0)

    def save_settings(self):
        """Save settings to disk so we know what we ran this experiment with
        """
        models_dir = os.path.join(self.log_path, "models")
        if not os.path.exists(models_dir):
            os.makedirs(models_dir)
        to_save = self.settings.__dict__.copy()

        with open(os.path.join(models_dir, 'settings.json'), 'w') as f:
            json.dump(to_save, f, indent=2)

    def save_model(self, folder_name=None):
        """Save model weights to disk
        """
        if folder_name is None:
            folder_name = "weights_{}".format(self.epoch)
        save_folder = os.path.join(self.log_path, "models", folder_name)
        if not os.path.exists(save_folder):
            os.makedirs(save_folder)
        self.evaluator.print(save_folder, verbose=False)

        save_path = os.path.join(save_folder, "{}.pth".format("model"))
        model_to_save = self.model.module if isinstance(self.model, nn.DataParallel) else self.model
        to_save = model_to_save.state_dict()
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
        model_to_load = self.model.module if isinstance(self.model, nn.DataParallel) else self.model
        model_dict = model_to_load.state_dict()
        pretrained_dict = torch.load(path)
        pretrained_dict = {
            (k[7:] if k.startswith("module.") else k): v
            for k, v in pretrained_dict.items()
        }
        pretrained_dict = {
            k: v for k, v in pretrained_dict.items()
            if k in model_dict and getattr(v, "shape", None) == model_dict[k].shape
        }
        model_dict.update(pretrained_dict)
        model_to_load.load_state_dict(model_dict)

        # loading adam state
        optimizer_load_path = os.path.join(self.settings.load_weights_dir, "adam.pth")
        if os.path.isfile(optimizer_load_path):
            print("Loading Adam weights")
            optimizer_dict = torch.load(optimizer_load_path)
            self.optimizer.load_state_dict(optimizer_dict)
        else:
            print("Cannot find Adam weights so Adam is randomly initialized")
