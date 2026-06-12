from __future__ import absolute_import, division, print_function

import os
import time
import math

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import tqdm
from tensorboardX import SummaryWriter
from torch.optim import lr_scheduler
from torch.utils.data import DataLoader
import torch.nn.functional as F
from torch.cuda.amp import autocast, GradScaler

torch.manual_seed(100)
torch.cuda.manual_seed(100)

import datasets
from networks.models import *
from metrics import compute_depth_metrics, build_evaluator
from losses import build_loss
from postprocess import build_depth_postprocessor
from tta import ERP_ONLY_MODEL_NAMES, forward_roll_tta_with_fn, resolve_roll_shifts


def build_scheduler(optimizer, config):
    scheduler_cfg = config.get("scheduler", {})
    scheduler_name = str(scheduler_cfg.get("name", "multistep")).lower()
    base_lr = float(config["optimizer"]["lr"])
    total_epochs = int(config["epoch_max"])
    min_lr = float(scheduler_cfg.get("min_lr", 1e-6))
    min_factor = min_lr / base_lr if base_lr > 0 else 0.0

    if scheduler_name in {"constant", "none", "fixed"}:
        print(f"=> Scheduler: constant, lr={base_lr}")
        return lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda epoch: 1.0)

    if scheduler_name in {"cosine", "cosine_annealing"}:
        def lr_lambda(epoch):
            progress = min(1.0, max(0.0, float(epoch + 1) / float(max(1, total_epochs))))
            cosine_factor = 0.5 * (1.0 + math.cos(math.pi * progress))
            return min_factor + (1.0 - min_factor) * cosine_factor

        print(f"=> Scheduler: cosine, base_lr={base_lr}, min_lr={min_lr}, epoch_max={total_epochs}")
        return lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    if scheduler_name in {"warmup_cosine", "cosine_warmup"}:
        warmup_epochs = int(scheduler_cfg.get("warmup_epochs", 3))

        def lr_lambda(epoch):
            if warmup_epochs > 0 and epoch < warmup_epochs:
                return float(epoch + 1) / float(warmup_epochs)
            cosine_epochs = max(1, total_epochs - warmup_epochs)
            progress = min(1.0, max(0.0, float(epoch - warmup_epochs + 1) / float(cosine_epochs)))
            cosine_factor = 0.5 * (1.0 + math.cos(math.pi * progress))
            return min_factor + (1.0 - min_factor) * cosine_factor

        print(
            f"=> Scheduler: warmup_cosine, warmup_epochs={warmup_epochs}, "
            f"base_lr={base_lr}, min_lr={min_lr}, epoch_max={total_epochs}"
        )
        return lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    milestones = scheduler_cfg.get("milestones", [40, 60])
    gamma = float(scheduler_cfg.get("gamma", 0.1))
    print(f"=> Scheduler: multistep, milestones={milestones}, gamma={gamma}")
    return lr_scheduler.MultiStepLR(optimizer, milestones=milestones, gamma=gamma)


class Trainer:
    def __init__(self, config_, save_path_):
        self.config = config_
        self.save_path = save_path_
        self.best_abs = 100.0
        self.start_epoch = 0

        cf_train = self.config['train_dataset']
        model_args = self.config.get("model", {}).get("args", {})
        dataset_depth_args = dict(model_args)
        train_dataset = datasets.build_dataset_from_config(
            cf_train,
            is_training=True,
            model_args=dataset_depth_args,
        )
        self.train_loader = DataLoader(
            train_dataset,
            cf_train['batch_size'],
            True,
            num_workers=cf_train['num_workers'],
            pin_memory=True,
            drop_last=True,
        )

        num_train_samples = len(train_dataset)
        self.num_total_steps = num_train_samples // cf_train['batch_size'] * self.config['epoch_max']

        cf_val = self.config['val_dataset']
        val_dataset = datasets.build_dataset_from_config(
            cf_val,
            is_training=False,
            model_args=dataset_depth_args,
        )
        self.val_loader = DataLoader(
            val_dataset,
            cf_val['batch_size'],
            False,
            num_workers=cf_val['num_workers'],
            pin_memory=True,
            drop_last=False,
        )

        # network
        self.model = make(self.config['model'])
        self.model.cuda()

        if torch.cuda.device_count() > 1:
            print(f"Let's use {torch.cuda.device_count()} GPUs!")
            self.model = nn.DataParallel(self.model)

        self.parameters_to_train = list(self.model.parameters())
        optimizer_cfg = self.config.get("optimizer", {})
        lr = float(optimizer_cfg["lr"])
        weight_decay = float(optimizer_cfg.get("weight_decay", 0.0))
        self.optimizer = optim.Adam(self.parameters_to_train, lr, weight_decay=weight_decay)
        print(f"=> Optimizer: Adam, lr={lr}, weight_decay={weight_decay}")

        self.scheduler = build_scheduler(self.optimizer, self.config)

        if self.config.get('load_weights_dir') is not None:
            self.load_model()

        self.compute_loss = build_loss(self.config)
        self.evaluator = build_evaluator(self.config)
        self.depth_postprocessor = build_depth_postprocessor(self.config)
        if self.depth_postprocessor.enabled:
            print("=> RGB-guided depth upsample postprocess enabled")
        self.model_name = self.config['model']['name']
        self.val_roll_shifts = resolve_roll_shifts(self.config.get('eval_tta', {}), cf_val['args']['width'])
        if len(self.val_roll_shifts) > 1:
            if self.model_name not in ERP_ONLY_MODEL_NAMES:
                raise ValueError(
                    f"Panorama roll TTA is enabled for model={self.model_name!r}, "
                    "but this model may require regenerated cube inputs."
                )
            print(f"=> Validation panorama roll TTA enabled, shifts={self.val_roll_shifts}")

        # AMP usually improves speed / memory with only tiny numerical drift.
        self.use_amp = bool(self.config.get('amp', False)) and torch.cuda.is_available()
        self.scaler = GradScaler(enabled=self.use_amp)

        self.writers = {}
        for mode in ["train", "val"]:
            self.writers[mode] = SummaryWriter(os.path.join(self.save_path, mode))

    def train(self):
        """Run the entire training pipeline."""
        self.step = self.start_epoch * len(self.train_loader)
        self.start_time = time.time()

        for self.epoch in range(self.start_epoch, self.config['epoch_max']):
            self.train_one_epoch()
            self.scheduler.step()
            if (self.epoch + 1) % self.config['epoch_save'] == 0:
                self.save_model(if_best=False)
            if (self.epoch + 1) % int(self.config.get('epoch_val', 1)) == 0:
                self.validate()

    def train_one_epoch(self):
        """Run a single epoch of training."""
        self.model.train()

        pbar = tqdm.tqdm(self.train_loader)
        pbar.set_description("Training Epoch_{}".format(self.epoch))

        for batch_idx, inputs in enumerate(pbar):
            outputs, losses = self.process_batch(inputs, use_amp=self.use_amp)

            self.optimizer.zero_grad(set_to_none=True)
            if self.use_amp:
                self.scaler.scale(losses["loss"]).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                losses["loss"].backward()
                self.optimizer.step()

            early_phase = batch_idx % self.config['log_frequency'] == 0 and self.step < 1000
            late_phase = self.step % 1000 == 0
            is_bad_batch = (losses["loss"].item() == 0.0) or torch.isnan(losses["loss"]) or torch.isinf(losses["loss"])

            if (early_phase or late_phase) and not is_bad_batch:
                pred_depth = outputs["pred_depth"].detach()
                gt_depth = inputs["gt_depth"]
                mask = inputs["val_mask"]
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
                    losses[key] = np.array(depth_errors[i].cpu())

                self.log("train", inputs, outputs, losses)

            self.step += 1

    def _safe_zero_loss(self, device):
        return torch.tensor(0.0, device=device, requires_grad=True)

    def _safe_outputs(self, inputs, device):
        gt_depth = inputs["gt_depth"]
        min_depth = float(self.config.get("model", {}).get("args", {}).get("min_depth", 0.1))
        safe_pred = torch.zeros_like(gt_depth, device=device)
        safe_pred = torch.clamp(safe_pred + min_depth, min=min_depth)
        return {"pred_depth": safe_pred}

    def _move_inputs_to_device(self, inputs):
        for key, ipt in inputs.items():
            if torch.is_tensor(ipt) and key not in ["rgb", "cube_rgb"]:
                inputs[key] = ipt.cuda(non_blocking=True)

    def _forward_model(self, equi_inputs, inputs):
        if self.model_name == 'hybrid_panocrf':
            return self.model(equi_inputs)
        cube_inputs = inputs.get("normalized_cube_rgb", None)
        return self.model(equi_inputs, cube_inputs)

    def _apply_depth_postprocess(self, outputs, inputs, equi_inputs=None, stage="val"):
        if not self.depth_postprocessor.enabled:
            return outputs
        if not self.depth_postprocessor.should_apply(stage):
            return outputs
        if equi_inputs is None:
            return self.depth_postprocessor(outputs, inputs)
        post_inputs = dict(inputs)
        post_inputs["normalized_rgb"] = equi_inputs
        return self.depth_postprocessor(outputs, post_inputs)

    def process_batch(self, inputs, use_amp=False, postprocess_stage="train"):
        self._move_inputs_to_device(inputs)

        losses = {}
        equi_inputs = inputs["normalized_rgb"]
        device = equi_inputs.device

        if torch.isnan(equi_inputs).any() or torch.isinf(equi_inputs).any():
            outputs = self._safe_outputs(inputs, device)
            return outputs, {"loss": self._safe_zero_loss(device)}

        with autocast(enabled=use_amp):
            outputs = self._forward_model(equi_inputs, inputs)
            outputs = self._apply_depth_postprocess(outputs, inputs, equi_inputs, stage=postprocess_stage)

            pred_depth = outputs["pred_depth"]
            if torch.isnan(pred_depth).any() or torch.isinf(pred_depth).any():
                model_args = self.config.get("model", {}).get("args", {})
                min_depth = float(model_args.get("min_depth", 0.1))
                max_depth = float(model_args.get("max_depth", 10.0))
                safe_pred = torch.nan_to_num(pred_depth, nan=min_depth, posinf=max_depth, neginf=min_depth)
                outputs = {"pred_depth": safe_pred}
                return outputs, {"loss": self._safe_zero_loss(device)}

            losses["loss"] = self.compute_loss(
                inputs["gt_depth"],
                outputs["pred_depth"],
                inputs["val_mask"],
            )

        if torch.isnan(losses["loss"]) or torch.isinf(losses["loss"]):
            outputs = self._safe_outputs(inputs, device)
            losses["loss"] = self._safe_zero_loss(device)

        return outputs, losses

    def validate(self):
        """Validate the model on the validation set."""
        self.model.eval()
        self.evaluator.reset_eval_metrics()

        pbar = tqdm.tqdm(self.val_loader)
        pbar.set_description("Validating Epoch_{}".format(self.epoch))

        with torch.no_grad():
            for _, inputs in enumerate(pbar):
                if len(self.val_roll_shifts) > 1:
                    self._move_inputs_to_device(inputs)
                    with autocast(enabled=self.use_amp):
                        outputs = forward_roll_tta_with_fn(
                            lambda rolled_equi: self._forward_model(rolled_equi, inputs),
                            inputs["normalized_rgb"],
                            shifts=self.val_roll_shifts,
                            postprocess_fn=lambda outputs, _shift, rolled_equi: self._apply_depth_postprocess(
                                outputs,
                                inputs,
                                rolled_equi,
                                stage="val",
                            ),
                        )
                        losses = {
                            "loss": self.compute_loss(
                                inputs["gt_depth"],
                                outputs["pred_depth"],
                                inputs["val_mask"],
                            )
                        }
                else:
                    outputs, losses = self.process_batch(inputs, use_amp=self.use_amp, postprocess_stage="val")
                pred_depth = outputs["pred_depth"].detach()
                gt_depth = inputs["gt_depth"]
                mask = inputs["val_mask"]
                self.evaluator.compute_eval_metrics(gt_depth, pred_depth, mask)

        for i, key in enumerate(self.evaluator.metrics.keys()):
            losses[key] = np.array(self.evaluator.metrics[key].avg.cpu())

        # Keep the user's best-checkpoint logic.
        abs_rel = losses['err/abs_rel']
        if abs_rel < self.best_abs:
            self.best_abs = abs_rel
            self.save_model(if_best=True)

        self.log("val", inputs, outputs, losses)
        del inputs, outputs, losses

    def log(self, mode, inputs, outputs, losses=None):
        """Write an event to tensorboard."""
        writer = self.writers[mode]
        for l, v in losses.items():
            if torch.is_tensor(v):
                val = float(v.detach().cpu().item())
            elif isinstance(v, np.ndarray):
                val = float(v.item())
            else:
                val = float(v)

            if np.isnan(val) or np.isinf(val):
                val = 0.0
            writer.add_scalar("{}".format(l), val, self.step)

        for j in range(1):
            writer.add_image("rgb/{}".format(j), inputs["rgb"][j].data, self.step)
            if "cube_rgb" in inputs:
                writer.add_image("cube_rgb/{}".format(j), inputs["cube_rgb"][j].data, self.step)

            model_args = self.config.get("model", {}).get("args", {})
            max_depth = float(model_args.get("max_depth", 10.0))
            gt = inputs["gt_depth"][j].data
            gt = torch.nan_to_num(gt, nan=0.0, posinf=max_depth, neginf=0.0)
            gt_max = gt.max()
            if gt_max <= 0:
                gt_max = torch.tensor(1.0, device=gt.device)
            writer.add_image("gt_depth/{}".format(j), gt / gt_max, self.step)

            pred = outputs["pred_depth"][j].data
            pred = torch.nan_to_num(pred, nan=0.0, posinf=max_depth, neginf=0.0)
            pred_max = pred.max()
            if pred_max <= 0:
                pred_max = torch.tensor(1.0, device=pred.device)
            writer.add_image("pred_depth/{}".format(j), pred / pred_max, self.step)

    def save_model(self, if_best=False):
        """Save model weights to disk."""
        if not if_best:
            save_folder = os.path.join(self.save_path, "weights_{}".format(self.epoch))
        else:
            save_folder = os.path.join(self.save_path, "best")
        if not os.path.exists(save_folder):
            os.makedirs(save_folder)
        self.evaluator.print(save_folder)

        save_path = os.path.join(save_folder, "{}.pth".format("model"))
        if isinstance(self.model, nn.DataParallel):
            to_save = self.model.module.state_dict()
        else:
            to_save = self.model.state_dict()
        to_save['epoch'] = self.epoch
        torch.save(to_save, save_path)

        save_path = os.path.join(save_folder, "{}.pth".format("adam"))
        torch.save(self.optimizer.state_dict(), save_path)

        save_path = os.path.join(save_folder, "{}.pth".format("scheduler"))
        torch.save(self.scheduler.state_dict(), save_path)

    def load_model(self):
        """Load model from disk."""
        load_weights_dir = os.path.expanduser(os.path.expanduser(self.config['load_weights_dir']))
        assert os.path.isdir(load_weights_dir), f"Cannot find folder {load_weights_dir}"

        is_resume = self.config.get('resume_training', False)
        if is_resume:
            print(f"========== RESUMING TRAINING from {load_weights_dir} ==========")
        else:
            print(f"========== FINE-TUNING from {load_weights_dir} ==========")

        path = os.path.join(load_weights_dir, "{}.pth".format("model"))
        checkpoint = torch.load(path, map_location='cpu')

        if isinstance(self.model, nn.DataParallel):
            target_model = self.model.module
        else:
            target_model = self.model

        model_dict = target_model.state_dict()
        pretrained_dict = {k: v for k, v in checkpoint.items() if k in model_dict and v.shape == model_dict[k].shape}
        print(f"!!! Loaded {len(pretrained_dict)} keys from checkpoint !!!")
        model_dict.update(pretrained_dict)
        target_model.load_state_dict(model_dict)

        if is_resume:
            if 'epoch' in checkpoint:
                self.start_epoch = checkpoint['epoch'] + 1
                print(f"=> Resuming from Epoch {self.start_epoch}")
            else:
                print("=> Warning: No 'epoch' found in model.pth, starting from 0.")

            optimizer_load_path = os.path.join(load_weights_dir, "adam.pth")
            if os.path.isfile(optimizer_load_path):
                print("=> Loading Optimizer state")
                optimizer_dict = torch.load(optimizer_load_path, map_location='cpu')
                self.optimizer.load_state_dict(optimizer_dict)
            else:
                print("=> Cannot find adam.pth, optimizer initialized from scratch")

            scheduler_load_path = os.path.join(load_weights_dir, "scheduler.pth")
            if os.path.isfile(scheduler_load_path):
                print("=> Loading Scheduler state")
                scheduler_dict = torch.load(scheduler_load_path, map_location='cpu')
                self.scheduler.load_state_dict(scheduler_dict)
            else:
                print("=> Cannot find scheduler.pth, using default schedule")
        else:
            print("=> Fine-tune mode: Optimizer and Scheduler are initialized from scratch. Starting from Epoch 0.")
