import time
import numpy as np
import torch
import torch.nn as nn
import tqdm
from torch.cuda.amp import autocast

from metrics import compute_depth_metrics
from trainer import Trainer


class SupernetTrainer(Trainer):
    """
    Trainer for AutoFormer-style single-path / sandwich supernet training.

    Key fixes over the uploaded version:
    1) removes duplicated forward pass in process_batch;
    2) keeps the DataParallel small-batch safeguard effective;
    3) moves AMP to trainer-side instead of relying on model-internal autocast;
    4) supports both `supernet_panocrf` and `supernet_hybrid_panocrf` names;
    5) optionally supports sandwich sampling if the model implements
       `sample_train_configs()`.
    """

    SUPERNET_NAMES = {"supernet_panocrf", "supernet_hybrid_panocrf"}

    def __init__(self, config_, save_path_):
        super().__init__(config_, save_path_)

        model_name = self.config["model"]["name"]
        if model_name not in self.SUPERNET_NAMES:
            print("=======================================================================")
            print(f"⚠️ WARNING: SupernetTrainer is running with model='{model_name}', which is not a registered supernet name.")
            print("=======================================================================")

        self.supernet_train_strategy = self.config.get("supernet_train_strategy", "autoformer")
        self.grad_clip_norm = float(self.config.get("grad_clip_norm", 1.0))
        model_args = self.config.get("model", {}).get("args", {})
        self.depth_min = float(model_args.get("min_depth", 0.1))
        self.depth_max = float(model_args.get("max_depth", 10.0))
        self.use_amp = bool(self.config.get("amp", True) and torch.cuda.is_available())

    def _model_ref(self):
        return self.model.module if isinstance(self.model, nn.DataParallel) else self.model

    def _is_supernet(self):
        return self.config["model"]["name"] in self.SUPERNET_NAMES

    def _sample_train_configs(self):
        model_ref = self._model_ref()
        if hasattr(model_ref, "sample_train_configs"):
            return model_ref.sample_train_configs(strategy=self.supernet_train_strategy)
        return [model_ref.sample_config(mode="random")]

    def _sample_max_config(self):
        model_ref = self._model_ref()
        if hasattr(model_ref, "max_config"):
            return model_ref.max_config
        return model_ref.sample_config(mode="max")

    def train(self):
        self.step = getattr(self, "start_epoch", 0) * len(self.train_loader)
        self.start_time = time.time()
        print(f"[Supernet] Start epoch={self.start_epoch}, global_step={self.step}, strategy={self.supernet_train_strategy}")

        for self.epoch in range(self.start_epoch, self.config["epoch_max"]):
            self.train_one_epoch()
            self.scheduler.step()

            if (self.epoch + 1) % self.config["epoch_save"] == 0:
                self.save_model(if_best=False)
            if (self.epoch + 1) % int(self.config.get("epoch_val", 1)) == 0:
                self.validate()

    def train_one_epoch(self):
        self.model.train()
        pbar = tqdm.tqdm(self.train_loader)
        pbar.set_description(f"Supernet Epoch_{self.epoch}")

        for batch_idx, inputs in enumerate(pbar):
            configs = self._sample_train_configs() if self._is_supernet() else [None]
            self.optimizer.zero_grad(set_to_none=True)

            total_loss = None
            last_outputs, last_losses = None, None
            bad_batch = False

            for cfg in configs:
                outputs, losses = self.process_batch(inputs, config=cfg)
                loss = losses["loss"]

                if (not torch.isfinite(loss).all()) or (loss.detach().item() == 0.0):
                    bad_batch = True
                    total_loss = None
                    last_outputs, last_losses = outputs, losses
                    break

                scaled_loss = loss / float(len(configs))
                self.scaler.scale(scaled_loss).backward()

                total_loss = loss if total_loss is None else (total_loss + loss)
                last_outputs, last_losses = outputs, losses

            if not bad_batch and total_loss is not None:
                self.scaler.unscale_(self.optimizer)
                if self.grad_clip_norm > 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip_norm)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                effective_loss = total_loss / float(len(configs))
                last_losses["loss"] = effective_loss.detach()
            else:
                self.optimizer.zero_grad(set_to_none=True)

            early_phase = batch_idx % self.config["log_frequency"] == 0 and self.step < 1000
            late_phase = self.step % 1000 == 0

            if (early_phase or late_phase) and (not bad_batch) and last_outputs is not None:
                pred_depth = last_outputs["pred_depth"].detach()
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
                )
                for i, key in enumerate(self.evaluator.metrics.keys()):
                    last_losses[key] = np.array(depth_errors[i].detach().cpu())
                self.log("train", inputs, last_outputs, last_losses)

            self.step += 1

    def _forward_model(self, equi_inputs, inputs, config=None):
        model_name = self.config["model"]["name"]
        model_ref = self._model_ref()
        use_model = model_ref if (isinstance(self.model, nn.DataParallel) and equi_inputs.size(0) < len(self.model.device_ids)) else self.model

        if model_name in self.SUPERNET_NAMES:
            return use_model(equi_inputs, config=config)
        if model_name == "hybrid_panocrf":
            return use_model(equi_inputs)
        if "normalized_cube_rgb" in inputs:
            return use_model(equi_inputs, inputs["normalized_cube_rgb"])
        return use_model(equi_inputs, None)

    def process_batch(self, inputs, config=None):
        for key, ipt in inputs.items():
            if torch.is_tensor(ipt):
                inputs[key] = ipt.cuda(non_blocking=True)

        losses = {}
        equi_inputs = inputs["normalized_rgb"]
        current_device = equi_inputs.device

        if torch.isnan(equi_inputs).any() or torch.isinf(equi_inputs).any():
            dummy_loss = torch.tensor(0.0, device=current_device, requires_grad=True)
            return {"pred_depth": torch.zeros_like(inputs["gt_depth"])}, {"loss": dummy_loss}

        with autocast(enabled=self.use_amp):
            outputs = self._forward_model(equi_inputs, inputs, config=config)

            if torch.isnan(outputs["pred_depth"]).any() or torch.isinf(outputs["pred_depth"]).any():
                dummy_loss = torch.tensor(0.0, device=current_device, requires_grad=True)
                return outputs, {"loss": dummy_loss}

            losses["loss"] = self.compute_loss(
                inputs["gt_depth"],
                outputs["pred_depth"],
                inputs["val_mask"],
            )

        return outputs, losses

    def validate(self):
        self.model.eval()
        self.evaluator.reset_eval_metrics()

        pbar = tqdm.tqdm(self.val_loader)
        pbar.set_description(f"Validating Epoch_{self.epoch}")
        max_config = self._sample_max_config() if self._is_supernet() else None

        last_inputs, last_outputs, last_losses = None, None, None
        with torch.no_grad():
            for _, inputs in enumerate(pbar):
                outputs, losses = self.process_batch(inputs, config=max_config)

                pred_depth = outputs["pred_depth"].detach()
                gt_depth = inputs["gt_depth"]
                mask = inputs["val_mask"]

                if torch.isnan(pred_depth).any() or torch.isinf(pred_depth).any():
                    pred_depth = torch.nan_to_num(pred_depth, nan=self.depth_max, posinf=self.depth_max, neginf=self.depth_min)
                if torch.isnan(gt_depth).any() or torch.isinf(gt_depth).any():
                    gt_depth = torch.nan_to_num(gt_depth, nan=self.depth_min, posinf=self.depth_max, neginf=self.depth_min)

                self.evaluator.compute_eval_metrics(gt_depth, pred_depth, mask)
                last_inputs, last_outputs, last_losses = inputs, outputs, losses

        if last_losses is None:
            return

        for key in self.evaluator.metrics.keys():
            last_losses[key] = np.array(self.evaluator.metrics[key].avg.cpu())

        abs_rel = last_losses["err/abs_rel"]
        if abs_rel < self.best_abs:
            self.best_abs = abs_rel
            self.save_model(if_best=True)

        self.log("val", last_inputs, last_outputs, last_losses)
        del last_inputs, last_outputs, last_losses
