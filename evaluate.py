from __future__ import absolute_import, division, print_function
import os
import argparse


def _preconfigure_cuda_visible_devices():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--gpu', default='3')
    args, _ = parser.parse_known_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu


_preconfigure_cuda_visible_devices()

import tqdm
import yaml
import re
import numpy as np

import torch
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast

from networks import *
import networks.fixed_panocrf  # noqa: F401
import datasets
from metrics import build_evaluator
from networks.models import *
from postprocess import build_depth_postprocessor
from saver import Saver
from tta import forward_roll_tta, resolve_roll_shifts


def _safe_sample_id(path, fallback_idx):
    if path is None:
        return f"{fallback_idx:06d}"
    first = str(path).strip().split()[0]
    stem = os.path.splitext(first)[0].strip("/\\")
    stem = stem.replace("\\", "/").replace("/", "_")
    stem = re.sub(r"[^0-9A-Za-z._-]+", "_", stem).strip("_")
    return stem or f"{fallback_idx:06d}"


def _sample_ids_from_dataset(dataset, start_idx, count):
    source = None
    for attr in ("rgb_depth_list", "pairs", "image_list"):
        if hasattr(dataset, attr):
            source = getattr(dataset, attr)
            break
    sample_ids = []
    for offset in range(count):
        idx = start_idx + offset
        item = source[idx] if source is not None and idx < len(source) else None
        path = item[0] if isinstance(item, (list, tuple)) and len(item) else item
        sample_ids.append(_safe_sample_id(path, idx))
    return sample_ids


def _resolve_eval_output(config):
    cfg = config.get("eval_output", {}) or {}
    enabled = bool(cfg.get("enabled", False))
    if not enabled:
        return cfg, None, None, None
    save_dir = cfg.get("save_dir")
    if save_dir is None:
        dataset = config.get("test_dataset", {}).get("name", "eval")
        save_dir = os.path.join("./tmp", f"eval_{dataset}")
    os.makedirs(save_dir, exist_ok=True)
    pred_dir = os.path.join(save_dir, "preds") if bool(cfg.get("save_preds", False)) else None
    png_dir = os.path.join(save_dir, "depth_png") if bool(cfg.get("save_depth_png", False)) else None
    if pred_dir is not None:
        os.makedirs(pred_dir, exist_ok=True)
    if png_dir is not None:
        os.makedirs(png_dir, exist_ok=True)
    return cfg, save_dir, pred_dir, png_dir


def _save_prediction_batch(pred_depth, pred_dir, sample_ids):
    pred = pred_depth.detach().cpu().float().numpy()
    if pred.ndim == 4:
        pred = pred[:, 0]
    elif pred.ndim == 2:
        pred = pred[None]
    for i, sample_id in enumerate(sample_ids):
        np.save(os.path.join(pred_dir, f"{sample_id}.npy"), pred[i].astype(np.float32, copy=False))


def _save_depth_png_batch(pred_depth, png_dir, sample_ids, vmin, vmax, cmap_name="turbo"):
    try:
        from PIL import Image
        import matplotlib.cm as cm
    except ImportError as exc:
        raise ImportError("save_depth_png requires Pillow and matplotlib.") from exc

    pred = pred_depth.detach().cpu().float().numpy()
    if pred.ndim == 4:
        pred = pred[:, 0]
    elif pred.ndim == 2:
        pred = pred[None]
    colormap = cm.get_cmap(cmap_name)
    denom = max(float(vmax) - float(vmin), 1e-6)
    for i, sample_id in enumerate(sample_ids):
        norm = np.clip((pred[i] - float(vmin)) / denom, 0.0, 1.0)
        rgb = (colormap(norm)[..., :3] * 255.0).astype(np.uint8)
        Image.fromarray(rgb).save(os.path.join(png_dir, f"{sample_id}.png"))


def load_model_for_eval(model, load_weights_dir, allow_partial=False):
    model_path = os.path.join(load_weights_dir, 'model.pth')
    assert os.path.isfile(model_path), f'Cannot find checkpoint: {model_path}'
    checkpoint = torch.load(model_path, map_location='cpu')
    checkpoint = {k: v for k, v in checkpoint.items() if k != "epoch"}

    model_dict = model.state_dict()
    pretrained_dict = {k: v for k, v in checkpoint.items() if k in model_dict and v.shape == model_dict[k].shape}
    missing = [k for k in model_dict.keys() if k not in pretrained_dict]
    unexpected = [k for k in checkpoint.keys() if k not in model_dict]

    print(f'!!! Loaded {len(pretrained_dict)} keys from checkpoint !!!')
    print(f'!!! Missing keys: {len(missing)} | Unexpected keys: {len(unexpected)} !!!')
    if len(missing) > 0:
        print('First 20 missing keys:', missing[:20])
    if len(unexpected) > 0:
        print('First 20 unexpected keys:', unexpected[:20])
    if (missing or unexpected) and not allow_partial:
        raise RuntimeError(
            "Evaluation checkpoint is incompatible with the current model. "
            f"missing={len(missing)}, unexpected={len(unexpected)}. "
            "Set allow_partial_checkpoint: true in the eval config only if this is intentional."
        )

    model_dict.update(pretrained_dict)
    model.load_state_dict(model_dict)
    return checkpoint


def main(config):
    cf_test = config['test_dataset']
    dataset_depth_args = dict(config.get('model', {}).get('args', {}) or {})
    test_dataset = datasets.build_dataset_from_config(
        cf_test,
        is_training=False,
        model_args=dataset_depth_args,
    )
    test_loader = DataLoader(
        test_dataset,
        cf_test['batch_size'],
        False,
        num_workers=cf_test['num_workers'],
        pin_memory=True,
        drop_last=False,
    )

    num_test_samples = len(test_dataset)
    num_steps = num_test_samples // cf_test['batch_size']
    print('Num. of test samples:', num_test_samples, 'Num. of steps:', num_steps, '\n')

    model = make(config['model'])
    model.cuda()
    load_model_for_eval(model, config['load_weights_dir'], allow_partial=bool(config.get('allow_partial_checkpoint', False)))
    model.eval()

    use_amp = bool(config.get('amp', False)) and torch.cuda.is_available()
    evaluator = build_evaluator(config)
    evaluator.reset_eval_metrics()
    depth_postprocessor = build_depth_postprocessor(config)
    if depth_postprocessor.enabled:
        print('=> RGB-guided depth upsample postprocess enabled')
    saver = Saver(config['load_weights_dir'])
    output_cfg, output_dir, pred_dir, png_dir = _resolve_eval_output(config)
    model_name = config['model']['name']
    roll_shifts = resolve_roll_shifts(config.get('eval_tta', {}), cf_test['args']['width'])
    if len(roll_shifts) > 1:
        print(f'=> Panorama roll TTA enabled, shifts={roll_shifts}')
    pbar = tqdm.tqdm(test_loader)
    pbar.set_description('Testing')

    with torch.no_grad():
        for batch_idx, inputs in enumerate(pbar):
            equi_inputs = inputs['normalized_rgb'].cuda(non_blocking=True)

            with autocast(enabled=use_amp):
                def apply_depth_postprocess(outputs, _shift=0, rolled_equi=None):
                    if not depth_postprocessor.should_apply("eval"):
                        return outputs
                    post_inputs = dict(inputs)
                    post_inputs['normalized_rgb'] = rolled_equi if rolled_equi is not None else equi_inputs
                    return depth_postprocessor(outputs, post_inputs)

                if len(roll_shifts) > 1:
                    outputs = forward_roll_tta(
                        model,
                        model_name,
                        equi_inputs,
                        shifts=roll_shifts,
                        postprocess_fn=apply_depth_postprocess,
                    )
                elif model_name == 'hybrid_panocrf':
                    outputs = model(equi_inputs)
                    outputs = apply_depth_postprocess(outputs)
                else:
                    cube_inputs = inputs['normalized_cube_rgb'].cuda(non_blocking=True)
                    outputs = model(equi_inputs, cube_inputs)
                    outputs = apply_depth_postprocess(outputs)

            pred_depth = outputs['pred_depth'].detach().cpu()
            gt_depth = inputs['gt_depth']
            mask = inputs['val_mask']
            if pred_dir is not None or png_dir is not None:
                sample_ids = _sample_ids_from_dataset(
                    test_dataset,
                    batch_idx * cf_test['batch_size'],
                    pred_depth.shape[0],
                )
                if pred_dir is not None:
                    _save_prediction_batch(pred_depth, pred_dir, sample_ids)
                if png_dir is not None:
                    model_args = config.get("model", {}).get("args", {})
                    eval_depth_cfg = config.get("eval_depth", {}) or {}
                    vmin = output_cfg.get("depth_png_min", eval_depth_cfg.get("min_depth", model_args.get("min_depth", 0.1)))
                    vmax = output_cfg.get("depth_png_max", model_args.get("max_depth", 10.0))
                    cmap = output_cfg.get("depth_png_cmap", "turbo")
                    _save_depth_png_batch(pred_depth, png_dir, sample_ids, vmin, vmax, cmap)
            for i in range(gt_depth.shape[0]):
                evaluator.compute_eval_metrics(gt_depth[i:i + 1], pred_depth[i:i + 1], mask[i:i + 1])

    if output_dir is not None and bool(output_cfg.get("save_result", True)):
        evaluator.print(output_dir)
        print("Saved result to:", os.path.join(output_dir, "result.txt"))
        if pred_dir is not None:
            print("Saved predictions to:", pred_dir)
        if png_dir is not None:
            print("Saved depth PNGs to:", png_dir)
    else:
        evaluator.print()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config')
    parser.add_argument('--gpu', default='3')
    args = parser.parse_args()

    with open(args.config, 'r') as f:
        config = yaml.load(f, Loader=yaml.FullLoader)
        print('config loaded.')

    main(config)
