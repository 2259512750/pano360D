from __future__ import absolute_import, division, print_function
import glob
import os
import argparse
import tqdm
import yaml
import numpy as np
import cv2

import torch
from torch.utils.data import DataLoader
import torch.nn as nn

from networks import *
import datasets
from metrics import (
    build_evaluator_from_config,
    dataset_valid_depth_range,
    default_result_dir,
    sample_ids_from_pairs,
    save_prediction_batch,
)
from networks.models import *
from saver import Saver


def main(config):
    if config.get("load_weights_file"):
        model_path = config["load_weights_file"]
    else:
        model_path = os.path.join(config["load_weights_dir"], "model.pth")
        if not os.path.isfile(model_path):
            candidates = sorted(glob.glob(os.path.join(config["load_weights_dir"], "*.pth")))
            if len(candidates) == 1:
                model_path = candidates[0]
    assert os.path.isfile(model_path), f"Cannot find checkpoint: {model_path}"
    model_dict = torch.load(model_path)

    # data
    datasets_dict = {"stanford2d3d": datasets.Stanford2D3D,
                     "matterport3d": datasets.Matterport3D,
                     "holicity": datasets.Holicity}
    cf_test = config['test_dataset']
    dataset = datasets_dict[cf_test['name']]
    model_args = config.get("model", {}).get("args", {})
    min_depth, max_depth = dataset_valid_depth_range(
        cf_test["name"],
        model_args.get("min_depth", None),
        model_args.get("max_depth", None),
    )

    test_dataset = dataset(cf_test['root_path'], 
                            cf_test['list_path'],
                            cf_test['args']['height'],
                            cf_test['args']['width'], 
                            cf_test['args']['augment_color'],
                            cf_test['args']['augment_flip'],
                            cf_test['args']['augment_rotation'],
                            cf_test['args']['repeat'],
                            is_training=False,
                            min_depth=min_depth,
                            max_depth=max_depth)
    test_loader = DataLoader(test_dataset, 
                            cf_test['batch_size'], 
                            False,
                            num_workers=cf_test['num_workers'], 
                            pin_memory=True, 
                            drop_last=False)
    num_test_samples = len(test_dataset)
    num_steps = num_test_samples // cf_test['batch_size']
    print("Num. of test samples:", num_test_samples, "Num. of steps:", num_steps, "\n")

    # network
    model = make(config['model'])
    # model = nn.parallel.DataParallel(model)
    model.cuda()

    model_state_dict = model.state_dict()
    model.load_state_dict({k: v for k, v in model_dict.items() if k in model_state_dict})
    model.eval()

    evaluator = build_evaluator_from_config(config, cf_test["name"])
    evaluator.reset_eval_metrics()
    saver = Saver(config["load_weights_dir"])
    result_dir = default_result_dir("CRF360D", cf_test["name"], __file__, config.get("result_root"))
    pred_dir = os.path.join(result_dir, "preds") if config.get("save_preds", False) else None
    pbar = tqdm.tqdm(test_loader)
    pbar.set_description("Testing")

    with torch.no_grad():
        for batch_idx, inputs in enumerate(pbar):

            equi_inputs = inputs["normalized_rgb"].cuda()

            cube_inputs = inputs["normalized_cube_rgb"].cuda()

            # from thop import profile
            # from thop import clever_format
            # macs, params = profile(model, inputs=(equi_inputs, cube_inputs))
            # print(macs, params) 
            # macs, params = clever_format([macs, params], "%.3f")
            # print(macs, params) 
            # assert False

            outputs = model(equi_inputs, cube_inputs)

            pred_depth = outputs["pred_depth"].detach().cpu()
            gt_depth = inputs["gt_depth"]
            if pred_dir is not None:
                sample_ids = sample_ids_from_pairs(
                    getattr(test_dataset, "rgb_depth_list", None),
                    batch_idx * cf_test["batch_size"],
                    gt_depth.shape[0],
                )
                save_prediction_batch(pred_depth, pred_dir, sample_ids)

            mask = inputs["val_mask"]
            for i in range(gt_depth.shape[0]):
                evaluator.compute_eval_metrics(gt_depth[i:i + 1], pred_depth[i:i + 1], mask[i:i + 1])

            # if settings.save_samples:
            #     saver.save_samples(inputs["rgb"], gt_depth, pred_depth, mask)
            # saver.save_samples(inputs["rgb"], gt_depth, pred_depth, mask)

    evaluator.print(result_dir)
    print("Saved result to:", os.path.join(result_dir, "result.txt"))
    if pred_dir is not None:
        print("Saved predictions to:", pred_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--config')
    parser.add_argument('--gpu', default='0')
    parser.add_argument('--load_weights_dir', default=None,
                        help='Override load_weights_dir in the yaml config.')
    parser.add_argument('--load_weights_file', default=None,
                        help='Override checkpoint file directly.')
    parser.add_argument('--result_root', default=None,
                        help='Override result root. Defaults to baseline/result.')
    parser.add_argument('--save_preds', action='store_true',
                        help='Save resized raw prediction depth maps as .npy files.')
    args = parser.parse_args()

    with open(args.config, 'r') as f:
        config = yaml.load(f, Loader=yaml.FullLoader)
        print('config loaded.')

    if args.load_weights_dir is not None:
        config["load_weights_dir"] = args.load_weights_dir
    if args.load_weights_file is not None:
        config["load_weights_file"] = args.load_weights_file
    if args.result_root is not None:
        config["result_root"] = args.result_root
    if args.save_preds:
        config["save_preds"] = True

    main(config)
