from __future__ import absolute_import, division, print_function

import argparse
import os
import yaml
import torch

from trainer_supernet import SupernetTrainer


def _dataset_tag_from_config_path(config_path: str) -> str:
    parent = os.path.basename(os.path.dirname(os.path.abspath(config_path)))
    if parent.startswith("supernet_train_"):
        tag = parent[len("supernet_train_"):]
        if tag:
            return tag
    stem = os.path.splitext(os.path.basename(config_path))[0]
    return stem or "run"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="/workspace/ywz/pano360D/configs/supernet_train_holicity/supernet_train.yaml")
    parser.add_argument("--name", default=None)
    parser.add_argument("--gpu", default="2,3")
    parser.add_argument(
        "--resume",
        default=None,
        type=str,
        help="Path to weights folder to resume full supernet training (model/optimizer/scheduler/epoch).",
    )
    parser.add_argument(
        "--finetune",
        default=None,
        type=str,
        help="Path to pretrained weights folder to load model weights only and restart from epoch 0.",
    )

    args = parser.parse_args()

    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True

    if args.resume and args.finetune:
        raise ValueError("You cannot use --resume and --finetune at the same time.")

    with open(args.config, "r") as f:
        config = yaml.load(f, Loader=yaml.FullLoader)
        print("Supernet config loaded.")

    model_name = config.get("model", {}).get("name", "")
    if model_name not in {"supernet_panocrf", "supernet_hybrid_panocrf"}:
        print(f"⚠️ config['model']['name']={model_name!r}. Recommended: 'supernet_hybrid_panocrf'.")

    if args.resume is not None:
        config["load_weights_dir"] = args.resume
        config["resume_training"] = True
        print(f"=> [System] Supernet will RESUME training from: {args.resume}")
    elif args.finetune is not None:
        config["load_weights_dir"] = args.finetune
        config["resume_training"] = False
        print(f"=> [System] Supernet will FINE-TUNE from pretrained weights: {args.finetune}")

    save_name = args.name
    if save_name is None:
        dataset_tag = _dataset_tag_from_config_path(args.config)
        save_name = f"supernet_{dataset_tag}"
    if not save_name.startswith("supernet"):
        save_name = "supernet_" + save_name.lstrip("_")

    save_path = os.path.join("./tmp", save_name)
    trainer = SupernetTrainer(config, save_path)
    trainer.train()
