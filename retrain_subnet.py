
from __future__ import absolute_import, division, print_function

import argparse
import os
import yaml

# Ensure the searched fixed model gets registered before Trainer builds it.
import networks.fixed_panocrf  # noqa: F401
from search.retrain_utils import warm_start_fixed_from_supernet
from trainer import Trainer


DECODER_PREFIXES = (
    "conv_adapter",
    "layer_3",
    "up_3",
    "layer_2",
    "up_2",
    "layer_1",
    "up_1",
    "layer_0",
    "disp_head",
)


def _dataset_tag_from_config_path(config_path: str, expected_prefix: str) -> str:
    parent = os.path.basename(os.path.dirname(os.path.abspath(config_path)))
    if parent.startswith(expected_prefix):
        tag = parent[len(expected_prefix):].lstrip("_")
        if tag:
            return tag
    stem = os.path.splitext(os.path.basename(config_path))[0]
    return stem or "run"


def _arch_tag_from_path(arch_path: str) -> str:
    stem = os.path.splitext(os.path.basename(arch_path))[0]
    if stem.startswith("arch_"):
        stem = stem[len("arch_"):]
    return stem or "subnet"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--name", default=None)
    parser.add_argument("--gpu", default="2,3")
    parser.add_argument(
        "--resume",
        default="/workspace/ywz/pano360D/tmp/retrain_small_stanford2d3d/weights_4",
        type=str,
        help="Resume a retraining run from a saved weights folder.",
    )
    parser.add_argument(
        "--supernet",
        default=None,
        type=str,
        help="Supernet checkpoint dir/file used to warm-start the fixed subnet.",
    )
    parser.add_argument(
        "--decoder-init",
        default=None,
        choices=["supernet", "random_decoder", "scratch"],
        help=(
            "Retrain initialization mode. 'supernet' loads all compatible supernet "
            "weights, 'random_decoder' keeps decoder randomly initialized while "
            "loading non-decoder weights from the supernet, and 'scratch' skips "
            "supernet loading entirely."
        ),
    )
    parser.add_argument(
        "--random-decoder",
        action="store_true",
        help="Alias for --decoder-init random_decoder.",
    )
    parser.add_argument(
        "--arch",
        default=None,
        type=str,
        help="Override architecture file path in the yaml config.",
    )
    args = parser.parse_args()

    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.load(f, Loader=yaml.FullLoader)
        print("Retrain config loaded.")

    if args.arch is not None:
        config["model"]["args"]["arch_path"] = args.arch

    retrain_cf = config.get("retrain", {})
    decoder_init = args.decoder_init or retrain_cf.get("decoder_init", "supernet")
    if args.random_decoder:
        decoder_init = "random_decoder"
    if decoder_init not in {"supernet", "random_decoder", "scratch"}:
        raise ValueError(f"Unsupported retrain decoder_init: {decoder_init}")

    warm_start_path = args.supernet or retrain_cf.get("supernet_checkpoint", None)

    if args.resume is not None:
        if args.supernet is not None:
            raise ValueError("Use either --resume or --supernet, not both.")
        warm_start_path = None
        config["load_weights_dir"] = args.resume
        config["resume_training"] = True
        print(f"=> [System] Will RESUME subnet retraining from: {args.resume}")

    save_name = args.name
    if save_name is None:
        dataset_tag = _dataset_tag_from_config_path(args.config, "retrain_")
        arch_path = config.get("model", {}).get("args", {}).get("arch_path", "")
        arch_tag = _arch_tag_from_path(arch_path) if arch_path else "subnet"
        save_name = f"retrain_{arch_tag}_{dataset_tag}"
    if not save_name.startswith("retrain"):
        save_name = "retrain_" + save_name.lstrip("_")
    save_path = os.path.join("./tmp", save_name)

    trainer = Trainer(config, save_path)

    if args.resume is None:
        if decoder_init == "scratch":
            print("=> [System] Retrain init: scratch. Skip supernet warm-start.")
        elif warm_start_path is None:
            print("=> [System] No supernet checkpoint provided. Use model initialization.")
        elif decoder_init == "random_decoder":
            print(
                "=> [System] Retrain init: random_decoder. "
                f"Load non-decoder weights from: {warm_start_path}"
            )
            loaded, total = warm_start_fixed_from_supernet(
                trainer.model,
                warm_start_path,
                skip_prefixes=DECODER_PREFIXES,
            )
            print(
                "=> [System] Warm-start loaded "
                f"{loaded}/{total} non-decoder tensors; decoder remains randomly initialized."
            )
        else:
            print(f"=> [System] Warm-start fixed subnet from supernet checkpoint: {warm_start_path}")
            loaded, total = warm_start_fixed_from_supernet(trainer.model, warm_start_path)
            print(f"=> [System] Warm-start loaded {loaded}/{total} tensors from the supernet checkpoint.")

    trainer.train()


if __name__ == "__main__":
    main()
