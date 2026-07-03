#!/usr/bin/env python3
"""Pre-download timm pretrained weights used by this project."""

from __future__ import annotations

import argparse
import os
import sys


DEFAULT_MODELS = (
    "convnextv2_tiny",
    "efficientvit_b0",
    "pvt_v2_b0",
    "resnet18",
    "mobileone_s0",
)


def default_out_indices(model_name: str):
    name = model_name.lower()
    if any(key in name for key in ("resnet", "resnext", "mobileone", "mobilenet")):
        return (1, 2, 3, 4)
    return (0, 1, 2, 3)


def parse_out_indices(value: str | None, model_name: str):
    if not value:
        return default_out_indices(model_name)
    return tuple(int(item.strip()) for item in value.split(",") if item.strip())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        action="append",
        default=[],
        help="timm model name to download. Can be passed multiple times. Defaults to project models.",
    )
    parser.add_argument(
        "--hf-endpoint",
        default="",
        help="Optional HuggingFace endpoint mirror, e.g. https://hf-mirror.com",
    )
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument(
        "--out-indices",
        default="",
        help="Optional comma-separated out_indices for all models. Default follows project config.",
    )
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Check local cache only. No network download is attempted.",
    )
    args = parser.parse_args()

    if args.hf_endpoint:
        os.environ["HF_ENDPOINT"] = args.hf_endpoint
    if args.local_files_only:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

    import torch
    import timm

    models = tuple(dict.fromkeys(args.model or DEFAULT_MODELS))
    print("=> timm:", getattr(timm, "__version__", "unknown"))
    print("=> torch hub dir:", torch.hub.get_dir())
    print("=> HF_HOME:", os.environ.get("HF_HOME", "default"))
    print("=> HF_ENDPOINT:", os.environ.get("HF_ENDPOINT", "default"))
    print("=> models:", ", ".join(models))

    failed = []
    for model_name in models:
        out_indices = parse_out_indices(args.out_indices, model_name)
        print(f"\n=> Download/check {model_name}, out_indices={out_indices}")
        last_exc = None
        for attempt in range(1, max(1, args.retries) + 1):
            try:
                model = timm.create_model(
                    model_name,
                    pretrained=True,
                    in_chans=4,
                    features_only=True,
                    out_indices=out_indices,
                )
                channels = list(model.feature_info.channels())
                print(f"   ok: channels={channels}")
                del model
                break
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                print(f"   attempt {attempt}/{args.retries} failed: {exc}")
        else:
            failed.append((model_name, last_exc))

    if failed:
        print("\nFailed models:")
        for model_name, exc in failed:
            print(f"- {model_name}: {exc}")
        sys.exit(1)

    print("\nAll requested timm pretrained weights are available in cache.")


if __name__ == "__main__":
    main()
