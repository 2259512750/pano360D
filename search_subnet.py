from __future__ import absolute_import, division, print_function

import argparse
import os

from search.evo_search import run_search


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Path to search yaml config.")
    parser.add_argument("--gpu", default="0", help="CUDA_VISIBLE_DEVICES, e.g. '0' or '0,1'.")
    args = parser.parse_args()

    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    run_search(args.config)
