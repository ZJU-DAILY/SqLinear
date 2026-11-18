# Run SqLinear in the BasicTS framework.
# pylint: disable=wrong-import-position
import os
import sys
from argparse import ArgumentParser

sys.path.append(os.path.abspath(__file__ + "/../.."))
os.chdir(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch

import basicts
import numpy as np

torch.set_num_threads(4)  # aviod high cpu avg usage

import random


def set_random_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def parse_args():
    parser = ArgumentParser(
        description="Run time series forecasting model in BasicTS framework!"
    )
    parser.add_argument(
        "-c",
        "--cfg",
        default="baselines/SqLinear/SD_96_96.py",
        help="SqLinear training config",
    )
    parser.add_argument("-g", "--gpus", default="0", help="visible gpus")
    return parser.parse_args()


def main():
    set_random_seed()
    args = parse_args()

    print("\n" + "="*70)
    print(" Starting Training with Performance Monitoring")
    print("="*70)
    print(f" Configuration: {args.cfg}")
    print(f" GPU: {args.gpus}")
    print("="*70 + "\n")

    # Start training (all performance metrics are collected inside the Runner)
    try:
        basicts.launch_training(args.cfg, args.gpus, node_rank=0)
    except BaseException as e:
        print(f"\n[!] Training interrupted or failed: {e}")
        import sys
        sys.exit(1)

    print("\n" + "="*70)
    print(" Training Completed Successfully")
    print("="*70)
    print(" All performance metrics have been saved to the checkpoint directory.")
    print(" Check the following files:")
    print("   - performance_stats.json: Runtime, GPU memory, model complexity, speeds")
    print("   - test_metrics.json: Prediction accuracy (MAE, RMSE, MAPE)")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()
