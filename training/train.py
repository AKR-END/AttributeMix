"""
Unified entrypoint for training any HDIPAdapter variant.

    accelerate launch --num_processes 4 --mixed_precision fp16 --multi_gpu \
        training/train.py --config training/configs/ip_plus.yaml
"""

import argparse
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from training.trainer import train


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, required=True)
    return p.parse_args()


def main():
    args = parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    train(cfg)


if __name__ == "__main__":
    main()
