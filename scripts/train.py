#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Oct  7 11:13:30 2026

@author: jbrennan
"""

import argparse

from pathlib import Path
from deeponet_chem import start_training_run


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train DeepONet model on tracer dataset."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("./train_config.toml"),
        help="Path to TOML configuration file (default: train_config.toml)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    start_training_run(args.config)