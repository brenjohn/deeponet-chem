#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Dec  6 15:24:20 2026

@author: jbrennan
"""

import tomllib
import argparse

from pathlib import Path
from deeponet_chem.data_preparation import generate_splits


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generates train, valid, and test data splits."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("./splits_config.toml"),
        help="Path to TOML configuration file (default: splits_config.toml)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    
    with open(args.config, "rb") as f:
        config = tomllib.load(f)
    
    generate_splits(config)
    