#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Dec  7 12:55:03 2026

@author: jbrennan
"""

import tomllib
import argparse

from pathlib import Path
from deeponet_chem.data_preparation import compute_dataset_stats


def parse_args():
    parser = argparse.ArgumentParser(
        description="Computes summary stats for a given training split."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("./stats_config.toml"),
        help="Path to TOML configuration file (default: stats_config.toml)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    
    with open(args.config, "rb") as f:
        config = tomllib.load(f)
    
    compute_dataset_stats(config)