#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Dec  7 13:11:42 2026

@author: jbrennan
"""

import tomllib
import argparse

from pathlib import Path
from deeponet_chem.data_preparation import combine_dataset_stats


def parse_args():
    parser = argparse.ArgumentParser(
        description="Combines summary stats of datasets being joined together."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("./combine_config.toml"),
        help="Path to TOML configuration file (default: combine_config.toml)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    
    with open(args.config, "rb") as f:
        config = tomllib.load(f)
    
    combine_dataset_stats(config)