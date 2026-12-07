#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Dec  6 17:45:33 2026

@author: jbrennan
"""

import tomllib
import argparse

from pathlib import Path
from deeponet_chem.data_preparation import prepare_datasets


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generates train, valid, and test dataset files."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("./prepare_config.toml"),
        help="Path to TOML configuration file (default: prepare_config.toml)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    
    with open(args.config, "rb") as f:
        config = tomllib.load(f)
    
    prepare_datasets(config)