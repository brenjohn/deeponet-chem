#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Dec  5 17:43:30 2026

@author: jbrennan
"""

import json
import tomllib
import numpy as np

from pathlib import Path


def split_data(
        tracer_data,
        density_column = 2, 
        num_bins       = 10, 
        train_ratio    = 0.7,
        valid_ratio    = 0.2,
        seed           = 42
    ):
    """
    Splits tracer IDs into train, validation and test sets using a density 
    stratification approach.
    
    Tracers are split using a density stratified method when num_bins > 1. When
    num_bins = 1, tracers are uniformly split.
    
    Note, tracer_data is expected to have shape 
    (num_tracers, rows_per_tracer, num_columns)
    """
    if num_bins < 1:
        raise ValueError("num_bins must be a positive integer.")
    if not (0 < train_ratio < 1 and 0 < valid_ratio < 1):
        raise ValueError("split ratios must be between 0 and 1.")
    train_valid_ratio = train_ratio + valid_ratio
    if train_valid_ratio > 1:
        raise ValueError("train_ratio and valid_ratio must sum to at most 1.")
    
    num_tracers     = tracer_data.shape[0]
    tracer_inds     = np.arange(num_tracers)
    initial_density = tracer_data[:,  0, density_column]
    final_density   = tracer_data[:, -1, density_column]

    # Filter out invalid or non-positive density tracers
    has_valid_start = np.isfinite(initial_density) & (initial_density > 0)
    has_valid_end   = np.isfinite(final_density) & (final_density > 0)
    valid_mask      = has_valid_start & has_valid_end
    useable_inds    = tracer_inds[valid_mask]
    
    if useable_inds.size == 0:
        raise ValueError("No useable tracers found.")

    # Partition log10 density into equal-width bins
    densities = final_density[valid_mask]
    densities = np.log10(densities)
    edges     = np.linspace(densities.min(), densities.max(), num_bins + 1)
    labels    = np.digitize(densities, edges[1:-1], right=True)

    rng = np.random.default_rng(seed)
    train_inds = []
    valid_inds = []
    test_inds  = []

    # Stratify split per bin
    for bin_idx in range(num_bins):
        candidates = useable_inds[labels == bin_idx]
        if len(candidates) == 0:
            continue
        
        candidates = rng.permutation(candidates)
        train_end  = round(len(candidates) * train_ratio)
        valid_end  = round(len(candidates) * train_valid_ratio)
        
        train_inds.extend(candidates[:train_end])
        valid_inds.extend(candidates[train_end:valid_end])
        test_inds.extend(candidates[valid_end:])

    return (
        np.array(train_inds, dtype=np.int64), 
        np.array(valid_inds, dtype=np.int64),
        np.array(test_inds, dtype=np.int64)
    )



def generate_splits(cfg):
    paths     = cfg["paths"]
    split_cfg = cfg["split_parameters"]
    data_root = Path(paths["benchmark_root"])
    out_dir   = Path(paths["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    
    with open(data_root / paths['metadata'], 'rb') as file:
        metadata = tomllib.load(file)
        rows_per_tracer = metadata['rows_per_tracer']
        density_column  = metadata['density_col_idx']
    
    tracer_data = np.load(data_root / paths["raw_data"], mmap_mode="r")
    
    if tracer_data.shape[0] % rows_per_tracer != 0:
        raise ValueError("rows_per_tracer must divide the input row count.")
    
    tracer_data = tracer_data.reshape(
        (-1, rows_per_tracer, tracer_data.shape[1])
    )

    # Stratified split into train and validation IDs
    train_inds, valid_inds, test_inds = split_data(
        tracer_data     = tracer_data,
        density_column  = density_column,
        num_bins        = split_cfg["num_bins"],
        train_ratio     = split_cfg["train_ratio"],
        valid_ratio     = split_cfg["valid_ratio"],
        seed            = split_cfg["seed"]
    )
    
    splits = split_cfg | {
        'train_inds' : train_inds.tolist(),
        'valid_inds' : valid_inds.tolist(),
        'test_inds'  : test_inds.tolist(),
    }
    
    dataset_manifest = {
        'source' : {**metadata, "raw_data": paths["raw_data"]},
        'splits' : splits
    }

    with open(out_dir / 'dataset_manifest.json', "w") as file:
        json.dump(dataset_manifest, file, indent=2)
