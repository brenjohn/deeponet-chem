#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Dec  6 17:50:11 2026

@author: jbrennan
"""

import json
import numpy as np

from pathlib import Path
from .data_stats import compute_stats
from .normalization import build_normalizer


def prepare_datasets(config):
    
    paths      = config['paths']
    method     = config['normalization']['method']
    output_dir = Path(paths['output_dir'])
    output_dir.mkdir(parents=True, exist_ok=True)
    
    manifest_path = paths['manifest']
    with open(manifest_path) as file:
        manifest = json.load(file)
        source   = manifest['source']
        splits   = manifest['splits']
        
    rows_per_tracer = source['rows_per_tracer']
    chem_per_hydro  = source['chem_per_hydro']
    n_params        = source['n_params']
    n_species       = source['n_species']
    num_features    = n_params + n_species
    
    # keep hydro steps and param/species features only.
    tracer_path = Path(paths['benchmark_root']) / source['raw_data']
    tracer_data = np.load(tracer_path, mmap_mode="r")
    tracer_data = tracer_data.reshape(
        (-1, rows_per_tracer, tracer_data.shape[-1])
    )
    tracer_data = tracer_data[:, ::chem_per_hydro, 2 : 2 + num_features]
    
    train_inds = np.asarray(splits["train_inds"], dtype=np.intp)
    valid_inds = np.asarray(splits["valid_inds"], dtype=np.intp)
    test_inds  = np.asarray(splits["test_inds"], dtype=np.intp)
    
    summary_stats = compute_stats(
        tracer_data, train_inds, n_params, n_species
    )
    normalization = {'method' : method, 'training_stats' : summary_stats}
    normalizer = build_normalizer(normalization)
    
    train_path = output_dir / 'train.npy'
    valid_path = output_dir / 'valid.npy'
    test_path  = output_dir / 'test.npy'
    
    write_dataset(train_path, tracer_data, train_inds, normalizer)
    write_dataset(valid_path, tracer_data, valid_inds, normalizer)
    write_dataset(test_path,  tracer_data,  test_inds, normalizer)

    with open(output_dir / 'metadata.json', 'w') as file:
        json.dump(normalization, file, indent = 2)



def write_dataset(path, tracer_data, inds, normalizer, batch_size = 32):
    """Normalize selected tracers and write the two float32 datasets."""
    
    steps_per_tracer = tracer_data.shape[1]
    num_features = tracer_data.shape[2]
    dataset_shape = (len(inds), steps_per_tracer, num_features)
    
    dataset = np.lib.format.open_memmap(
        path,
        mode  = 'w+',
        dtype = np.float32,
        shape = dataset_shape
    )
    
    for batch_start in range(0, len(inds), batch_size):
        batch_inds = inds[batch_start : batch_start + batch_size]
        batch = tracer_data[batch_inds]
        
        batch_end = batch_start + batch.shape[0]
        dataset[batch_start:batch_end] = normalizer.transform(batch)
        
    dataset.flush()
