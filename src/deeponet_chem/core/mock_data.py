#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Oct 11 11:31:24 2026

@author: jbrennan
"""

import json
import numpy as np

from pathlib import Path


# TODO: use the prepare dataset pipeline here
def generate_mock_dataset(
        data_path:       Path,
        num_tracers:     int, 
        num_hydro_steps: int,
        chem_per_hydro:  int,
        n_params:        int, 
        n_species:       int
    ):
    """Generates mock numpy files and metadata for testing datasets.
    """
    data_path.mkdir(parents=True, exist_ok=True)
    
    mock_dataset = np.random.randn(
        num_tracers, num_hydro_steps, n_params + n_species
    ).astype(np.float32)
    
    # Save split datasets
    np.save(data_path / "train.npy", mock_dataset)
    np.save(data_path / "valid.npy", mock_dataset)

    # Write metadata json
    bounds = {
        "dt_min":  0.2,
        "dt_max":  1.0,
    }

    # Save metadata including dataset split counts
    metadata = {
        "n_params":          n_params,
        "chem_per_hydro":    chem_per_hydro,
        "bounds": bounds,
    }
    
    manifest = {'source' : metadata}
    with open(data_path / "dataset_manifest.json", "w") as file:
        json.dump(manifest, file, indent=2)