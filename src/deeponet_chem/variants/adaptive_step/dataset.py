#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Sep 28 10:14:45 2026

@author: jbrennan
"""

import torch
import numpy as np

from torch import tensor
from torch.utils.data import Dataset



class OneStepTracerDataset(Dataset):
    """Return adjacent hydro points from a prepared tracer dataset."""

    def __init__(self, dataset_path, source):
        self.data = np.load(dataset_path, mmap_mode="r")
        self.n_params = source['n_params']
        self.num_tracers, num_hydro_steps, _ = self.data.shape
        if num_hydro_steps < 2:
            raise ValueError("A tracer needs at least two hydro points.")
        self.steps_per_tracer = num_hydro_steps - 1

        # Express one hydro interval in the model's normalized time units.
        bounds = source['bounds']
        hydro_dt = source['chem_per_hydro'] * bounds['dt_min'] / bounds['dt_max']
        self.dt = tensor([hydro_dt], dtype=torch.float32)


    def __len__(self):
        return self.num_tracers * self.steps_per_tracer


    def __getitem__(self, idx):
        tracer, step = divmod(idx, self.steps_per_tracer)
        u = tensor(self.data[tracer, step], dtype=torch.float32)
        y = tensor(self.data[tracer, step + 1, self.n_params:], dtype=torch.float32)
        return u, self.dt, y
