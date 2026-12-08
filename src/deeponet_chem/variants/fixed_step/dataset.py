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
    

class RolloutDataset(Dataset):
    """
    """
    def __init__(
            self, 
            dataset_path,
            n_params,
            rollout_steps
        ):
        self.dataset_path  = dataset_path
        self.n_params      = n_params
        self.rollout_steps = rollout_steps
        self.data          = np.load(dataset_path, mmap_mode="r")
        
        if rollout_steps > 0:
            self.rollout_steps = rollout_steps
        else:
            self.rollout_steps = self.data.shape[1] - 1
            
        if self.rollout_steps >= self.data.shape[1]:
            raise ValueError("Too many rollout steps for this dataset.")
        
        self.num_tracers         = self.data.shape[0]
        self.samples_per_tracer  = self.data.shape[1]
        self.samples_per_tracer -= self.rollout_steps
        self.num_samples         = self.num_tracers * self.samples_per_tracer


    def __len__(self):
        return self.num_samples
    
    
    def __getitem__(self, sample_ind):
        tracer = sample_ind // self.samples_per_tracer
        start  = sample_ind % self.samples_per_tracer
        
        block = np.asarray(
            self.data[tracer, start : start + self.rollout_steps + 1, :]
        )
        
        y_init = tensor(block[0, self.n_params:], dtype=torch.float32)
        p_init = tensor(block[0, :self.n_params], dtype=torch.float32)
            
        # Stack into tensors: shape becomes [num_steps, feature_dim]
        params_tensor = tensor(block[1:, :self.n_params], dtype=torch.float32)
        target_tensor = tensor(block[1:, self.n_params:], dtype=torch.float32)
        
        initial_state = (y_init, p_init)
        rollout_sequence = (params_tensor, target_tensor)
        
        return initial_state, rollout_sequence
