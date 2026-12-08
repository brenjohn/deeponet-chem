#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Oct 31 13:12:03 2026

@author: jbrennan
"""

from .dataset import RolloutDataset
from .validators import VALIDATORS
from .loss import RolloutLoss 


class FixedStepFactory:
    
    def __init__(self):
        pass
    
    
    def get_dataset(self, data_path, metadata, train_cfg):
        rollout_steps = train_cfg.get('rollout_steps', 5)
        n_params = metadata['source']['n_params']
        return RolloutDataset(data_path, n_params, rollout_steps)
    
    
    def get_validator(self, validator_cfg, valid_data, metadata):
        validator_type = validator_cfg['type']
        constructor = VALIDATORS[validator_type]
        n_params = metadata['source']['n_params']
        return constructor(valid_data, n_params, **validator_cfg)
    
    
    def get_loss_function(self):
        return RolloutLoss()