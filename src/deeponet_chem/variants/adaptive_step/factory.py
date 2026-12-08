#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Oct 31 13:36:00 2026

@author: jbrennan
"""

from .dataset import OneStepTracerDataset
from .validators import VALIDATORS
from .loss import OneStepLoss


class OneStepFactory:
    
    def __init__(self):
        pass
    
    
    def get_dataset(self, data_path, metadata, train_cfg):
        return OneStepTracerDataset(data_path, metadata['source'])
    
    
    def get_validator(self, validator_cfg, valid_data, metadata):
        constructor = VALIDATORS[validator_cfg['type']]
        return constructor(valid_data, metadata['source'])
    
    
    def get_loss_function(self):
        return OneStepLoss()
