#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Dec  7 11:05:14 2026

@author: jbrennan
"""

import numpy as np


def build_normalizer(normalization):
    
    method = normalization['method']
    training_stats = normalization['training_stats']
    
    if method == 'log_minmax':
        return LogMinMaxNormalizer(training_stats)
    
    raise ValueError(f"Unsupported normalization method: {method!r}")



class LogMinMaxNormalizer:
    
    def __init__(self, stats):
        self.stats = stats
        
        self.lower = np.concat([stats['p_min'], stats['y_min']])
        self.upper = np.concat([stats['p_max'], stats['y_max']])
        self.lower = np.log10(self.lower)
        self.upper = np.log10(self.upper)
        
        self.y_lower = np.log10(stats['y_min'])
        self.y_upper = np.log10(stats['y_max'])
    
        
    def transform(self, data):
        """
        """
        if not np.isfinite(data).all() or np.less_equal(data, 0).any():
            raise ValueError("Inputs must be finite and positive.")
        
        data  = np.log10(data)
        lower = self.lower
        upper = self.upper
        return 2.0 * (data - lower) / (upper - lower + 1e-8) - 1.0
    
    
    def inv_transform(self, data):
        """
        """
        # Make sure input has the correct number of features.
        if data.shape[-1] != self.y_lower.size:
            message = f"Expected {self.y_lower.size} species on the last axis."
            raise ValueError(message)

        lower = self.y_lower
        upper = self.y_upper
        data = (upper - lower + 1e-8) * (data + 1.0) / 2.0 + lower
        return 10**data
