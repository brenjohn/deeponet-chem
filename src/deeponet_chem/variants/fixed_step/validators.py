#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Oct 11 17:16:36 2026

@author: jbrennan
"""

import torch
import numpy as np

from torch.utils.data import Subset
from torch.utils.data import DataLoader
from .dataset import RolloutDataset



class RolloutValidator:
    """
    """
    
    def __init__(
            self, 
            valid_data_path, 
            n_params,
            name,
            rollout_steps = 0,
            max_samples = None,
            **kwargs
        ):
        self.valid_data_path = valid_data_path
        self.name            = name
        self.rollout_steps   = rollout_steps

        valid_dataset = RolloutDataset(
            dataset_path  = valid_data_path,
            n_params      = n_params,
            rollout_steps = self.rollout_steps
        )
        
        # Cap the number of samples used.
        if max_samples is not None:
            if max_samples < 1:
                raise ValueError("max_samples must be positive.")
            if max_samples < len(valid_dataset):
                rng = np.random.default_rng(42)
                indices = rng.choice(
                    len(valid_dataset), size=max_samples, replace=False
                )
                valid_dataset = Subset(valid_dataset, indices.tolist())
        
        self.data_loader = DataLoader(
            valid_dataset,
            batch_size = 256,
            shuffle    = False,
        )
        
        self.num_batches = len(self.data_loader)
    
    
    def validate(self, model, device):
        """
        """
        loss_monitor = LossMonitor(self.num_batches, self.name)
        
        with torch.no_grad():
            for batch in self.data_loader:
                initial_state, rollout_sequence = batch
                u = initial_state[0].to(device)
                p = initial_state[1].to(device)
                
                batch_size = u.shape[0]
                loss_monitor.batch_starting(batch_size)
                
                params_tensor, target_tensor = rollout_sequence
                
                num_steps = params_tensor.shape[1]
                for step in range(num_steps):
                    y_pred = model(u, p)
                    y_targ = target_tensor[:, step, :].to(device)
                    
                    loss_monitor.record(y_pred, y_targ)
                    
                    p = params_tensor[:, step, :].to(device)
                    u = y_pred
                    
                loss_monitor.batch_ending()
        
        return loss_monitor.report()

    
    
class LossMonitor:
    """Accumulates per-rollout losses over the validation set.
    
    The loss of a rollout is the MSE averaged over species and rollout steps.
    Besides the mean over rollouts, the median and 95th percentile are reported
    so that a few badly diverging tracers do not hide the behaviour of the
    typical tracer.
    """
    
    def __init__(self, num_batches, name):
        self.num_batches  = num_batches
        self.name         = name
        self.num_rollouts = 0
        self.curr_batch   = 0
        
        self.rollout_losses = []
        self.l_inf = 0.0
    
    
    def batch_starting(self, batch_size):
        self.num_rollouts += batch_size
        self.running_l2 = 0.0
        self.num_steps = 0
    
    
    def record(self, y_pred, y_targ):
        self.num_steps += 1
        # Per-rollout MSE (mean over species) for this step: [batch].
        self.running_l2 = self.running_l2 + ((y_pred - y_targ)**2).mean(dim=1)
        
        l_inf = torch.max(torch.abs(y_pred - y_targ)).item()
        if l_inf != l_inf:      # NaN: a diverged rollout, count as infinite.
            l_inf = float('inf')
        if l_inf > self.l_inf:
            self.l_inf = l_inf
    
    
    def batch_ending(self):
        self.rollout_losses.append((self.running_l2 / self.num_steps).cpu())
        self.curr_batch += 1
        
        curr_batch = self.curr_batch
        if (curr_batch % 2 == 0):
            running = torch.cat(self.rollout_losses).mean().item()
            message = f'\r[Valid batch {self.curr_batch}/{self.num_batches}]'
            message += f'[L2 = {running:0.4e}]'
            message += f'[L_inf = {self.l_inf:0.4e}]'
            print(message, end='')
    
    
    def report(self):
        print('\r', end='')
        
        losses = torch.cat(self.rollout_losses).double()
        
        # Diverged rollouts can give NaN/inf losses. torch.median and 
        # torch.quantile return NaN if any element is NaN, so treat non-finite 
        # losses as +inf, which sorts last and leaves the robust statistics of 
        # the healthy tracers intact.
        losses  = torch.nan_to_num(losses, nan=float('inf'))
        average = losses.mean().item()
        median  = losses.median().item()
        p95     = torch.quantile(losses, 0.95, interpolation='higher').item()
        
        name = self.name
        valid_message  = f"\n[{name} average: {average:.3e}]"
        valid_message += f"[{name} median: {median:.3e}]"
        valid_message += f"[{name} p95: {p95:.3e}]"
        valid_metadata = {
            name + '_average_loss' : average,
            name + '_median_loss'  : median,
            name + '_p95_loss'     : p95,
            name + '_max_loss'     : self.l_inf,
        }
        return valid_metadata, valid_message



VALIDATORS = {
    'Rollout' : RolloutValidator
}