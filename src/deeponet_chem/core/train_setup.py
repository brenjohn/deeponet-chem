#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Oct  7 15:31:42 2026

@author: jbrennan
"""

import json
import shutil
import tomllib
from pathlib import Path

import torch
import torch.optim as optim

from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import ConcatDataset

from .trainer import Trainer
from .deep_o_net import DeepONet
from ..variants import VARIANT_FACTORIES



def setup_train_components(train_cfg):
    """
    """
    variant = train_cfg['variant']
    variant_factory = VARIANT_FACTORIES[variant]()
    
    datasets = []
    for data_dir in train_cfg['data_dirs']:
        data_dir = Path(data_dir)
        
        with open(data_dir / 'dataset_manifest.json', 'r') as file:
            metadata = json.load(file)
            
        dataset = variant_factory.get_dataset(
            data_dir / 'train.npy',
            metadata,
            train_cfg
        )
        datasets.append(dataset)
        
    train_dataset = ConcatDataset(datasets)
    
    train_loader = DataLoader(
        train_dataset,
        batch_size = train_cfg["batch_size"],
        shuffle    = train_cfg.get("shuffle_train", True),
    )
    
    loss = variant_factory.get_loss_function()
    return train_loader, loss



def setup_validators(train_cfg):
    variant = train_cfg['variant']
    variant_factory = VARIANT_FACTORIES[variant]()
    validators = []
    
    for validator_cfg in train_cfg['validators']:
        data_dir = Path(validator_cfg['data_dir'])
        valid_data = data_dir / validator_cfg["valid_data"]
        with open(data_dir / 'dataset_manifest.json', 'r') as file:
            metadata = json.load(file)
        
        validators.append(
            variant_factory.get_validator(validator_cfg, valid_data, metadata)
        )
    
    return validators



def setup_optimizer(model, train_cfg, device):
    """
    """
    optimizer = optim.AdamW(
        model.parameters(),
        lr           = train_cfg["learning_rate"],
        weight_decay = train_cfg.get("weight_decay", 0.0),
    )
    scheduler = ReduceLROnPlateau(
        optimizer, 
        mode     = 'min', 
        factor   = 0.5, 
        patience = 5, 
        min_lr   = 1e-8
    )
    if 'optimizer_checkpoint' in train_cfg:
        optimizer_checkpoint = train_cfg['optimizer_checkpoint']
        print('Loading', optimizer_checkpoint)
        checkpoint = torch.load(optimizer_checkpoint, weights_only=False)
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    return optimizer, scheduler



def setup_model(model_cfg, train_cfg, device):
    """
    """
    if 'model_checkpoint' in train_cfg:
        checkpoint = train_cfg['model_checkpoint']
        print('Loading', checkpoint)
        model = DeepONet.load(checkpoint, device)
    else:
        model = DeepONet(**model_cfg).to(device)
    return model



def setup_trainer(paths, model_cfg, train_cfg):
    torch.set_flush_denormal(True)
    device = torch.device(
        train_cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu")
    )
    print(f"Using device: {device}")

    model                = setup_model(model_cfg, train_cfg, device)
    train_loader, loss   = setup_train_components(train_cfg)
    validators           = setup_validators(train_cfg)
    optimizer, scheduler = setup_optimizer(model, train_cfg, device)

    # Initialize Trainer and Run
    return Trainer(
        model         = model,
        optimizer     = optimizer,
        scheduler     = scheduler,
        train_loader  = train_loader,
        loss_function = loss,
        validators    = validators,
        primary_loss  = train_cfg['primary_loss'],
        device        = device,
    )    



def start_training_run(cfg_file):
    """
    """
    paths, model_cfg, train_cfg, checkpoint_dir = load_run_config(cfg_file)
    trainer = setup_trainer(paths, model_cfg, train_cfg)

    print(f"Starting training for {train_cfg['num_epochs']} epochs...")
    trainer.run(
        num_epochs = train_cfg["num_epochs"], 
        save_path  = checkpoint_dir
    )



def load_run_config(cfg_file):
    """Reads the training config file, creates the output directory, copies
    the config file and returns its contents.
    """
    with open(cfg_file, "rb") as f:
        cfg = tomllib.load(f)
        
    paths     = cfg["paths"]
    model_cfg = cfg["model"]
    train_cfg = cfg["training"]
        
    out_dir = Path(paths.get("output_dir", "."))
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(cfg_file, out_dir / 'config_used.toml')
    
    checkpoint_dir = out_dir / "checkpoints"
    return paths, model_cfg, train_cfg, Path(checkpoint_dir)
    