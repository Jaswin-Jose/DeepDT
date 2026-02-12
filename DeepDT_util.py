import os
import numpy as np
import yaml
import torch


def load_config(cfg_path):
    with open(cfg_path, 'r') as f:
        cfg = yaml.load(f, Loader=yaml.FullLoader)
    return cfg


def augment_config(cfg):
    # Build model_path from experiment_dir if model_path is relative
    if not os.path.isabs(cfg.get("model_path", "")):
        cfg["model_path"] = os.path.join(cfg["experiment_dir"], cfg.get("model_path", "model.pth"))

    # Set sensible defaults
    defaults = {
        'num_layers': 3,
        'k_n': 16,
        'sub_sampling_ratio': [4, 4, 4],
        'use_normal': True,
        'is_training': True,
        'batch_size': 1,
        'num_workers': 0,
        'epochs': 200,
        'cuda': torch.cuda.is_available(),
        'device_ids': [0],
        'pretrained': False,
        'weight_displacement': 0.4,
        'weight_position': 0.6,
        'learning_rate': 0.001,
    }
    for k, v in defaults.items():
        if k not in cfg:
            cfg[k] = v

    return cfg


def check_config(cfg):
    # Auto-create experiment directory
    os.makedirs(cfg["experiment_dir"], exist_ok=True)
    model_dir = os.path.dirname(cfg["model_path"])
    if model_dir:
        os.makedirs(model_dir, exist_ok=True)

    return cfg






