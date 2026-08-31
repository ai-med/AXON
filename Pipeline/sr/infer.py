import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import numpy as np
import torch
import yaml
import sys
from pathlib import Path

# Reuse the SR stage's network definition instead of shipping a copy.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "SR"))
import RRDBNet_arch as arch
import argparse
import omegaconf.dictconfig
from torch.amp import autocast 
import torch.nn.functional as F
from tqdm import tqdm
import nibabel as nib
from pathlib import Path


def dict2namespace(config):
    namespace = argparse.Namespace()
    for key, value in config.items():
        if isinstance(value, dict) or isinstance(value, omegaconf.dictconfig.DictConfig):
            new_value = dict2namespace(value)
        else:
            new_value = value
        setattr(namespace, key, new_value)
    return namespace


def load_model_for_inference(config, sr_ckpt, device):
    """Load trained model for inference"""
    model = arch.RRDBNet(1, 1, config.nf, config.num_rrdba, gc=32).to(device)
    
    # Load checkpoint
    checkpoint_path = sr_ckpt
    assert os.path.isfile(checkpoint_path), f"Checkpoint not found at {checkpoint_path}"
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    return model



def inference(config_path, sr_ckpt, device, input_tensor):
    """
    Run inference on all NIfTI files in source folder
    
    Args:
        config: Configuration namespace
    """

    # Load config
    with open(config_path, 'r') as f:
        dict_config = yaml.load(f, Loader=yaml.FullLoader)
    
    config = dict2namespace(dict_config)
    
    config.device = device
    config.type = "fp16"

    
    
    # Load model
    model = load_model_for_inference(config, sr_ckpt, device)
    
    
    with torch.no_grad():
        # Forward pass through model
        with autocast(enabled=True, device_type=device.type):
            output = model(input_tensor).clamp_(0, 1)
                
            torch.cuda.empty_cache()

            return output
                


