# Copyright (c) MONAI Consortium
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations
import random
import cv2
import argparse
import json
import logging
import os
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from monai.networks.utils import copy_model_state
import torch.distributed as dist
from tqdm import tqdm
from monai.data import DataLoader
from monai.networks.schedulers import RFlowScheduler
from monai.networks.schedulers.ddpm import DDPMPredictionType
from torch.amp import autocast
from torch.nn.parallel import DistributedDataParallel
import nibabel as nib
from finediff.models.controlnet_maisi import ControlNetMaisi
from monai.bundle import ConfigParser
from finediff.diff_model_setting import initialize_distributed, load_config, setup_logging


def define_instance(args, instance_def_key: str):
    """
    Define and instantiate an object based on the provided arguments and instance definition key.

    This function uses a ConfigParser to parse the arguments and instantiate an object
    defined by the instance_def_key.

    Args:
        args: An object containing the arguments to be parsed.
        instance_def_key (str): The key used to retrieve the instance definition from the parsed content.

    Returns:
        The instantiated object as defined by the instance_def_key in the parsed configuration.
    """
    parser = ConfigParser(vars(args))
    parser.parse(True)
    return parser.get_parsed_content(instance_def_key, instantiate=True)

def load_unet(args: argparse.Namespace, device: torch.device) -> tuple[torch.nn.Module, dict]:
    """
    Load the UNet model and checkpoint information.

    Args:
        args (argparse.Namespace): Configuration arguments.
        device (torch.device): Device to load the model on.

    Returns:
        tuple[torch.nn.Module, dict]: Loaded UNet model and checkpoint information.
    """
    unet = define_instance(args, "diffusion_unet_def").to(device)
    unet = torch.nn.SyncBatchNorm.convert_sync_batchnorm(unet)

    scale_factor = 1

    if dist.is_initialized():
        unet = DistributedDataParallel(unet, device_ids=[device], find_unused_parameters=True)

    
    if args.trained_unet_path is None:
        raise ValueError('No trained_unet_path defined.')
    else:
        checkpoint_unet = torch.load(f"{args.trained_unet_path}", map_location=device, weights_only=False)
        scale_factor = checkpoint_unet['scale_factor']
        if dist.is_initialized():
            unet.module.load_state_dict(checkpoint_unet["unet_state_dict"], strict=True)
        else:
            unet.load_state_dict(checkpoint_unet["unet_state_dict"], strict=True)
    
    for param in unet.parameters():
        param.requires_grad = False

    return unet, scale_factor


def load_controlnet(args: argparse.Namespace, device: torch.device, unet, use_cond_embedding:bool) -> tuple[torch.nn.Module, dict]:
    """
    Load the UNet model and checkpoint information.

    Args:
        args (argparse.Namespace): Configuration arguments.
        device (torch.device): Device to load the model on.

    Returns:
        tuple[torch.nn.Module, dict]: Loaded UNet model and checkpoint information.
    """

    cn_def = args.controlnet_def 

    controlnet = ControlNetMaisi(
        spatial_dims=args.spatial_dims,
        in_channels=args.latent_channels,
        num_res_blocks=cn_def["num_res_blocks"],
        num_channels=cn_def["num_channels"],
        attention_levels=cn_def["attention_levels"],
        norm_num_groups=32,
        norm_eps=1e-6,
        resblock_updown=cn_def["resblock_updown"],
        num_head_channels=cn_def["num_head_channels"],
        with_conditioning=False,
        transformer_num_layers=1,
        cross_attention_dim=None,
        num_class_embeds=cn_def["num_class_embeds"],
        upcast_attention=False,
        conditioning_embedding_in_channels=cn_def["conditioning_embedding_in_channels"],
        conditioning_embedding_num_channels=cn_def["conditioning_embedding_num_channels"],
        use_checkpointing=True,
        include_fc=cn_def["include_fc"],
        use_combined_linear=False,
        use_flash_attention=cn_def["use_flash_attention"],
        use_cond_embedding = use_cond_embedding
    )
    controlnet = controlnet.to(device)
    controlnet = torch.nn.SyncBatchNorm.convert_sync_batchnorm(controlnet)
    copy_model_state(controlnet, unet.state_dict())

    if dist.is_initialized():
        controlnet = DistributedDataParallel(controlnet, device_ids=[device], find_unused_parameters=True)
   
    checkpoint_unet = torch.load(f"{args.existing_ckpt_filepath}", map_location=device, weights_only=False)
    if dist.is_initialized():
        controlnet.module.load_state_dict(checkpoint_unet["controlnet_state_dict"], strict=True)
    else:
        controlnet.load_state_dict(checkpoint_unet["controlnet_state_dict"], strict=True)
        
        # Load checkpoint information
    for param in controlnet.parameters():
        param.requires_grad = True

    return controlnet


def test_model(
    unet: torch.nn.Module,
    controlnet: torch.nn.Module,
    data,
    scale_factor: torch.Tensor,
    noise_scheduler: torch.nn.Module,
    num_train_timesteps: int,
    sampling_steps: int,
    device: torch.device,
    amp: bool = True,
) -> dict:
    """
    Test the model and compute metrics.
    
    Returns:
        dict: Dictionary containing average metrics and per-sample results
    """
    
    # Set models to eval mode
    unet.eval()
    controlnet.eval()
    
    # Check model configuration
    include_body_region = unet.module.include_top_region_index_input if dist.is_initialized() else unet.include_top_region_index_input
    include_modality = (unet.module.num_class_embeds if dist.is_initialized() else unet.num_class_embeds) is not None
    
    # Helper function to get timesteps for inference
    def get_timesteps(t_start: int, num_steps: int) -> torch.Tensor:
        """Generate timesteps for diffusion inference."""
        raw = torch.linspace(t_start, 0, steps=num_steps, device=device)
        ts = torch.unique_consecutive(raw.round().to(torch.long))
        if ts[0] != t_start:
            ts = torch.cat([torch.tensor([t_start], device=device), ts])
        if ts[-1] != 0:
            ts = torch.cat([ts, torch.tensor([0], device=device)])
        
        if hasattr(noise_scheduler, "set_timesteps"):
            try:
                noise_scheduler.set_timesteps(int(ts.numel()))
            except TypeError:
                pass
        return ts
    
    num_infer_steps = num_train_timesteps
    
    test_data = data
    
    # Load data
    images = test_data["image_original"].to(device)
    images = images * scale_factor
    
    bbm_output = test_data["bbm_output"].to(device)
    bbm_output = bbm_output * scale_factor
    
    spacing_tensor = test_data["spacing"].to(device)
    
    if include_body_region:
        top_region_index_tensor = test_data["top_region_index"].to(device)
        bottom_region_index_tensor = test_data["bottom_region_index"].to(device)
    
    if include_modality:
        modality_tensor = torch.ones((len(images),), dtype=torch.long).to(device)
    
    # Use torch.no_grad() to prevent gradient computation during inference
    with torch.no_grad():
        with autocast("cuda", enabled=amp):
            # Start from pure noise
            latents = torch.randn_like(images)
            
            # Setup timesteps for denoising
            T = getattr(getattr(noise_scheduler, "config", noise_scheduler), "num_train_timesteps", num_train_timesteps)
            t_start = min(num_infer_steps, T - 1)
            timesteps = get_timesteps(t_start, sampling_steps)
            
            # Initial timestep
            t_star = torch.full((1,), t_start, device=device, dtype=torch.long)
            
            # Denoising loop with tqdm progress bar
            for i, t in enumerate(tqdm(timesteps, desc="Denoising steps", leave=True)):
                
                t_batch = torch.minimum(t_star, t.expand_as(t_star))
                
                # Get controlnet output
                controlnet_inputs = {
                    "x": latents,
                    "timesteps": t_batch,
                    "controlnet_cond": bbm_output,
                }
                if include_modality:
                    controlnet_inputs["class_labels"] = modality_tensor
                
                down_block_res_samples, mid_block_res_sample = controlnet(**controlnet_inputs)
                
                # Get UNet prediction
                unet_inputs = {
                    "x": latents,
                    "timesteps": t_batch,
                    "spacing_tensor": spacing_tensor,
                    "down_block_additional_residuals": down_block_res_samples,
                    "mid_block_additional_residual": mid_block_res_sample,
                }
                
                if include_body_region:
                    unet_inputs.update({
                        "top_region_index_tensor": top_region_index_tensor,
                        "bottom_region_index_tensor": bottom_region_index_tensor,
                    })
                
                if include_modality:
                    unet_inputs["class_labels"] = modality_tensor
                
                model_output = unet(**unet_inputs)
                
                # Step through the scheduler
                if "RFlowScheduler" in type(noise_scheduler).__name__:
                    next_t = timesteps[i + 1] if i + 1 < timesteps.numel() else torch.tensor(0, device=device)
                    latents, _ = noise_scheduler.step(model_output, t_batch, latents, next_t)
                else:
                    latents, _ = noise_scheduler.step(model_output, t_batch, latents)
                
                # Detach latents to prevent graph accumulation
                latents = latents.detach()
                
                # Clear intermediate tensors that are no longer needed
                del model_output
                del down_block_res_samples
                del mid_block_res_sample
                
                # Periodically clear GPU cache (every 10 steps or adjust as needed)
                if i % 10 == 0:
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
            
            # Scale back and normalize to [0, 1]
            generated = latents / scale_factor
            images = images / scale_factor
            
            # Final cache clear
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            return generated, images

    

def diff_model_infer(
    data,
    model_config_path: str,
    model_def_path: str,
    test_ckpt_filepath: str,
    trained_unet_path: str,
    num_sampling_steps: int,
    gpu: int = 1,
    amp: bool = True,
    use_cond_embedding: bool = False
) -> None:
    """
    Main function to test a trained diffusion model.
    
    Args:
        env_config_path (str): Path to the environment configuration file.
        model_config_path (str): Path to the model configuration file.
        model_def_path (str): Path to the model definition file.
        test_ckpt_filepath (str): Path to the trained model checkpoint to test.
        num_gpus (int): Number of GPUs to use for testing.
        amp (bool): Use automatic mixed precision.
        output_dir (str): Directory to save test results and outputs.
        save_outputs (bool): Whether to save generated volumes as NIfTI files.
    """
    args = load_config(model_config_path, model_def_path)
    args.existing_ckpt_filepath = test_ckpt_filepath
    args.trained_unet_path = trained_unet_path

    device = f"cuda:{gpu}"



    # Load models
    unet, scale_factor = load_unet(args, device)
    controlnet = load_controlnet(args, device, unet, use_cond_embedding=use_cond_embedding)
    

    
    
    # Initialize noise scheduler
    noise_scheduler = define_instance(args, "noise_scheduler")
    
    
    # Run testing
    results = test_model(
        unet=unet,
        controlnet=controlnet,
        data=data,
        scale_factor=scale_factor,
        noise_scheduler=noise_scheduler,
        num_train_timesteps=args.noise_scheduler["num_train_timesteps"],
        sampling_steps=num_sampling_steps,
        device=device,
        amp=amp,
    )
    
    return results
