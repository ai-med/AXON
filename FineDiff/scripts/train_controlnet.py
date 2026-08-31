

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
import cv2
import argparse
import json
import logging
import os
from scripts.evaluation.ssim import ssim3D 
import shutil
from datetime import datetime
from pathlib import Path
import numpy as np
import monai
import torch
from monai.networks.utils import copy_model_state
import torch.distributed as dist
from tqdm import tqdm
from monai.data import DataLoader, partition_dataset
from monai.networks.schedulers import RFlowScheduler
from monai.networks.schedulers.ddpm import DDPMPredictionType
from monai.transforms import Compose
from monai.utils import first
from torch.amp import GradScaler, autocast
from torch.nn.parallel import DistributedDataParallel
from scripts.models.controlnet_maisi import ControlNetMaisi
import inspect

# Add imports for logging
try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False
    
try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_AVAILABLE = True
except ImportError:
    TENSORBOARD_AVAILABLE = False

from .diff_model_setting import initialize_distributed, load_config, setup_logging
from .utils import define_instance, prepare_controlnet_dataloader, check_body_region_disabled 
from .custom_loader import LoadTiffImaged

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.config import load_common_config, datalist_path
from common.config import hu_range as common_hu_range
from common.config import wandb_project as common_wandb_project
from common.config import wandb_enabled as common_wandb_enabled
from common.config import tensorboard_enabled as common_tensorboard_enabled


def load_filenames(data_list_path: str) -> list:
    """
    Load filenames from the JSON data list.

    Args:
        data_list_path (str): Path to the JSON data list file.

    Returns:
        list: List of filenames.
    """
    with open(data_list_path, "r") as file:
        json_data = json.load(file)
    filenames_train = json_data["training"]
    return [_item["image"].replace(".nii.gz", "_emb.nii.gz") for _item in filenames_train]


def load_checkpoint_info(checkpoint_path: str, logger: logging.Logger) -> dict:
    """
    Load checkpoint information with proper defaults for missing fields.
    Now includes learning rate state.
    
    Args:
        checkpoint_path (str): Path to checkpoint file.
        logger (logging.Logger): Logger for logging information.
        
    Returns:
        dict: Dictionary containing checkpoint information with defaults.
    """
    try:
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
        logger.info(f"Loaded checkpoint from: {checkpoint_path}")
        
        # Extract information with proper defaults
        checkpoint_info = {
            'epoch': checkpoint.get('epoch', 0),
            'global_step': checkpoint.get('global_step', 0),
            'train_loss': checkpoint.get('train_loss', checkpoint.get('loss', float('inf'))),
            'val_l1_loss': checkpoint.get('val_l1_loss', None),
            'val_l2_loss': checkpoint.get('val_l2_loss', None),
            'best_psnr': checkpoint.get('best_psnr', 0),
            'val_psnr': checkpoint.get('val_psnr', 0),
            'val_ssim': checkpoint.get('val_ssim', 0),
            'best_epoch': checkpoint.get('best_epoch', -1),
            'checkpoint_type': checkpoint.get('checkpoint_type', 'unknown'),
            'num_train_timesteps': checkpoint.get('num_train_timesteps', None),
            'learning_rate': checkpoint.get('learning_rate', None),
            'optimizer_state_dict': checkpoint.get('optimizer_state_dict', None),
            'lr_scheduler_state_dict': checkpoint.get('lr_scheduler_state_dict', None),
        }
        
        # Log loaded information
        logger.info(f"Checkpoint info - Epoch: {checkpoint_info['epoch']}, Global step: {checkpoint_info['global_step']}")
        logger.info(f"Train loss: {checkpoint_info['train_loss']:.4f}")
        if checkpoint_info['learning_rate'] is not None:
            logger.info(f"Learning rate: {checkpoint_info['learning_rate']:.12f}")
        if checkpoint_info['val_l2_loss'] is not None:
            logger.info(f"Validation L1: {checkpoint_info['val_l1_loss']:.4f}, L2: {checkpoint_info['val_l2_loss']:.4f}")
        if checkpoint_info['best_psnr'] is not None:
            logger.info(f"Best val PSNR: {checkpoint_info['best_psnr']:.4f}")
        
        return checkpoint_info
        
    except Exception as e:
        logger.warning(f"Could not load checkpoint info from {checkpoint_path}: {e}")
        logger.info("Using default checkpoint information")
        return {
            'epoch': 0,
            'global_step': 0,
            'train_loss': float('inf'),
            'val_l1_loss': None,
            'val_l2_loss': None,
            'best_val_l2_loss': float('inf'),
            'best_epoch': -1,
            'checkpoint_type': 'none',
            'scale_factor': None,
            'num_train_timesteps': None,
            'learning_rate': None,
            'optimizer_state_dict': None,
            'lr_scheduler_state_dict': None,
        }


def load_controlnet(args: argparse.Namespace, device: torch.device, logger: logging.Logger, unet) -> tuple[torch.nn.Module, dict]:
    """
    Load the UNet model and checkpoint information.

    Args:
        args (argparse.Namespace): Configuration arguments.
        device (torch.device): Device to load the model on.
        logger (logging.Logger): Logger for logging information.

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
        use_cond_embedding = False
    )
    controlnet = controlnet.to(device)
    controlnet = torch.nn.SyncBatchNorm.convert_sync_batchnorm(controlnet)
    copy_model_state(controlnet, unet.state_dict())

    if dist.is_initialized():
        controlnet = DistributedDataParallel(controlnet, device_ids=[device], find_unused_parameters=True)

    checkpoint_info = {
        'epoch': 0,
        'global_step': 0,
        'train_loss': float('inf'),
        'val_l1_loss': None,
        'val_l2_loss': None,
        'val_psnr': None,
        'val_ssim': None,
        'best_psnr': 0.0,
        'best_epoch': -1,
        'checkpoint_type': 'none',
        'scale_factor': None,
        'num_train_timesteps': None,
        'learning_rate': None,
        'optimizer_state_dict': None,
        'lr_scheduler_state_dict': None,
    }

    if args.existing_ckpt_filepath is None:
        logger.info("Training controlnet from scratch.")
    else:
        checkpoint_unet = torch.load(f"{args.existing_ckpt_filepath}", map_location=device, weights_only=False)
        if dist.is_initialized():
            controlnet.module.load_state_dict(checkpoint_unet["controlnet_state_dict"], strict=True)
        else:
            controlnet.load_state_dict(checkpoint_unet["controlnet_state_dict"], strict=True)
        logger.info(f"Pretrained controlnet checkpoint {args.existing_ckpt_filepath} loaded.")
        
        # Load checkpoint information
        checkpoint_info = load_checkpoint_info(args.existing_ckpt_filepath, logger)

    for param in controlnet.parameters():
        param.requires_grad = True

    return controlnet, checkpoint_info


def load_unet(args: argparse.Namespace, device: torch.device, logger: logging.Logger) -> tuple[torch.nn.Module, dict]:
    """
    Load the UNet model and checkpoint information.

    Args:
        args (argparse.Namespace): Configuration arguments.
        device (torch.device): Device to load the model on.
        logger (logging.Logger): Logger for logging information.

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
        logger.info(f"Pretrained checkpoint {args.trained_unet_path} loaded.")
    
    for param in unet.parameters():
        param.requires_grad = False

    return unet, scale_factor


def calculate_scale_factor(train_loader: DataLoader, device: torch.device, logger: logging.Logger) -> torch.Tensor:
    """
    Calculate the scaling factor for the dataset.

    Args:
        train_loader (DataLoader): Data loader for training.
        device (torch.device): Device to use for calculation.
        logger (logging.Logger): Logger for logging information.

    Returns:
        torch.Tensor: Calculated scaling factor.
    """
    check_data = first(train_loader)
    z = check_data["image"].to(device)
    scale_factor = 1 / torch.std(z)
    logger.info(f"Scaling factor set to {scale_factor}.")

    if dist.is_initialized():
        dist.barrier()
        dist.all_reduce(scale_factor, op=torch.distributed.ReduceOp.AVG)
    logger.info(f"scale_factor -> {scale_factor}.")
    return scale_factor


def create_optimizer(model: torch.nn.Module, lr: float) -> torch.optim.Optimizer:
    """
    Create optimizer for training.

    Args:
        model (torch.nn.Module): Model to optimize.
        lr (float): Learning rate.

    Returns:
        torch.optim.Optimizer: Created optimizer.
    """
    return torch.optim.Adam(params=model.parameters(), lr=lr)


def create_lr_scheduler(optimizer: torch.optim.Optimizer, total_steps: int) -> torch.optim.lr_scheduler.PolynomialLR:
    """
    Create learning rate scheduler.

    Args:
        optimizer (torch.optim.Optimizer): Optimizer to schedule.
        total_steps (int): Total number of training steps.

    Returns:
        torch.optim.lr_scheduler.PolynomialLR: Created learning rate scheduler.
    """
    return torch.optim.lr_scheduler.PolynomialLR(optimizer, total_iters=total_steps, power=2.0)


def prepare_wandb_images(generated, reference, bbm_output, max_samples=1):
    """
    Prepare images for wandb logging by selecting middle slices and converting to numpy.
    
    Args:
        generated: Generated images tensor [N, 1, H, W, D]
        reference: Reference images tensor [N, 1, H, W, D]  
        bbm_output: BBM output tensor [N, 1, H', W', D'] (may be different size)
        max_samples: Maximum number of samples to log
    
    Returns:
        List of wandb.Image objects
    """
    wandb_images = []
    
    # Take only the first few samples to avoid overwhelming logs
    num_samples = min(max_samples, generated.shape[0])
    
    for i in range(num_samples):
        # Get middle slice from depth dimension
        gen_img = generated[i, 0].detach().cpu().numpy()
        ref_img = reference[i, 0].detach().cpu().numpy()
        bbm_img = bbm_output[i, 0].detach().cpu().numpy() if bbm_output is not None else None
        
        # Select middle slice
        mid_slice = gen_img.shape[-1] // 2
        gen_slice = gen_img[:, :, mid_slice]
        ref_slice = ref_img[:, :, mid_slice]
        
        # Handle BBM slice with potential size mismatch
        bbm_slice = None
        if bbm_img is not None:
            bbm_mid_slice = bbm_img.shape[-1] // 2
            bbm_slice_orig = bbm_img[:, :, bbm_mid_slice]
            
            # Resize BBM slice to match generated/reference dimensions
            target_height, target_width = gen_slice.shape
            if bbm_slice_orig.shape != (target_height, target_width):
                bbm_slice = cv2.resize(bbm_slice_orig, (target_width, target_height))
            else:
                bbm_slice = bbm_slice_orig
        
        # Normalize to [0, 1] for display
        gen_slice = (gen_slice - gen_slice.min()) / (gen_slice.max() - gen_slice.min() + 1e-8)
        ref_slice = (ref_slice - ref_slice.min()) / (ref_slice.max() - ref_slice.min() + 1e-8)
        if bbm_slice is not None:
            bbm_slice = (bbm_slice - bbm_slice.min()) / (bbm_slice.max() - bbm_slice.min() + 1e-8)
        
        # Create composite image showing all three
        if bbm_slice is not None:
            # Stack horizontally: BBM | Reference | Generated
            composite = np.concatenate([bbm_slice, ref_slice, gen_slice], axis=1)
            caption = f"Sample {i+1}: BBM Input | Ground Truth | Generated"
        else:
            # Stack horizontally: Reference | Generated
            composite = np.concatenate([ref_slice, gen_slice], axis=1)
            caption = f"Sample {i+1}: Ground Truth | Generated"
        
        # Add to wandb images
        wandb_images.append(wandb.Image(
            composite, 
            caption=caption
        ))
    
    return wandb_images


import torch
import numpy as np
import nibabel as nib

def save_tensor_as_nifti(
    vol_5d: torch.Tensor,
    out_path: str,
    spacing=(1.0, 1.0, 1.0),
    origin=(0.0, 0.0, 0.0),
    direction: np.ndarray | None = None
):
    """
    Save a 5D torch tensor shaped [1, 1, D, H, W] as a NIfTI file.

    Args:
        vol_5d: torch.Tensor with shape [1, 1, D, H, W] or [D, H, W].
        out_path: output .nii or .nii.gz path.
        spacing: voxel size along (D, H, W) axes, e.g., (dz, dy, dx).
        origin: world-coordinate origin for the first voxel (z, y, x).
        direction: optional 3x3 direction/orientation matrix. If None, uses identity.
    """
    # Accept [D, H, W] too
    if vol_5d.ndim == 5:
        assert vol_5d.shape[0] == 1 and vol_5d.shape[1] == 1, \
            f"Expected [1,1,D,H,W], got {tuple(vol_5d.shape)}"
        vol = vol_5d.squeeze(0).squeeze(0)
    elif vol_5d.ndim == 3:
        vol = vol_5d
    else:
        raise ValueError(f"Expected 5D [1,1,D,H,W] or 3D [D,H,W], got {vol_5d.ndim}D.")

    # Move to CPU numpy, float32
    vol_np = vol.detach().cpu().to(torch.float32).numpy()

    # Build affine (voxel -> world). Keep axis order aligned with vol_np: (D,H,W) ~ (z,y,x)
    if direction is None:
        direction = np.eye(3, dtype=np.float64)
    direction = np.asarray(direction, dtype=np.float64)
    if direction.shape != (3, 3):
        raise ValueError("direction must be a 3x3 matrix.")

    dz, dy, dx = spacing
    affine = np.eye(4, dtype=np.float64)
    # Scale columns by voxel spacing
    affine[:3, :3] = direction @ np.diag([dz, dy, dx])
    affine[:3, 3] = np.asarray(origin, dtype=np.float64)

    img = nib.Nifti1Image(vol_np, affine)
    # Optional: set datatype explicitly (helps some toolchains)
    img.set_data_dtype(np.float32)

    nib.save(img, out_path)

def to_pm1_global(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    Scale the entire tensor globally to [-1, 1].
    If x is constant, returns zeros.
    """
    x = x.float()
    xmin = x.amin()
    xmax = x.amax()
    den = xmax - xmin
    return torch.where(den > 0, 2.0 * (x - xmin) / (den + eps) - 1.0, torch.zeros_like(x))

def psnr_nd(
    img1: torch.Tensor,
    img2: torch.Tensor,
    first_dim_is_batch: bool = False,
    max_val = 1.0,
    eps: float = 1e-10,
) -> torch.Tensor:
    """
    Compute PSNR between img1 and img2 for arbitrary shapes.

    Args:
        img1, img2: Tensors of the same shape (or same shape except different batch size when first_dim_is_batch=True).
        first_dim_is_batch: If True, compute MSE over all dims except the first; return per-sample PSNR [N].
                            If False, compute over all dims; return a scalar PSNR.
        max_val: Peak signal value:
                 - float/tensor (e.g., 1.0 or 255.0) -> use as MAX_I
                 - None -> use dynamic range of the inputs (max - min) per-sample (or global if no batch)
        eps: Small value to avoid log of zero.

    Returns:
        torch.Tensor: PSNR (scalar if first_dim_is_batch=False, else shape [N]).
    """
    if img1.dtype != torch.float32 and img1.dtype != torch.float64:
        img1 = img1.float()
    if img2.dtype != torch.float32 and img2.dtype != torch.float64:
        img2 = img2.float()

    if first_dim_is_batch:
        # allow different batch sizes; align to the smaller
        n1, n2 = img1.shape[0], img2.shape[0]
        n = min(n1, n2)
        img1 = img1[:n]
        img2 = img2[:n]
        # all non-batch dims must match
        if img1.shape[1:] != img2.shape[1:]:
            raise ValueError(f"Non-batch shapes must match, got {img1.shape[1:]} vs {img2.shape[1:]}")
        reduce_dims = tuple(range(1, img1.ndim))
    else:
        if img1.shape != img2.shape:
            raise ValueError(f"Shapes must match, got {img1.shape} vs {img2.shape}")
        reduce_dims = tuple(range(img1.ndim))

    mse = torch.mean((img1 - img2) ** 2, dim=reduce_dims)

    # Determine MAX_I (vmax)
    if max_val is None:
        # dynamic range (max - min) computed consistently with the reduction
        data_max = torch.maximum(img1, img2).amax(dim=reduce_dims)
        data_min = torch.minimum(img1, img2).amin(dim=reduce_dims)
        vmax = (data_max - data_min).clamp_min(eps)
    else:
        vmax = torch.as_tensor(max_val, dtype=img1.dtype, device=img1.device)

    # PSNR = 20*log10(MAX_I) - 10*log10(MSE)
    # handle perfect matches (MSE=0) -> +inf
    psnr_val = torch.where(
        mse > 0,
        20.0 * torch.log10(vmax) - 10.0 * torch.log10(mse + eps),
        torch.full_like(mse, float("inf"))
    )
    return psnr_val


def validate_one_epoch(
    epoch: int,
    unet: torch.nn.Module,
    controlnet: torch.nn.Module,
    number_validation_samples: int,
    val_loader: DataLoader,
    scale_factor: torch.Tensor,
    noise_scheduler: torch.nn.Module,
    num_train_timesteps: int,
    device: torch.device,
    logger: logging.Logger,
    local_rank: int,
    amp: bool = True,
    wandb_enabled : bool = False,
    current_global_step: int = None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Validate the model for one epoch.

    Args:
        epoch (int): Current epoch number.
        unet (torch.nn.Module): UNet model.
        controlnet (torch.nn.Module): controlnet model.
        x_ray_encoder (torch.nn.Module): x_ray_encoder model.
        number_validation_samples (int): number of samples from val_loader which should be used for validation
        val_loader (DataLoader): Data loader for validation.
        scale_factor (torch.Tensor): Scaling factor.
        noise_scheduler (torch.nn.Module): Noise scheduler.
        num_train_timesteps (int): Number of training timesteps.
        device (torch.device): Device to use for validation.
        logger (logging.Logger): Logger for logging information.
        local_rank (int): Local rank for distributed training.
        amp (bool): Use automatic mixed precision training.

    Returns:
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]: PSNR, SSIM, L1 and L2 validation losses.
    """
    import random
    
    # Set models to eval mode
    unet.eval()
    controlnet.eval()
    
    # Check for distributed training
    include_body_region = unet.module.include_top_region_index_input if dist.is_initialized() else unet.include_top_region_index_input
    include_modality = (unet.module.num_class_embeds if dist.is_initialized() else unet.num_class_embeds) is not None
    
    if local_rank == 0:
        logger.info(f"Starting validation for epoch {epoch + 1}")
    
    # Calculate total validation dataset size
    total_val_samples = len(val_loader.dataset)
    
    # Create random indices if number_validation_samples is smaller than total dataset
    if number_validation_samples < total_val_samples:
        # Set random seed for reproducibility across distributed processes
        random.seed(42)
        random_indices = set(random.sample(range(total_val_samples), number_validation_samples))
        if local_rank == 0:
            logger.info("Sample indices: %s", ", ".join(map(str, sorted(random_indices))))
            logger.info(f"Randomly sampling {number_validation_samples} out of {total_val_samples} validation samples")
    else:
        random_indices = None
        if local_rank == 0:
            logger.info(f"Using all {total_val_samples} validation samples")
    
    # Initialize metric accumulators
    total_psnr = torch.zeros(1, dtype=torch.float, device=device)
    total_ssim = torch.zeros(1, dtype=torch.float, device=device)
    total_l1 = torch.zeros(1, dtype=torch.float, device=device)
    total_l2 = torch.zeros(1, dtype=torch.float, device=device)
    total_count = torch.zeros(1, dtype=torch.float, device=device)
    
    # Helper function to get timesteps for inference
    def get_timesteps(t_start: int, num_steps: int) -> torch.Tensor:
        """Generate timesteps for diffusion inference."""
        raw = torch.linspace(t_start, 0, steps=num_steps, device=device)
        ts = torch.unique_consecutive(raw.round().to(torch.long))
        if ts[0] != t_start:
            ts = torch.cat([torch.tensor([t_start], device=device), ts])
        if ts[-1] != 0:
            ts = torch.cat([ts, torch.tensor([0], device=device)])
        
        # Set timesteps if the scheduler has this method
        if hasattr(noise_scheduler, "set_timesteps"):
            try:
                noise_scheduler.set_timesteps(int(ts.numel()))
            except TypeError:
                pass
        return ts
    
    num_infer_steps = num_train_timesteps
    
    samples_processed = 0
    global_sample_idx = 0
    
    # Create progress bar for validation samples (only on rank 0)
    if local_rank == 0:
        pbar_samples = tqdm(total=min(number_validation_samples, total_val_samples), desc=f"Validation Epoch {epoch + 1}", unit="samples")
    
    with torch.no_grad():
        for batch_idx, val_data in enumerate(val_loader):
            if samples_processed >= number_validation_samples:
                break

            # Load data
            images = val_data["image"].to(device)


            images = images * scale_factor
            bbm_output = val_data["bbm_output"].to(device)
            bbm_output_copy = val_data["bbm_output_copy"].to(device)

            

            bbm_output = bbm_output * scale_factor
            
            spacing_tensor = val_data["spacing"].to(device)
            if include_body_region:
                top_region_index_tensor = val_data["top_region_index"].to(device)
                bottom_region_index_tensor = val_data["bottom_region_index"].to(device)
           
            
            if include_modality:
                # Assuming CT modality (as per training script comment)
                modality_tensor = torch.ones((len(images),), dtype=torch.long).to(device)
            
            with autocast("cuda", enabled=amp):
                # Start from pure noise
                latents = torch.randn_like(images)
                
                # Setup timesteps for denoising
                T = getattr(getattr(noise_scheduler, "config", noise_scheduler), "num_train_timesteps", num_train_timesteps)
                t_start = min(num_infer_steps, T - 1)
                timesteps = get_timesteps(t_start, 100)
                
                # Initial timestep for all samples in batch
                t_star = torch.full((1,), t_start, device=device, dtype=torch.long)
                
                # Denoising loop with progress bar for timesteps (only on rank 0)
                timestep_iterator = timesteps
                if local_rank == 0:
                    timestep_iterator = tqdm(timesteps, desc=f"  Batch {batch_idx + 1} - Denoising", leave=False)
                
                for i, t in enumerate(timestep_iterator):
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
                
                # Scale back the generated samples and reference images to [0, 1]
                generated = latents / scale_factor


                images = images / scale_factor
                
                gt_n = images
                pred_n = generated

                global_min = torch.min(gt_n.min(), pred_n.min())
                global_max = torch.max(gt_n.max(), pred_n.max())

                gt_n = (gt_n - global_min) / (global_max - global_min)
                pred_n = (pred_n - global_min) / (global_max - global_min)

                
                print("to_pm1_global => 0,1 PSNR: ", psnr_nd(gt_n, pred_n))

                generated = pred_n
                reference = gt_n

                # Calculate metrics
                # PSNR (Peak Signal-to-Noise Ratio)
                psnr = psnr_nd(gt_n, pred_n)
                
                # SSIM (Structural Similarity Index)
                ssim = ssim3D(generated, reference)
                
                # L1 Loss
                l1_loss = torch.mean(torch.abs(generated - reference))
                
                # L2 Loss
                l2_loss = torch.mean((generated - reference) ** 2)
                
                # Accumulate metrics
                total_psnr += psnr.sum()
                total_ssim += ssim.sum() if hasattr(ssim, 'sum') else ssim
                total_l1 += l1_loss 
                total_l2 += l2_loss
                total_count += 1
                
                samples_processed += 1
                
                # Update progress bar with metrics
                if local_rank == 0:
                    pbar_samples.update(1)
                    pbar_samples.set_postfix({
                        'PSNR': f"{psnr.mean().item():.2f}",
                        'SSIM': f"{ssim.mean().item() if hasattr(ssim, 'mean') else ssim:.3f}",
                        'L1': f"{l1_loss.item():.4f}",
                        'L2': f"{l2_loss.item():.4f}"
                    })
            
            try:
                # Prepare images for logging
                wandb_images = prepare_wandb_images(
                    generated, 
                    reference, 
                    bbm_output,
                    max_samples=1
                )
                
                # Log to wandb
                wandb.log({
                    f"validation_images_epoch_{epoch+1}": wandb_images,
                })
                
                logger.info(f"Logged {len(wandb_images)} validation images to wandb")
                
            except Exception as e:
                logger.warning(f"Failed to log images to wandb: {e}")

            # Update global sample index
            global_sample_idx += 1
    
    # Close progress bar
    if local_rank == 0:
        pbar_samples.close()
    
    # Aggregate metrics across distributed processes if needed
    if dist.is_initialized():
        dist.all_reduce(total_psnr, op=torch.distributed.ReduceOp.SUM)
        dist.all_reduce(total_ssim, op=torch.distributed.ReduceOp.SUM)
        dist.all_reduce(total_l1, op=torch.distributed.ReduceOp.SUM)
        dist.all_reduce(total_l2, op=torch.distributed.ReduceOp.SUM)
        dist.all_reduce(total_count, op=torch.distributed.ReduceOp.SUM)
    
    # Calculate average metrics
    avg_psnr = total_psnr / total_count
    avg_ssim = total_ssim / total_count
    avg_l1 = total_l1 / total_count
    avg_l2 = total_l2 / total_count
    
    if local_rank == 0:
        logger.info(
            f"Validation epoch {epoch + 1} complete - "
            f"Avg PSNR: {avg_psnr.item():.4f}, "
            f"Avg SSIM: {avg_ssim.item():.4f}, "
            f"Avg L1: {avg_l1.item():.6f}, "
            f"Avg L2: {avg_l2.item():.6f}"
        )
    
    return avg_psnr.item(), avg_ssim.item(), avg_l1.item(), avg_l2.item()

def train_one_epoch(
    epoch: int,
    unet: torch.nn.Module,
    controlnet: torch.nn.Module,
    train_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    lr_scheduler: torch.optim.lr_scheduler.PolynomialLR,
    loss_pt: torch.nn.L1Loss,
    scaler: GradScaler,
    scale_factor: torch.Tensor,
    noise_scheduler: torch.nn.Module,
    num_images_per_batch: int,
    num_train_timesteps: int,
    device: torch.device,
    logger: logging.Logger,
    local_rank: int,
    amp: bool = True,
    tensorboard_writer=None,
    wandb_enabled: bool = False,
    log_every_n_batches: int = 10,
    current_global_step: int = 0,
    steps_per_epoch: int = None,
) -> tuple[torch.Tensor, int]:
    """
    Train the model for one epoch.
    Modified to properly track global steps.

    Args:
        epoch (int): Current epoch number.
        unet (torch.nn.Module): UNet model.
        train_loader (DataLoader): Data loader for training.
        optimizer (torch.optim.Optimizer): Optimizer.
        lr_scheduler (torch.optim.lr_scheduler.PolynomialLR): Learning rate scheduler.
        loss_pt (torch.nn.L1Loss): Loss function.
        scaler (GradScaler): Gradient scaler for mixed precision training.
        scale_factor (torch.Tensor): Scaling factor.
        noise_scheduler (torch.nn.Module): Noise scheduler.
        num_images_per_batch (int): Number of images per batch.
        num_train_timesteps (int): Number of training timesteps.
        device (torch.device): Device to use for training.
        logger (logging.Logger): Logger for logging information.
        local_rank (int): Local rank for distributed training.
        amp (bool): Use automatic mixed precision training.
        tensorboard_writer: TensorBoard writer instance.
        wandb_enabled (bool): Whether Weights & Biases is enabled.
        log_every_n_batches (int): Log batch metrics every N batches.
        current_global_step (int): Current global step counter.
        steps_per_epoch (int): Number of steps per epoch.

    Returns:
        tuple[torch.Tensor, int]: Training loss for the epoch and updated global step.
    """
    include_body_region = unet.module.include_top_region_index_input if dist.is_initialized() else unet.include_top_region_index_input
    include_modality = (unet.module.num_class_embeds if dist.is_initialized() else unet.num_class_embeds) is not None

    if local_rank == 0:
        current_lr = optimizer.param_groups[0]["lr"]
        # Calculate actual global step based on epoch and steps
        actual_global_step = epoch * steps_per_epoch + 1 if steps_per_epoch else current_global_step
        logger.info(f"Epoch {epoch + 1}, lr {current_lr}, starting at global step {actual_global_step}.")

    _iter = 0
    loss_torch = torch.zeros(2, dtype=torch.float, device=device)

    torch.autograd.set_detect_anomaly(True)

    unet.eval()
    controlnet.train()
    for train_data in train_loader:
        current_lr = optimizer.param_groups[0]["lr"]
        _iter += 1
        
        # Calculate proper global step
        if steps_per_epoch:
            current_global_step = epoch * steps_per_epoch + _iter
        else:
            current_global_step += 1

        images = train_data["image"].to(device)
        images = images * scale_factor
        bbm_output = train_data["bbm_output"].to(device) * scale_factor
        
        # Check for NaN or inf in input data
        if torch.isnan(images).any() or torch.isinf(images).any():
            logger.warning(f"NaN or inf detected in input images at epoch {epoch+1}, iter {_iter}, global step {current_global_step}")
            continue
        if torch.isnan(bbm_output).any() or torch.isinf(bbm_output).any():
            logger.warning(f"NaN or inf detected in input bbm_output at epoch {epoch+1}, iter {_iter}, global step {current_global_step}")
            continue

        if include_body_region:
            top_region_index_tensor = train_data["top_region_index"].to(device)
            bottom_region_index_tensor = train_data["bottom_region_index"].to(device)
        # We trained with only CT in this version
        if include_modality:
            modality_tensor = torch.ones((len(images),), dtype=torch.long).to(device)
        spacing_tensor = train_data["spacing"].to(device)

        optimizer.zero_grad(set_to_none=True)

        with autocast("cuda", enabled=amp):
            noise = torch.randn_like(images)

            if isinstance(noise_scheduler, RFlowScheduler):
                timesteps = noise_scheduler.sample_timesteps(images)
            else:
                timesteps = torch.randint(0, num_train_timesteps, (images.shape[0],), device=images.device).long()

            noisy_latent = noise_scheduler.add_noise(original_samples=images, noise=noise, timesteps=timesteps)

            # Get controlnet output
            controlnet_inputs = {
                "x": noisy_latent,
                "timesteps": timesteps,
                "controlnet_cond": bbm_output,
            }
            if include_modality:
                controlnet_inputs["class_labels"] = modality_tensor
            
            down_block_res_samples, mid_block_res_sample = controlnet(**controlnet_inputs)

            # Create a dictionary to store the inputs
            unet_inputs = {
                "x": noisy_latent,
                "timesteps": timesteps,
                "spacing_tensor": spacing_tensor,
                "down_block_additional_residuals": down_block_res_samples,
                "mid_block_additional_residual": mid_block_res_sample,
            }
            # Add extra arguments if include_body_region is True
            if include_body_region:
                unet_inputs.update(
                    {
                        "top_region_index_tensor": top_region_index_tensor,
                        "bottom_region_index_tensor": bottom_region_index_tensor,
                    }
                )
            if include_modality:
                unet_inputs.update(
                    {
                        "class_labels": modality_tensor,
                    }
                )
            model_output = unet(**unet_inputs)
            
            if noise_scheduler.prediction_type == DDPMPredictionType.EPSILON:
                # predict noise
                model_gt = noise
            elif noise_scheduler.prediction_type == DDPMPredictionType.SAMPLE:
                # predict sample
                model_gt = images
            elif noise_scheduler.prediction_type == DDPMPredictionType.V_PREDICTION:
                # predict velocity
                model_gt = images - noise
            else:
                raise ValueError(
                    "noise scheduler prediction type has to be chosen from ",
                    f"[{DDPMPredictionType.EPSILON},{DDPMPredictionType.SAMPLE},{DDPMPredictionType.V_PREDICTION}]",
                )

            loss = loss_pt(model_output.float(), model_gt.float())
            
            # Check for NaN loss
            if torch.isnan(loss) or torch.isinf(loss):
                logger.warning(f"NaN or inf loss detected at epoch {epoch+1}, iter {_iter}, global step {current_global_step}")
                logger.info(f"Model output stats: min={model_output.min():.6f}, max={model_output.max():.6f}, mean={model_output.mean():.6f}")
                logger.info(f"Ground truth stats: min={model_gt.min():.6f}, max={model_gt.max():.6f}, mean={model_gt.mean():.6f}")
                continue

        if amp:
            scaler.scale(loss).backward()
            # Add gradient clipping to prevent explosion
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(controlnet.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            # Add gradient clipping to prevent explosion
            torch.nn.utils.clip_grad_norm_(controlnet.parameters(), max_norm=1.0)
            optimizer.step()
            
        lr_scheduler.step()

        loss_torch[0] += loss.item()
        loss_torch[1] += 1.0
        
        # Log batch-level metrics every N batches
        if local_rank == 0 and _iter % log_every_n_batches == 0:
            log_metrics(
                epoch + 1,
                loss.item(),
                learning_rate=current_lr,
                tensorboard_writer=tensorboard_writer,
                wandb_enabled=wandb_enabled,
                step=current_global_step,  # FIXED: Don't specify step for batch logs
                log_type="batch"
            )

        if local_rank == 0:
            # Calculate gradient statistics
            controlnet_grad_params = sum(1 for p in controlnet.parameters() if p.requires_grad and p.grad is not None)
            
            # Calculate max gradient norm for ControlNet
            max_grad_norm = 0.0
            if controlnet_grad_params > 0:
                for p in controlnet.parameters():
                    if p.requires_grad and p.grad is not None:
                        param_norm = p.grad.norm().item()
                        max_grad_norm = max(max_grad_norm, param_norm)

            logger.info(
                "[{0}] epoch {1}, iter {2}/{3}, global_step {4}, loss: {5:.4f}, lr: {6:.12f}, max_grad_norm: {7:.12f}.".format(
                    str(datetime.now())[:19], epoch + 1, _iter, len(train_loader), 
                    current_global_step, loss.item(), current_lr, max_grad_norm
                )
            )

    if dist.is_initialized():
        dist.all_reduce(loss_torch, op=torch.distributed.ReduceOp.SUM)

    return loss_torch, current_global_step


def save_checkpoint_safe(
    epoch: int,
    controlnet: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    lr_scheduler: torch.optim.lr_scheduler._LRScheduler,
    loss_torch_epoch: float,
    num_train_timesteps: int,
    scale_factor: torch.Tensor,
    ckpt_folder: str,
    args: argparse.Namespace,
    checkpoint_type: str = "last",
    val_psnr:float = None,
    val_ssim:float = None,
    val_l2_loss: float = None,
    val_l1_loss: float = None,
    global_step: int = None,
    best_psnr: float = None,
    best_epoch: int = None,
    logger: logging.Logger = None,
) -> None:
    """
    Save checkpoint safely - first save to temp file, then replace old checkpoint.
    Now includes optimizer and learning rate scheduler states.

    Args:
        epoch (int): Current epoch number.
        unet (torch.nn.Module): UNet model.
        optimizer (torch.optim.Optimizer): Optimizer.
        lr_scheduler (torch.optim.lr_scheduler._LRScheduler): Learning rate scheduler.
        loss_torch_epoch (float): Training loss for the epoch.
        num_train_timesteps (int): Number of training timesteps.
        scale_factor (torch.Tensor): Scaling factor.
        ckpt_folder (str): Checkpoint folder path.
        args (argparse.Namespace): Configuration arguments.
        checkpoint_type (str): Type of checkpoint ("last" or "best").
        val_l2_loss (float): Current validation L2 loss.
        val_l1_loss (float): Current validation L1 loss.
        global_step (int): Current global step.
        best_val_l2_loss (float): Best validation L2 loss so far.
        best_epoch (int): Epoch with best validation L2 loss.
        logger (logging.Logger): Logger for logging.
    """
    controlnet_state_dict = controlnet.module.state_dict() if dist.is_initialized() else controlnet.state_dict()
    current_lr = optimizer.param_groups[0]["lr"]
    
    checkpoint_data = {
        # Model states
        "controlnet_state_dict": controlnet_state_dict,
        
        # Training state
        "epoch": epoch + 1,
        "global_step": global_step,
        "train_loss": loss_torch_epoch,
        "num_train_timesteps": num_train_timesteps,
        "scale_factor": scale_factor,
        
        # Optimizer and scheduler states
        "optimizer_state_dict": optimizer.state_dict(),
        "lr_scheduler_state_dict": lr_scheduler.state_dict(),
        "learning_rate": current_lr,
        
        # Validation metrics
        "val_psnr": val_psnr,
        "val_ssim": val_ssim,
        "val_l1_loss": val_l1_loss,
        "val_l2_loss": val_l2_loss,
        
        # Best metrics tracking
        "best_psnr": best_psnr,
        "best_epoch": best_epoch,
        
        # Checkpoint metadata
        "checkpoint_type": checkpoint_type,
        "timestamp": str(datetime.now()),
    }
    
    if checkpoint_type == "best":
        filename = f"{args.model_filename.rsplit('.', 1)[0]}_best.{args.model_filename.rsplit('.', 1)[1]}"
    else:
        filename = args.model_filename
    
    # Save to temporary file first
    temp_filename = f"{filename}.tmp"
    temp_path = os.path.join(ckpt_folder, temp_filename)
    final_path = os.path.join(ckpt_folder, filename)
    
    try:
        # Save to temporary file
        torch.save(checkpoint_data, temp_path)
        
        # Verify the checkpoint can be loaded
        test_load = torch.load(temp_path, map_location='cpu', weights_only=False)
        if 'controlnet_state_dict' not in test_load:
            raise ValueError("Checkpoint verification failed: missing controlnet_state_dict")
        
        # If old checkpoint exists, backup it temporarily
        backup_path = None
        if os.path.exists(final_path):
            backup_path = f"{final_path}.backup"
            shutil.move(final_path, backup_path)
        
        # Move temp file to final location
        shutil.move(temp_path, final_path)
        
        # Remove backup if everything succeeded
        if backup_path and os.path.exists(backup_path):
            os.remove(backup_path)
            
        if logger:
            logger.info(f"Successfully saved checkpoint to {final_path}")
            
    except Exception as e:
        # Clean up temp file if it exists
        if os.path.exists(temp_path):
            os.remove(temp_path)
        
        # Restore backup if it exists
        if backup_path and os.path.exists(backup_path):
            shutil.move(backup_path, final_path)
            
        if logger:
            logger.error(f"Failed to save checkpoint: {e}")
        raise


def setup_logging_systems(args: argparse.Namespace, local_rank: int, logger: logging.Logger):
    """
    Setup TensorBoard and Weights & Biases logging.
    
    Args:
        args (argparse.Namespace): Configuration arguments.
        local_rank (int): Local rank for distributed training.
        logger (logging.Logger): Logger for logging information.
    
    Returns:
        tuple: (tensorboard_writer, wandb_enabled)
    """
    tensorboard_writer = None
    wandb_enabled = False
    
    if local_rank == 0:
        # Setup TensorBoard
        if TENSORBOARD_AVAILABLE and args.use_tensorboard:
            tensorboard_log_dir = os.path.join(args.model_dir, "tensorboard_logs")
            os.makedirs(tensorboard_log_dir, exist_ok=True)
            tensorboard_writer = SummaryWriter(tensorboard_log_dir)
            logger.info(f"TensorBoard logging enabled. Logs will be saved to: {tensorboard_log_dir}")
        elif args.use_tensorboard and not TENSORBOARD_AVAILABLE:
            logger.warning("TensorBoard requested but not available. Install with: pip install tensorboard")
        
        # Setup Weights & Biases
        if WANDB_AVAILABLE and args.use_wandb:
            try:
                # Check if API key is provided via argument or environment variable
                api_key = args.wandb_api_key or os.environ.get('WANDB_API_KEY')
                
                if api_key:
                    wandb.login(key=api_key)
                    logger.info("Logged into Weights & Biases with provided API key.")
                else:
                    # Try to use existing login (if user ran 'wandb login' before)
                    logger.info("No API key provided, attempting to use existing wandb login...")
                
                wandb_config = {
                    'learning_rate': args.diffusion_unet_train['lr'],
                    'batch_size': args.diffusion_unet_train['batch_size'],
                    'epochs': args.diffusion_unet_train['n_epochs'],
                    'num_train_timesteps': args.noise_scheduler['num_train_timesteps'],
                    'model': 'diffusion_unet',
                }
                
                # Add any additional config parameters if they exist
                project_name = args.wandb_project
                    
                wandb.init(
                    project=project_name,
                    config=wandb_config,
                    name=f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
                )
                wandb_enabled = True
                logger.info(f"Weights & Biases logging enabled for project: {project_name}")
                
            except Exception as e:
                logger.error(f"Failed to initialize Weights & Biases: {e}")
                logger.info("Continuing without wandb logging. Please check your API key or run 'wandb login' first.")
                wandb_enabled = False
        elif args.use_wandb and not WANDB_AVAILABLE:
            logger.warning("Weights & Biases requested but not available. Install with: pip install wandb")
    
    return tensorboard_writer, wandb_enabled


def log_metrics(epoch: int, train_loss: float, avg_psnr: float = None,
            avg_ssim: float = None, val_l1_loss: float = None, val_l2_loss: float = None, 
               learning_rate: float = None, tensorboard_writer=None, wandb_enabled: bool = False,
               step: int = None, log_type: str = "epoch"):
    """
    Log metrics to TensorBoard and Weights & Biases.
    
    Args:
        epoch (int): Current epoch number.
        train_loss (float): Training loss.
        avg_psnr (float): Validation PSNR loss.
        avg_ssim (float): Validation SSIM loss.
        val_l1_loss (float): Validation L1 loss.
        val_l2_loss (float): Validation L2 loss.
        learning_rate (float): Current learning rate.
        tensorboard_writer: TensorBoard writer instance.
        wandb_enabled (bool): Whether Weights & Biases is enabled.
        step (int): Global step number (for batch-level logging).
        log_type (str): Type of logging - "epoch" or "batch".
    """
    # Use step for x-axis if provided, otherwise use epoch
    x_axis = step if step is not None else epoch
    
    # Log to TensorBoard
    if tensorboard_writer is not None:
        if log_type == "batch":
            # For batch logging, only log if step is provided
            if step is not None:
                tensorboard_writer.add_scalar('Loss/Train_Batch', train_loss, x_axis)
                if learning_rate is not None:
                    tensorboard_writer.add_scalar('Learning_Rate_Batch', learning_rate, x_axis)
            else:
                # Use auto-increment
                tensorboard_writer.add_scalar('Loss/Train_Batch', train_loss)
                if learning_rate is not None:
                    tensorboard_writer.add_scalar('Learning_Rate_Batch', learning_rate)
        else:  # epoch logging
            tensorboard_writer.add_scalar('Loss/Train_Epoch', train_loss, x_axis)
            if avg_psnr is not None:
                tensorboard_writer.add_scalar('Validation_PSNR', avg_psnr, x_axis)
            if avg_ssim is not None:
                tensorboard_writer.add_scalar('Validation_SSIM', avg_ssim, x_axis)
            if val_l1_loss is not None:
                tensorboard_writer.add_scalar('Loss/Validation_L1', val_l1_loss, x_axis)
            if val_l2_loss is not None:
                tensorboard_writer.add_scalar('Loss/Validation_L2', val_l2_loss, x_axis)
            if learning_rate is not None:
                tensorboard_writer.add_scalar('Learning_Rate_Epoch', learning_rate, x_axis)
        tensorboard_writer.flush()
    
    # Log to Weights & Biases
    if wandb_enabled:
        log_dict = {'epoch': epoch}
        
        if log_type == "batch":
            log_dict.update({
                'train_loss_batch': train_loss,
            })
            if learning_rate is not None:
                log_dict['learning_rate_batch'] = learning_rate
            
            # For batch logs in wandb: DON'T use step to avoid conflicts with epoch logs
            # Let wandb auto-increment so all logs (batch + epoch + validation) use consistent counter
            wandb.log(log_dict)  # Auto-increment, ignore step parameter for wandb batch logs
        else:  # epoch logging
            log_dict['train_loss_epoch'] = train_loss
            if avg_psnr is not None:
                log_dict['avg_psnr'] = avg_psnr
            if avg_ssim is not None:
                log_dict['avg_ssim'] = avg_ssim
            if val_l1_loss is not None:
                log_dict['val_l1_loss'] = val_l1_loss
            if val_l2_loss is not None:
                log_dict['val_l2_loss'] = val_l2_loss
            if learning_rate is not None:
                log_dict['learning_rate_epoch'] = learning_rate
            
            # For epoch logs in wandb: DON'T use step to avoid conflicts with batch-level logging
            # (batch logs may have advanced the step counter beyond epoch number)
            wandb.log(log_dict)  # Auto-increment, ignoring step parameter for epoch logs


def diff_model_train(
    env_config_path: str, model_config_path: str, model_def_path: str, num_gpus: int, amp: bool = True,
    use_tensorboard: bool = False, use_wandb: bool = False, wandb_project: str = None,
    wandb_api_key: str = None, log_every_n_batches: int = 10, log_last_val_loss: bool = True,
    common_config: str = None,
) -> None:
    """
    Main function to train a diffusion model.
    Modified to handle learning rate restoration and proper global step tracking.

    Args:
        env_config_path (str): Path to the environment configuration file.
        model_config_path (str): Path to the model configuration file.
        model_def_path (str): Path to the model definition file.
        num_gpus (int): Number of GPUs to use for training.
        amp (bool): Use automatic mixed precision training.
        use_tensorboard (bool): Enable TensorBoard logging.
        use_wandb (bool): Enable Weights & Biases logging.
        wandb_project (str): Weights & Biases project name.
        wandb_api_key (str): Weights & Biases API key.
        log_every_n_batches (int): Log batch metrics every N batches.
        log_last_val_loss (bool): Log last validation loss on non-validation epochs.
    """
    args = load_config(env_config_path, model_config_path, model_def_path)
    # Apply the shared AXON configuration (dataset location, resolution,
    # HU clipping, wandb) on top of the stage config.
    common = load_common_config(common_config)
    args.embedding_base_dir = common["data"]["base_dir"]
    args.json_data_list = datalist_path(common)
    args.diffusion_unet_train["fold"] = common["data"]["fold"]
    _volume = common["resolution"]["volume"]
    args.diffusion_unet_train["ct_size"] = [_volume, _volume, _volume]
    args.hu_range = common_hu_range(common)
    if wandb_project is None:
        wandb_project = common_wandb_project(common, "FineDiff")
    use_wandb = use_wandb and common_wandb_enabled(common)
    # TensorBoard is opt-in on the CLI (--use_tensorboard) but can also be
    # switched on globally via tensorboard.enabled in configs/common.yaml.
    use_tensorboard = common_tensorboard_enabled(common) or use_tensorboard

    local_rank, world_size, device = initialize_distributed(num_gpus)
    logger = setup_logging("training")

    logger.info(f"Using {device} of {world_size}")

    if local_rank == 0:
        logger.info(f"[config] ckpt_folder -> {args.model_dir}.")
        logger.info(f"[config] data_root -> {args.embedding_base_dir}.")
        logger.info(f"[config] data_list -> {args.json_data_list}.")
        logger.info(f"[config] lr -> {args.diffusion_unet_train['lr']}.")
        logger.info(f"[config] num_epochs -> {args.diffusion_unet_train['n_epochs']}.")
        logger.info(f"[config] num_train_timesteps -> {args.noise_scheduler['num_train_timesteps']}.")
        
        val_epochs = args.diffusion_unet_train['val_epochs']
        logger.info(f"[config] val_epochs -> {val_epochs}.")

        Path(args.model_dir).mkdir(parents=True, exist_ok=True)

    # Add the logging parameters to args
    args.use_tensorboard = use_tensorboard
    args.use_wandb = use_wandb
    args.wandb_project = wandb_project
    args.wandb_api_key = wandb_api_key

    # Setup logging systems
    tensorboard_writer, wandb_enabled = setup_logging_systems(args, local_rank, logger)

    unet, scale_factor = load_unet(args, device, logger)
    
    logger.info(f"Scale factor: {scale_factor}")
    
    controlnet, checkpoint_info = load_controlnet(args, device, logger, unet)

    noise_scheduler = define_instance(args, "noise_scheduler")
    include_body_region = unet.module.include_top_region_index_input if dist.is_initialized() else unet.include_top_region_index_input
    check_body_region_disabled(include_body_region)

    train_loader, val_loader, test_loader = prepare_controlnet_dataloader(
        args.json_data_list,
        args.embedding_base_dir,
        args.diffusion_unet_train["batch_size"],
        args.diffusion_unet_train['fold'],
        args.diffusion_unet_train["cache_rate"],
        local_rank,
        world_size,
        args.diffusion_unet_train['ct_size'],
        hu_range=args.hu_range,
    )

    # Calculate steps per epoch for proper global step tracking
    steps_per_epoch = len(train_loader)
    if local_rank == 0:
        logger.info(f"Steps per epoch: {steps_per_epoch}")

    optimizer = create_optimizer(controlnet, args.diffusion_unet_train["lr"])

    total_steps = (args.diffusion_unet_train["n_epochs"] * len(train_loader.dataset)) / args.diffusion_unet_train["batch_size"]
    lr_scheduler = create_lr_scheduler(optimizer, total_steps)
    
    # Restore optimizer and scheduler states if resuming from checkpoint
    if checkpoint_info['optimizer_state_dict'] is not None:
        try:
            optimizer.load_state_dict(checkpoint_info['optimizer_state_dict'])
            logger.info("Restored optimizer state from checkpoint")
        except Exception as e:
            logger.warning(f"Could not restore optimizer state: {e}")
    
    if checkpoint_info['lr_scheduler_state_dict'] is not None:
        try:
            lr_scheduler.load_state_dict(checkpoint_info['lr_scheduler_state_dict'])
            logger.info("Restored learning rate scheduler state from checkpoint")
            logger.info(f"Current learning rate: {optimizer.param_groups[0]['lr']:.12f}")
        except Exception as e:
            logger.warning(f"Could not restore scheduler state: {e}")

    loss_pt = torch.nn.L1Loss()
    scaler = GradScaler("cuda")

    torch.set_float32_matmul_precision("highest")
    logger.info("torch.set_float32_matmul_precision -> highest.")

    # Get validation frequency
    val_epochs = args.diffusion_unet_train['val_epochs']
    
    # Initialize tracking variables from checkpoint
    last_val_l1_loss = checkpoint_info['val_l1_loss']
    last_val_l2_loss = checkpoint_info['val_l2_loss']
    if 'best_psnr' in checkpoint_info:
        best_psnr = checkpoint_info['best_psnr']
    else:
        best_psnr = 0
    best_epoch = checkpoint_info['best_epoch']
    start_epoch = checkpoint_info['epoch']
    current_global_step = checkpoint_info['global_step']

    # Correct global step if resuming (should be epoch * steps_per_epoch)
    if start_epoch > 0:
        expected_global_step = start_epoch * steps_per_epoch
        if current_global_step != expected_global_step:
            logger.warning(f"Global step mismatch: stored={current_global_step}, expected={expected_global_step}")
            logger.info(f"Using expected global step: {expected_global_step}")
            current_global_step = expected_global_step
    
    if local_rank == 0:
        if start_epoch > 0:
            logger.info(f"Resuming training from epoch {start_epoch}, global step {current_global_step}")
            if best_epoch > 0:
                logger.info(f"Previous best validation PSNR: {best_psnr:.4f} at epoch {best_epoch}")

    for epoch in range(start_epoch, args.diffusion_unet_train["n_epochs"]):
        
        loss_torch, current_global_step = train_one_epoch(
            epoch,
            unet,
            controlnet,
            train_loader,
            optimizer,
            lr_scheduler,
            loss_pt,
            scaler,
            scale_factor,
            noise_scheduler,
            args.diffusion_unet_train["batch_size"],
            args.noise_scheduler["num_train_timesteps"],
            device,
            logger,
            local_rank,
            amp=amp,
            tensorboard_writer=tensorboard_writer,
            wandb_enabled=wandb_enabled,
            log_every_n_batches=log_every_n_batches,
            current_global_step=current_global_step,
            steps_per_epoch=steps_per_epoch,
        )

        loss_torch = loss_torch.tolist()
        
        avg_psnr = None
        avg_ssim = None
        avg_l1 = None
        avg_l2 = None
        
        # Run validation every val_epochs
        if (epoch + 1) % val_epochs == 0 and val_loader is not None:
            avg_psnr, avg_ssim, avg_l1, avg_l2 = validate_one_epoch(
                epoch,
                unet,
                controlnet,
                10,
                val_loader,
                scale_factor,
                noise_scheduler,
                args.noise_scheduler["num_train_timesteps"],
                device,
                logger,
                local_rank,
                amp=amp,
                wandb_enabled=wandb_enabled
            )
            
            # FIXED: Save validation metrics for later use
            last_val_l1_loss = avg_l1
            last_val_l2_loss = avg_l2
            
            if torch.cuda.device_count() == 1 or local_rank == 0:
                logger.info(f"epoch {epoch + 1} validation PSNR loss: {avg_psnr:.4f}, SSIM loss: {avg_ssim:.4f}, L1 loss: {avg_l1:.4f}, L2 loss: {avg_l2:.4f}.")
                
                # Check if this is the best validation PSNR
                if avg_psnr > best_psnr:
                    best_psnr = avg_psnr
                    best_epoch = epoch + 1
                    logger.info(f"New best validation PSNR loss: {best_psnr:.4f} at epoch {best_epoch}")

                    # Save best model checkpoint
                    save_checkpoint_safe(
                        epoch,
                        controlnet,
                        optimizer,
                        lr_scheduler,
                        train_loss_epoch if 'train_loss_epoch' in locals() else loss_torch[0] / loss_torch[1],
                        args.noise_scheduler["num_train_timesteps"],
                        scale_factor,
                        args.model_dir,
                        args,
                        checkpoint_type="best", 
                        val_psnr=avg_psnr,
                        val_ssim=avg_ssim,
                        val_l2_loss=avg_l2,
                        val_l1_loss=avg_l1,
                        global_step=current_global_step,
                        best_psnr=best_psnr,
                        best_epoch=best_epoch,
                        logger=logger,
                    )
        else:
            # Use last validation losses for logging continuity
            if log_last_val_loss:
                val_l1_loss_epoch = last_val_l1_loss
                val_l2_loss_epoch = last_val_l2_loss

        if torch.cuda.device_count() == 1 or local_rank == 0:
            train_loss_epoch = loss_torch[0] / loss_torch[1]
            current_lr = optimizer.param_groups[0]["lr"]
            logger.info(f"epoch {epoch + 1} average loss: {train_loss_epoch:.4f}.")

            # Log metrics - epoch logs in wandb will auto-increment, tensorboard uses step
            log_metrics(
                epoch + 1, 
                train_loss_epoch, 
                avg_psnr,
                avg_ssim,
                avg_l1,
                avg_l2,
                current_lr,
                tensorboard_writer, 
                wandb_enabled,
                step=current_global_step,  # For tensorboard; wandb epoch logs ignore this
                log_type="epoch"
            )

            save_checkpoint_safe(
                epoch,
                controlnet,
                optimizer,
                lr_scheduler,
                train_loss_epoch if 'train_loss_epoch' in locals() else loss_torch[0] / loss_torch[1],
                args.noise_scheduler["num_train_timesteps"],
                scale_factor,
                args.model_dir,
                args,
                checkpoint_type="last", 
                val_psnr=avg_psnr,
                val_ssim=avg_ssim,
                val_l2_loss=avg_l2,
                val_l1_loss=avg_l1,
                global_step=current_global_step,
                best_psnr=best_psnr,
                best_epoch=best_epoch,
                logger=logger,
            )

    # Close logging systems
    if local_rank == 0:
        if tensorboard_writer is not None:
            tensorboard_writer.close()
        if wandb_enabled:
            wandb.finish()
            
        # Log summary of best model
        if best_epoch > 0:
            logger.info(f"Training completed.")
            logger.info(f"Best model saved as: {args.model_filename.rsplit('.', 1)[0]}_best.{args.model_filename.rsplit('.', 1)[1]}")
            logger.info(f"Last model saved as: {args.model_filename}")
        else:
            logger.info("Training completed. No validation was performed, only last model checkpoint saved.")

    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Diffusion Model Training")
    parser.add_argument(
        "--env_config",
        type=str,
        default="./configs/environment_controlnet.json",
        help="Path to environment configuration file",
    )
    parser.add_argument(
        "--model_config",
        type=str,
        default="./configs/config_train_controlnet.json",
        help="Path to model training/inference configuration",
    )
    parser.add_argument(
        "--model_def", type=str, default="./configs/config_network.json", help="Path to model definition file"
    )
    parser.add_argument(
        "--common_config", type=str, default=None,
        help="Path to the shared AXON config (default: <repo>/configs/common.yaml)"
    )
    
    parser.add_argument("--num_gpus", type=int, default=1, help="Number of GPUs to use for training")
    parser.add_argument("--no_amp", dest="amp", action="store_false", help="Disable automatic mixed precision training")
    parser.add_argument("--use_tensorboard", action="store_true", help="Enable TensorBoard logging")
    parser.add_argument("--use_wandb", action="store_true", help="Enable Weights & Biases logging")
    parser.add_argument("--wandb_project", type=str, default="diffusion-model-training", help="Weights & Biases project name")
    parser.add_argument("--wandb_api_key", type=str, help="Weights & Biases API key (optional, can use WANDB_API_KEY env var instead)")
    parser.add_argument("--log_every_n_batches", type=int, default=10, help="Log batch metrics every N batches (default: 10)")
    parser.add_argument("--no_log_last_val_loss", dest="log_last_val_loss", action="store_false", 
                       help="Don't log last validation loss on non-validation epochs")

    args = parser.parse_args()
    diff_model_train(
        args.env_config, 
        args.model_config, 
        args.model_def, 
        args.num_gpus, 
        args.amp,
        args.use_tensorboard,
        args.use_wandb, 
        args.wandb_project,
        args.wandb_api_key,
        args.log_every_n_batches,
        args.log_last_val_loss,
        args.common_config,
    )