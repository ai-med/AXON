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

import argparse
import json
import logging
import os
import shutil
from datetime import datetime
from pathlib import Path

import monai
import torch
import torch.distributed as dist
from monai.data import DataLoader, partition_dataset
from monai.networks.schedulers import RFlowScheduler
from monai.networks.schedulers.ddpm import DDPMPredictionType
from monai.transforms import Compose
from monai.utils import first
from torch.amp import GradScaler, autocast
from torch.nn.parallel import DistributedDataParallel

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
from .utils import define_instance, prepare_ct_dataloader, check_body_region_disabled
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
            'best_val_l2_loss': checkpoint.get('best_val_l2_loss', float('inf')),
            'best_epoch': checkpoint.get('best_epoch', -1),
            'checkpoint_type': checkpoint.get('checkpoint_type', 'unknown'),
            'scale_factor': checkpoint.get('scale_factor', None),
            'num_train_timesteps': checkpoint.get('num_train_timesteps', None),
            'learning_rate': checkpoint.get('learning_rate', None),  # NEW: Load LR
            'optimizer_state_dict': checkpoint.get('optimizer_state_dict', None),  # NEW: Load optimizer state
            'lr_scheduler_state_dict': checkpoint.get('lr_scheduler_state_dict', None),  # NEW: Load scheduler state
        }
        
        # Log loaded information
        logger.info(f"Checkpoint info - Epoch: {checkpoint_info['epoch']}, Global step: {checkpoint_info['global_step']}")
        logger.info(f"Train loss: {checkpoint_info['train_loss']:.4f}")
        if checkpoint_info['learning_rate'] is not None:
            logger.info(f"Learning rate: {checkpoint_info['learning_rate']:.12f}")
        if checkpoint_info['val_l2_loss'] is not None:
            logger.info(f"Validation L1: {checkpoint_info['val_l1_loss']:.4f}, L2: {checkpoint_info['val_l2_loss']:.4f}")
        if checkpoint_info['best_epoch'] > 0:
            logger.info(f"Best validation L2: {checkpoint_info['best_val_l2_loss']:.4f} at epoch {checkpoint_info['best_epoch']}")
        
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

    if dist.is_initialized():
        unet = DistributedDataParallel(unet, device_ids=[device], find_unused_parameters=True)

    checkpoint_info = {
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

    if args.existing_ckpt_filepath is None:
        logger.info("Training from scratch.")
    else:
        checkpoint_unet = torch.load(f"{args.existing_ckpt_filepath}", map_location=device, weights_only=False)
        if dist.is_initialized():
            unet.module.load_state_dict(checkpoint_unet["unet_state_dict"], strict=True)
        else:
            unet.load_state_dict(checkpoint_unet["unet_state_dict"], strict=True)
        logger.info(f"Pretrained checkpoint {args.existing_ckpt_filepath} loaded.")
        
        # Load checkpoint information
        checkpoint_info = load_checkpoint_info(args.existing_ckpt_filepath, logger)

    return unet, checkpoint_info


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


import torch
import numpy as np
import nibabel as nib

def save_tensor_as_nifti(t: torch.Tensor,
                         out_path: str,
                         spacing=None,     # (sx, sy, sz) in mm, optional
                         affine=None,      # 4x4 np.array, optional
                         dtype=np.float32):
    """
    t: shape (1,1,H,W,D) — N,C,H,W,D
    """
    # remove batch & channel only (avoid squeezing H/W/D if 1)
    arr = t.squeeze(0).squeeze(0).detach().cpu().numpy().astype(dtype, copy=False)  # (H,W,D)

    if affine is None:
        if spacing is not None:
            sx, sy, sz = spacing
            affine = np.array([[sx, 0,  0,  0],
                               [0,  sy, 0,  0],
                               [0,  0,  sz, 0],
                               [0,  0,  0,  1]], dtype=np.float32)
        else:
            affine = np.eye(4, dtype=np.float32)  # 1 mm iso, RAS-ish default

    img = nib.Nifti1Image(arr, affine)
    nib.save(img, out_path)


def validate_one_epoch(
    epoch: int,
    unet: torch.nn.Module,
    val_loader: DataLoader,
    scale_factor: torch.Tensor,
    noise_scheduler: torch.nn.Module,
    num_train_timesteps: int,
    device: torch.device,
    logger: logging.Logger,
    local_rank: int,
    amp: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Validate the model for one epoch.

    Args:
        epoch (int): Current epoch number.
        unet (torch.nn.Module): UNet model.
        val_loader (DataLoader): Data loader for validation.
        scale_factor (torch.Tensor): Scaling factor.
        noise_scheduler (torch.nn.Module): Noise scheduler.
        num_train_timesteps (int): Number of training timesteps.
        device (torch.device): Device to use for validation.
        logger (logging.Logger): Logger for logging information.
        local_rank (int): Local rank for distributed training.
        amp (bool): Use automatic mixed precision training.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: L1 and L2 validation losses.
    """
    include_body_region = unet.module.include_top_region_index_input if dist.is_initialized() else unet.include_top_region_index_input
    include_modality = (unet.module.num_class_embeds if dist.is_initialized() else unet.num_class_embeds) is not None

    if local_rank == 0:
        logger.info(f"Starting validation for epoch {epoch + 1}")

    loss_l1_torch = torch.zeros(2, dtype=torch.float, device=device)
    loss_l2_torch = torch.zeros(2, dtype=torch.float, device=device)
    
    loss_l1 = torch.nn.L1Loss()
    loss_l2 = torch.nn.MSELoss()

    unet.eval()
    with torch.no_grad():
        for val_data in val_loader:
            images = val_data["image"].to(device)
            images = images * scale_factor

            if include_body_region:
                top_region_index_tensor = val_data["top_region_index"].to(device)
                bottom_region_index_tensor = val_data["bottom_region_index"].to(device)
            # We trained with only CT in this version
            if include_modality:
                modality_tensor = torch.ones((len(images),), dtype=torch.long).to(device)
            spacing_tensor = val_data["spacing"].to(device)

            with autocast("cuda", enabled=amp):
                noise = torch.randn_like(images)

                if isinstance(noise_scheduler, RFlowScheduler):
                    timesteps = noise_scheduler.sample_timesteps(images)
                else:
                    timesteps = torch.randint(0, num_train_timesteps, (images.shape[0],), device=images.device).long()

                noisy_latent = noise_scheduler.add_noise(original_samples=images, noise=noise, timesteps=timesteps)

                # Create a dictionary to store the inputs
                unet_inputs = {
                    "x": noisy_latent,
                    "timesteps": timesteps,
                    "spacing_tensor": spacing_tensor,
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

                l1_loss = loss_l1(model_output.float(), model_gt.float())
                l2_loss = loss_l2(model_output.float(), model_gt.float())

            loss_l1_torch[0] += l1_loss.item()
            loss_l1_torch[1] += 1.0
            loss_l2_torch[0] += l2_loss.item()
            loss_l2_torch[1] += 1.0

    if dist.is_initialized():
        dist.all_reduce(loss_l1_torch, op=torch.distributed.ReduceOp.SUM)
        dist.all_reduce(loss_l2_torch, op=torch.distributed.ReduceOp.SUM)

    return loss_l1_torch, loss_l2_torch


def train_one_epoch(
    epoch: int,
    unet: torch.nn.Module,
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
    steps_per_epoch: int = None,  # NEW: Track steps per epoch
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

    unet.train()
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
        
        # Check for NaN or inf in input data
        if torch.isnan(images).any() or torch.isinf(images).any():
            logger.warning(f"NaN or inf detected in input images at epoch {epoch+1}, iter {_iter}, global step {current_global_step}")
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

            # Create a dictionary to store the inputs
            unet_inputs = {
                "x": noisy_latent,
                "timesteps": timesteps,
                "spacing_tensor": spacing_tensor,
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
            torch.nn.utils.clip_grad_norm_(unet.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            # Add gradient clipping to prevent explosion
            torch.nn.utils.clip_grad_norm_(unet.parameters(), max_norm=1.0)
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
                step=current_global_step,  # Use proper global step
                log_type="batch"
            )

        if local_rank == 0:
            logger.info(
                "[{0}] epoch {1}, iter {2}/{3}, global_step {4}, loss: {5:.4f}, lr: {6:.12f}.".format(
                    str(datetime.now())[:19], epoch + 1, _iter, len(train_loader), 
                    current_global_step, loss.item(), current_lr
                )
            )

    if dist.is_initialized():
        dist.all_reduce(loss_torch, op=torch.distributed.ReduceOp.SUM)

    return loss_torch, current_global_step


def save_checkpoint_safe(
    epoch: int,
    unet: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    lr_scheduler: torch.optim.lr_scheduler._LRScheduler,
    loss_torch_epoch: float,
    num_train_timesteps: int,
    scale_factor: torch.Tensor,
    ckpt_folder: str,
    args: argparse.Namespace,
    checkpoint_type: str = "last",
    val_l2_loss: float = None,
    val_l1_loss: float = None,
    global_step: int = None,
    best_val_l2_loss: float = None,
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
    unet_state_dict = unet.module.state_dict() if dist.is_initialized() else unet.state_dict()
    current_lr = optimizer.param_groups[0]["lr"]
    
    checkpoint_data = {
        "epoch": epoch + 1,
        "global_step": global_step,
        "train_loss": loss_torch_epoch,
        "num_train_timesteps": num_train_timesteps,
        "scale_factor": scale_factor,
        "unet_state_dict": unet_state_dict,
        "optimizer_state_dict": optimizer.state_dict(),  # NEW: Save optimizer state
        "lr_scheduler_state_dict": lr_scheduler.state_dict(),  # NEW: Save scheduler state
        "learning_rate": current_lr,  # NEW: Save current LR
        "val_l1_loss": val_l1_loss,
        "val_l2_loss": val_l2_loss,
        "best_val_l2_loss": best_val_l2_loss,
        "best_epoch": best_epoch,
        "checkpoint_type": checkpoint_type,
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
        if 'unet_state_dict' not in test_load:
            raise ValueError("Checkpoint verification failed: missing unet_state_dict")
        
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
    
    if local_rank == 0:  # Only setup logging on the main process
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


def log_metrics(epoch: int, train_loss: float, val_l1_loss: float = None, val_l2_loss: float = None, 
               learning_rate: float = None, tensorboard_writer=None, wandb_enabled: bool = False,
               step: int = None, log_type: str = "epoch"):
    """
    Log metrics to TensorBoard and Weights & Biases.
    
    Args:
        epoch (int): Current epoch number.
        train_loss (float): Training loss.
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
            tensorboard_writer.add_scalar('Loss/Train_Batch', train_loss, x_axis)
            if learning_rate is not None:
                tensorboard_writer.add_scalar('Learning_Rate_Batch', learning_rate, x_axis)
        else:  # epoch logging
            tensorboard_writer.add_scalar('Loss/Train_Epoch', train_loss, x_axis)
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
                'global_step': x_axis
            })
            if learning_rate is not None:
                log_dict['learning_rate_batch'] = learning_rate
        else:  # epoch logging
            log_dict['train_loss_epoch'] = train_loss
            if val_l1_loss is not None:
                log_dict['val_l1_loss'] = val_l1_loss
            if val_l2_loss is not None:
                log_dict['val_l2_loss'] = val_l2_loss
            if learning_rate is not None:
                log_dict['learning_rate_epoch'] = learning_rate
                
        wandb.log(log_dict, step=x_axis)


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
        
        val_epochs = getattr(args.diffusion_unet_train, 'val_epochs', 1)
        logger.info(f"[config] val_epochs -> {val_epochs}.")

        Path(args.model_dir).mkdir(parents=True, exist_ok=True)

    # Add the logging parameters to args
    args.use_tensorboard = use_tensorboard
    args.use_wandb = use_wandb
    args.wandb_project = wandb_project
    args.wandb_api_key = wandb_api_key

    # Setup logging systems
    tensorboard_writer, wandb_enabled = setup_logging_systems(args, local_rank, logger)

    unet, checkpoint_info = load_unet(args, device, logger)
    noise_scheduler = define_instance(args, "noise_scheduler")
    include_body_region = unet.module.include_top_region_index_input if dist.is_initialized() else unet.include_top_region_index_input
    check_body_region_disabled(include_body_region)

    train_loader, val_loader = prepare_ct_dataloader(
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

    scale_factor = calculate_scale_factor(train_loader, device, logger)
    optimizer = create_optimizer(unet, args.diffusion_unet_train["lr"])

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
    val_epochs = getattr(args.diffusion_unet_train, 'val_epochs', 1)
    
    # Initialize tracking variables from checkpoint
    last_val_l1_loss = checkpoint_info['val_l1_loss']
    last_val_l2_loss = checkpoint_info['val_l2_loss']
    best_val_l2_loss = checkpoint_info['best_val_l2_loss']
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
                logger.info(f"Previous best validation L2 loss: {best_val_l2_loss:.4f} at epoch {best_epoch}")

    for epoch in range(start_epoch, args.diffusion_unet_train["n_epochs"]):
        loss_torch, current_global_step = train_one_epoch(
            epoch,
            unet,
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
            steps_per_epoch=steps_per_epoch,  # Pass steps per epoch
        )

        loss_torch = loss_torch.tolist()
        
        val_l1_loss_epoch = None
        val_l2_loss_epoch = None
        
        # Run validation every val_epochs
        if (epoch + 1) % val_epochs == 0 and val_loader is not None:
            loss_l1_torch, loss_l2_torch = validate_one_epoch(
                epoch,
                unet,
                val_loader,
                scale_factor,
                noise_scheduler,
                args.noise_scheduler["num_train_timesteps"],
                device,
                logger,
                local_rank,
                amp=amp,
            )
            
            loss_l1_torch = loss_l1_torch.tolist()
            loss_l2_torch = loss_l2_torch.tolist()
            
            if torch.cuda.device_count() == 1 or local_rank == 0:
                val_l1_loss_epoch = loss_l1_torch[0] / loss_l1_torch[1]
                val_l2_loss_epoch = loss_l2_torch[0] / loss_l2_torch[1]
                last_val_l1_loss = val_l1_loss_epoch
                last_val_l2_loss = val_l2_loss_epoch
                logger.info(f"epoch {epoch + 1} validation L1 loss: {val_l1_loss_epoch:.4f}, L2 loss: {val_l2_loss_epoch:.4f}.")
                
                # Check if this is the best validation L2 loss
                if val_l2_loss_epoch < best_val_l2_loss:
                    best_val_l2_loss = val_l2_loss_epoch
                    best_epoch = epoch + 1
                    logger.info(f"New best validation L2 loss: {best_val_l2_loss:.4f} at epoch {best_epoch}")
                    
                    # Save best model checkpoint
                    save_checkpoint_safe(
                        epoch,
                        unet,
                        optimizer,
                        lr_scheduler,
                        train_loss_epoch if 'train_loss_epoch' in locals() else loss_torch[0] / loss_torch[1],
                        args.noise_scheduler["num_train_timesteps"],
                        scale_factor,
                        args.model_dir,
                        args,
                        checkpoint_type="best",
                        val_l2_loss=val_l2_loss_epoch,
                        val_l1_loss=val_l1_loss_epoch,
                        global_step=current_global_step,
                        best_val_l2_loss=best_val_l2_loss,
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

            # Log metrics with proper global step
            log_metrics(
                epoch + 1, 
                train_loss_epoch, 
                val_l1_loss_epoch, 
                val_l2_loss_epoch,
                current_lr,
                tensorboard_writer, 
                wandb_enabled,
                step=current_global_step,  # Use the proper global step
                log_type="epoch"
            )

            save_checkpoint_safe(
                epoch,
                unet,
                optimizer,
                lr_scheduler,
                train_loss_epoch,
                args.noise_scheduler["num_train_timesteps"],
                scale_factor,
                args.model_dir,
                args,
                checkpoint_type="last",
                val_l2_loss=val_l2_loss_epoch,
                val_l1_loss=val_l1_loss_epoch,
                global_step=current_global_step,
                best_val_l2_loss=best_val_l2_loss,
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
            logger.info(f"Training completed. Best validation L2 loss: {best_val_l2_loss:.4f} at epoch {best_epoch}")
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
        default="./configs/environment_diff_unet.json",
        help="Path to environment configuration file",
    )
    parser.add_argument(
        "--model_config",
        type=str,
        default="./configs/config_train_diff_unet.json",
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