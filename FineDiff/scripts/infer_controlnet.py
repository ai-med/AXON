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
from scripts.evaluation.ssim import ssim3D 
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
from scripts.models.controlnet_maisi import ControlNetMaisi

from .diff_model_setting import initialize_distributed, load_config, setup_logging
from .utils import define_instance, prepare_controlnet_dataloader

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.config import load_common_config, datalist_path
from common.config import hu_range as common_hu_range



def save_tensor_as_nifti(
    vol_5d: torch.Tensor,
    out_path: str,
    spacing=(1.0, 1.0, 1.0),
    origin=(0.0, 0.0, 0.0),
    direction: np.ndarray | None = None
):
    """
    Save a 5D torch tensor shaped [1, 1, D, H, W] as a NIfTI file.
    """
    if vol_5d.ndim == 5:
        assert vol_5d.shape[0] == 1 and vol_5d.shape[1] == 1, \
            f"Expected [1,1,D,H,W], got {tuple(vol_5d.shape)}"
        vol = vol_5d.squeeze(0).squeeze(0)
    elif vol_5d.ndim == 3:
        vol = vol_5d
    else:
        raise ValueError(f"Expected 5D [1,1,D,H,W] or 3D [D,H,W], got {vol_5d.ndim}D.")

    vol_np = vol.detach().cpu().to(torch.float32).numpy()

    if direction is None:
        direction = np.eye(3, dtype=np.float64)
    direction = np.asarray(direction, dtype=np.float64)
    if direction.shape != (3, 3):
        raise ValueError("direction must be a 3x3 matrix.")

    dz, dy, dx = spacing
    affine = np.eye(4, dtype=np.float64)
    affine[:3, :3] = direction @ np.diag([dz, dy, dx])
    affine[:3, 3] = np.asarray(origin, dtype=np.float64)

    img = nib.Nifti1Image(vol_np, affine)
    img.set_data_dtype(np.float32)
    nib.save(img, out_path)


def to_pm1_global(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    Scale the entire tensor globally to [-1, 1].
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
    """
    if img1.dtype != torch.float32 and img1.dtype != torch.float64:
        img1 = img1.float()
    if img2.dtype != torch.float32 and img2.dtype != torch.float64:
        img2 = img2.float()

    if first_dim_is_batch:
        n1, n2 = img1.shape[0], img2.shape[0]
        n = min(n1, n2)
        img1 = img1[:n]
        img2 = img2[:n]
        if img1.shape[1:] != img2.shape[1:]:
            raise ValueError(f"Non-batch shapes must match, got {img1.shape[1:]} vs {img2.shape[1:]}")
        reduce_dims = tuple(range(1, img1.ndim))
    else:
        if img1.shape != img2.shape:
            raise ValueError(f"Shapes must match, got {img1.shape} vs {img2.shape}")
        reduce_dims = tuple(range(img1.ndim))

    mse = torch.mean((img1 - img2) ** 2, dim=reduce_dims)

    if max_val is None:
        data_max = torch.maximum(img1, img2).amax(dim=reduce_dims)
        data_min = torch.minimum(img1, img2).amin(dim=reduce_dims)
        vmax = (data_max - data_min).clamp_min(eps)
    else:
        vmax = torch.as_tensor(max_val, dtype=img1.dtype, device=img1.device)

    psnr_val = torch.where(
        mse > 0,
        20.0 * torch.log10(vmax) - 10.0 * torch.log10(mse + eps),
        torch.full_like(mse, float("inf"))
    )
    return psnr_val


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
    for param in controlnet.parameters():
        param.requires_grad = True

    return controlnet


def test_model(
    unet: torch.nn.Module,
    controlnet: torch.nn.Module,
    test_loader: DataLoader,
    scale_factor: torch.Tensor,
    noise_scheduler: torch.nn.Module,
    num_train_timesteps: int,
    device: torch.device,
    logger: logging.Logger,
    local_rank: int,
    output_dir: str = None,
    save_outputs: bool = False,
    amp: bool = True,
) -> dict:
    """
    Test the model and compute metrics.
    
    Returns:
        dict: Dictionary containing average metrics and per-sample results
    """

    random.seed(42)


    # Set models to eval mode
    unet.eval()
    controlnet.eval()
    
    # Check model configuration
    include_body_region = unet.module.include_top_region_index_input if dist.is_initialized() else unet.include_top_region_index_input
    include_modality = (unet.module.num_class_embeds if dist.is_initialized() else unet.num_class_embeds) is not None
    
    if local_rank == 0:
        logger.info("Starting model testing...")
        logger.info(f"Total test samples: {len(test_loader.dataset)}")
    
    # Initialize metric accumulators
    all_metrics = {
        'psnr': [],
        'ssim': [],
        'mse': [],
        'mae': [],
        'sample_ids': []
    }
    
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
    
    # Create output directory if needed
    if save_outputs and output_dir and local_rank == 0:
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        logger.info(f"Outputs will be saved to: {output_dir}")
    

    # Progress bar for test samples
    if local_rank == 0:
        pbar = tqdm(total=len(test_loader), desc="Testing", unit="batch")
    
    with torch.no_grad():
        for batch_idx, test_data in enumerate(test_loader):
            # Load data
            sample_ids = test_data["id"] if "id" in test_data else [f"sample_{batch_idx}"]
            images = test_data["image"].to(device)
            images = images * scale_factor
            
            test_data["bbm_output"] = torch.cat([test_data["label_front"], test_data["label_side"]], dim=1)

            bbm_output = test_data["bbm_output"].to(device)
            bbm_output = bbm_output * scale_factor
            
            spacing_tensor = test_data["spacing"].to(device)
            
            if include_body_region:
                top_region_index_tensor = test_data["top_region_index"].to(device)
                bottom_region_index_tensor = test_data["bottom_region_index"].to(device)
            
            if include_modality:
                modality_tensor = torch.ones((len(images),), dtype=torch.long).to(device)
            
            with autocast("cuda", enabled=amp):
                # Start from pure noise
                latents = torch.randn_like(images)
                
                # Setup timesteps for denoising
                T = getattr(getattr(noise_scheduler, "config", noise_scheduler), "num_train_timesteps", num_train_timesteps)
                t_start = min(num_infer_steps, T - 1)
                timesteps = get_timesteps(t_start, 100)
                
                # Initial timestep
                t_star = torch.full((1,), t_start, device=device, dtype=torch.long)
                
                # Create progress bar for denoising loop (only for rank 0)
                if local_rank == 0:
                    timestep_pbar = tqdm(
                        enumerate(timesteps),
                        total=len(timesteps),
                        desc=f"Denoising batch {batch_idx+1}/{len(test_loader)}",
                        leave=False,
                        unit="step"
                    )
                else:
                    timestep_pbar = enumerate(timesteps)
                
                # Denoising loop
                for i, t in timestep_pbar:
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
                    
                    # Update timestep progress bar with current timestep value
                    if local_rank == 0:
                        timestep_pbar.set_postfix({'t': t.item()})
                
                # Close timestep progress bar
                if local_rank == 0:
                    timestep_pbar.close()
                
                # Scale back and normalize to [0, 1]
                generated = latents / scale_factor
                images = images / scale_factor



                gt_n = images
                pred_n = generated

                global_min = torch.min(gt_n.min(), pred_n.min())
                global_max = torch.max(gt_n.max(), pred_n.max())

                gt_n = (gt_n - global_min) / (global_max - global_min)
                pred_n = (pred_n - global_min) / (global_max - global_min)


                # Calculate metrics for each sample in the batch
                for sample_idx in range(gt_n.shape[0]):
                    gt_sample = gt_n[sample_idx:sample_idx+1]
                    pred_sample = pred_n[sample_idx:sample_idx+1]
                    
                    # PSNR
                    psnr = psnr_nd(gt_sample, pred_sample).item()
                    
                    # SSIM
                    ssim_val = ssim3D(pred_sample, gt_sample)
                    if hasattr(ssim_val, 'item'):
                        ssim_val = ssim_val.item()
                    
                    # MSE (Mean Squared Error)
                    mse = torch.mean((pred_sample - gt_sample) ** 2).item()
                    
                    # MAE (Mean Absolute Error)
                    mae = torch.mean(torch.abs(pred_sample - gt_sample)).item()
                    
                    # Store metrics
                    all_metrics['psnr'].append(psnr)
                    all_metrics['ssim'].append(ssim_val)
                    all_metrics['mse'].append(mse)
                    all_metrics['mae'].append(mae)
                    all_metrics['sample_ids'].append(sample_ids[sample_idx] if sample_idx < len(sample_ids) else f"sample_{batch_idx}_{sample_idx}")
                    
                    # Save outputs if requested
                    if save_outputs and output_dir and local_rank == 0:
                        sample_id = sample_ids[sample_idx] if sample_idx < len(sample_ids) else f"sample_{batch_idx}_{sample_idx}"
                        
                        # Save generated volume
                        save_tensor_as_nifti(
                            pred_sample,
                            os.path.join(output_dir, f"{sample_id}_generated.nii.gz")
                        )
                        
                        # Save ground truth volume
                        save_tensor_as_nifti(
                            gt_sample,
                            os.path.join(output_dir, f"{sample_id}_ground_truth.nii.gz")
                        )
                        
            
            # Update progress bar
            if local_rank == 0:
                pbar.update(1)
                current_metrics = {
                    'PSNR': f"{np.mean(all_metrics['psnr']):.2f}",
                    'SSIM': f"{np.mean(all_metrics['ssim']):.3f}",
                    'MSE': f"{np.mean(all_metrics['mse']):.4f}",
                    'MAE': f"{np.mean(all_metrics['mae']):.4f}"
                }
                pbar.set_postfix(current_metrics)
    
    # Close progress bar
    if local_rank == 0:
        pbar.close()
    
    # Calculate statistics
    results = {
        'mean_psnr': np.mean(all_metrics['psnr']),
        'std_psnr': np.std(all_metrics['psnr']),
        'mean_ssim': np.mean(all_metrics['ssim']),
        'std_ssim': np.std(all_metrics['ssim']),
        'mean_mse': np.mean(all_metrics['mse']),
        'std_mse': np.std(all_metrics['mse']),
        'mean_mae': np.mean(all_metrics['mae']),
        'std_mae': np.std(all_metrics['mae']),
        'per_sample_metrics': all_metrics
    }
    
    return results


def save_results(results: dict, output_dir: str, logger: logging.Logger):
    """
    Save test results to files.
    """
    # Save summary statistics
    summary_file = os.path.join(output_dir, "test_summary.txt")
    with open(summary_file, 'w') as f:
        f.write("="*50 + "\n")
        f.write("TEST RESULTS SUMMARY\n")
        f.write("="*50 + "\n")
        f.write(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        
        f.write("AVERAGE METRICS:\n")
        f.write("-"*30 + "\n")
        f.write(f"PSNR: {results['mean_psnr']:.4f} ± {results['std_psnr']:.4f}\n")
        f.write(f"SSIM: {results['mean_ssim']:.4f} ± {results['std_ssim']:.4f}\n")
        f.write(f"MSE:  {results['mean_mse']:.6f} ± {results['std_mse']:.6f}\n")
        f.write(f"MAE:  {results['mean_mae']:.6f} ± {results['std_mae']:.6f}\n")
        f.write("="*50 + "\n")
    
    # Save per-sample results to CSV
    per_sample_df = pd.DataFrame({
        'sample_id': results['per_sample_metrics']['sample_ids'],
        'psnr': results['per_sample_metrics']['psnr'],
        'ssim': results['per_sample_metrics']['ssim'],
        'mse': results['per_sample_metrics']['mse'],
        'mae': results['per_sample_metrics']['mae']
    })
    csv_file = os.path.join(output_dir, "per_sample_metrics.csv")
    per_sample_df.to_csv(csv_file, index=False)
    
    # Save full results as JSON
    json_results = {
        'timestamp': datetime.now().isoformat(),
        'mean_psnr': float(results['mean_psnr']),
        'std_psnr': float(results['std_psnr']),
        'mean_ssim': float(results['mean_ssim']),
        'std_ssim': float(results['std_ssim']),
        'mean_mse': float(results['mean_mse']),
        'std_mse': float(results['std_mse']),
        'mean_mae': float(results['mean_mae']),
        'std_mae': float(results['std_mae']),
    }
    json_file = os.path.join(output_dir, "test_results.json")
    with open(json_file, 'w') as f:
        json.dump(json_results, f, indent=2)
    
    logger.info(f"Results saved to: {output_dir}")


def diff_model_test(
    env_config_path: str,
    model_config_path: str,
    model_def_path: str,
    test_ckpt_filepath: str,
    num_gpus: int = 1,
    amp: bool = True,
    output_dir: str = None,
    save_outputs: bool = False,
    common_config: str = None,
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
    args = load_config(env_config_path, model_config_path, model_def_path)

    # Apply the shared AXON configuration (dataset location, resolution, HU clipping)
    common = load_common_config(common_config)
    args.embedding_base_dir = common["data"]["base_dir"]
    args.json_data_list = datalist_path(common)
    args.diffusion_unet_train["fold"] = common["data"]["fold"]
    _volume = common["resolution"]["volume"]
    args.diffusion_unet_train["ct_size"] = [_volume, _volume, _volume]
    args.hu_range = common_hu_range(common)

    args.test_ckpt_filepath = test_ckpt_filepath
    
    local_rank, world_size, device = initialize_distributed(num_gpus)
    logger = setup_logging("testing")

    logger.info(f"Using {device} of {world_size}")

    if local_rank == 0:
        logger.info("="*60)
        logger.info("DIFFUSION MODEL TESTING")
        logger.info("="*60)
        logger.info(f"Test checkpoint: {test_ckpt_filepath}")
        logger.info(f"Data root: {args.embedding_base_dir}")
        logger.info(f"Data list: {args.json_data_list}")
        logger.info(f"Number of timesteps: {args.noise_scheduler['num_train_timesteps']}")
        
        if output_dir:
            Path(output_dir).mkdir(parents=True, exist_ok=True)
            logger.info(f"Output directory: {output_dir}")

    # Load models
    unet, scale_factor = load_unet(args, device, logger)
    controlnet = load_controlnet(args, device, logger, unet)
    
    logger.info(f"Scale factor: {scale_factor}")
    
    # Initialize noise scheduler
    noise_scheduler = define_instance(args, "noise_scheduler")
    
    # Prepare test data loader (using validation split)
    _, _, test_loader = prepare_controlnet_dataloader(
        args.json_data_list,
        args.embedding_base_dir,
        batch_size=1,  # Use batch size of 1 for testing
        fold=args.diffusion_unet_train['fold'],
        cache_rate=args.diffusion_unet_train["cache_rate"],
        rank=local_rank,
        world_size=world_size,
        ct_size=args.diffusion_unet_train['ct_size'],
        hu_range=args.hu_range,
    )
    
    if local_rank == 0:
        logger.info(f"Number of test samples: {len(test_loader.dataset)}")
        logger.info("Starting inference...")
    
    # Run testing
    results = test_model(
        unet=unet,
        controlnet=controlnet,
        test_loader=test_loader,
        scale_factor=scale_factor,
        noise_scheduler=noise_scheduler,
        num_train_timesteps=args.noise_scheduler["num_train_timesteps"],
        device=device,
        logger=logger,
        local_rank=local_rank,
        output_dir=output_dir,
        save_outputs=save_outputs,
        amp=amp,
    )
    
    # Print and save results
    if local_rank == 0:
        logger.info("\n" + "="*60)
        logger.info("TEST RESULTS")
        logger.info("="*60)
        logger.info(f"PSNR: {results['mean_psnr']:.4f} ± {results['std_psnr']:.4f}")
        logger.info(f"SSIM: {results['mean_ssim']:.4f} ± {results['std_ssim']:.4f}")
        logger.info(f"MSE:  {results['mean_mse']:.6f} ± {results['std_mse']:.6f}")
        logger.info(f"MAE:  {results['mean_mae']:.6f} ± {results['std_mae']:.6f}")
        logger.info("="*60)
        
        if output_dir:
            save_results(results, output_dir, logger)
    
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Diffusion Model Testing")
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
        help="Path to model configuration",
    )
    parser.add_argument(
        "--model_def",
        type=str,
        default="./configs/config_network.json",
        help="Path to model definition file"
    )
    parser.add_argument(
        "--test_ckpt_filepath",
        type=str,
        required=True,
        help="Path to the trained model checkpoint to test"
    )
    parser.add_argument(
        "--num_gpus",
        type=int,
        default=1,
        help="Number of GPUs to use for testing"
    )
    parser.add_argument(
        "--no_amp",
        dest="amp",
        action="store_false",
        help="Disable automatic mixed precision"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./test_results",
        help="Directory to save test results and outputs"
    )
    parser.add_argument(
        "--save_outputs",
        action="store_true",
        help="Save generated volumes as NIfTI files"
    )
    parser.add_argument(
        "--common_config", type=str, default=None,
        help="Path to the shared AXON config (default: <repo>/configs/common.yaml)"
    )

    args = parser.parse_args()
    
    diff_model_test(
        args.env_config,
        args.model_config,
        args.model_def,
        args.test_ckpt_filepath,
        args.num_gpus,
        args.amp,
        args.output_dir,
        args.save_outputs,
        args.common_config,
    )