import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import numpy as np
import torch
import yaml
import RRDBNet_arch as arch
import argparse
from data.load_data_utils import prepare_json_low_dataloader
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.config import load_common_config, hu_range, volume_size, wandb_project, datalist_path

import omegaconf.dictconfig
from torch.amp import autocast 
import torch.nn.functional as F
from evaluation.ssim import *
import torch
import torch.nn as nn
from tqdm import tqdm
import nibabel as nib


def psnr(img1, img2):
    """
    Args:
        img1: (n, c, h, w, l)
    """
    v_max = 1.
    # (n,)
    min_batch = min(img1.shape[0], img2.shape[0])
    img1, img2 = map(lambda t: t[:min_batch], (img1, img2))

    mse = torch.mean((img1 - img2)**2, dim=[2, 3, 4])
    return 20 * torch.log10(v_max / torch.sqrt(mse))

def dict2namespace(config):
    namespace = argparse.Namespace()
    for key, value in config.items():
        if isinstance(value, dict) or isinstance(value, omegaconf.dictconfig.DictConfig):
            new_value = dict2namespace(value)
        else:
            new_value = value
        setattr(namespace, key, new_value)
    return namespace

def load_model_for_testing(config, device):
    """Load trained model for testing"""
    model = arch.RRDBNet(1, 1, config.nf, config.num_rrdba, gc=32).to(device)
    
    # Load checkpoint
    checkpoint_path = config.checkpoint_path
    assert os.path.isfile(checkpoint_path), f"Checkpoint not found at {checkpoint_path}"
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    print(f"✅ Loaded model from {checkpoint_path}")
    
    if 'epoch' in checkpoint:
        print(f"Model was trained for {checkpoint['epoch']} epochs")
    if 'best_psnr' in checkpoint:
        print(f"Best training PSNR was {checkpoint['best_psnr']:.4f}")
    
    return model

def save_nifti(tensor, filepath, affine=None):
    """Save a tensor as NIfTI file"""
    # Convert tensor to numpy and squeeze if necessary
    if isinstance(tensor, torch.Tensor):
        array = tensor.detach().cpu().numpy()
    else:
        array = tensor
    
    # Remove batch and channel dimensions if present
    if array.ndim == 5:  # (1, 1, H, W, D)
        array = array[0, 0]
    elif array.ndim == 4:  # (1, H, W, D)
        array = array[0]
    elif array.ndim == 3:  # (H, W, D)
        pass
    else:
        raise ValueError(f"Unexpected array shape: {array.shape}")
    
    # Convert to float32 for NIfTI compatibility
    if array.dtype == np.float16:
        array = array.astype(np.float32)
    
    # Clamp values to reasonable range for medical images (0-1 range expected)
    array = np.clip(array, 0, 1)
    
    # Create affine matrix if not provided
    if affine is None:
        affine = np.eye(4)
    
    # Create and save NIfTI image
    nifti_img = nib.Nifti1Image(array, affine)
    nib.save(nifti_img, filepath)

def test(config):
    device = torch.device(config.device)
    
    # Create output directory
    sample_dir = os.path.join(config.output_dir, config.trial_name, "samples")
    os.makedirs(sample_dir, exist_ok=True)
    
    # Load model
    model = load_model_for_testing(config, device)
    
    # Load data (only need validation loader)
    use_amp = config.type.lower() == "fp16"
    _, val_loader, test_loader = prepare_json_low_dataloader(
        json_data_list=config.json_data_list,
        data_base_dir=config.data_base_dir,
        batch_size=1,  # Use batch size 1 for testing to save individual samples
        fold=config.fold,
        cache_rate=config.cache_rate,
        rank=config.rank,
        augmentatin_factor_train=config.augmentatin_factor_train,
        augmentatin_factor_val=config.augmentatin_factor_val,
        augmentatin_factor_test=config.augmentatin_factor_test,
        world_size=config.world_size,
        shuffle=False,  # Don't shuffle for consistent testing
        hr_ct_size=config.hr_ct_size,
        lr_ct_size=config.lr_ct_size,
        hu_range=getattr(config, 'hu_range', (-100, 900)),
    )
    
    print(f"Number of Validation Samples: {len(test_loader)}")
    
    # Initialize metrics
    total_mae = 0.0
    total_mse = 0.0
    total_psnr = 0.0
    total_ssim = 0.0
    num_samples = 0
    
    # Testing loop
    progress_bar = tqdm(test_loader, desc="Testing")
    
    with torch.no_grad():
        for idx, batch in enumerate(progress_bar):
            image_lr = batch['image_lowres'].to(device)
            image_gt = batch['image_original'].to(device)
            
            image_lr = image_lr.to(dtype=torch.float16 if use_amp else torch.float32)
            image_gt = image_gt.to(dtype=torch.float16 if use_amp else torch.float32)

            # Get sample identifier if available
            sample_id = batch.get('id', [f'sample_{idx:04d}'])[0]
            

            image_gt = torch.flip(image_gt, dims=[2])    # flip along the 3rd dimension
            image_lr = torch.flip(image_lr, dims=[2])    # flip along the 3rd dimension
            

            # Forward pass
            with autocast(enabled=use_amp, device_type=device.type):
                output = model(image_lr).clamp_(0, 1)
                
            
            # Calculate metrics (add small epsilon to prevent division by zero)
            mae = F.l1_loss(image_gt, output)
            mse = F.mse_loss(image_gt, output)
            
            # Safe PSNR calculation
            mse_val = mse.item()
            if mse_val > 0:
                psnr_val = 20 * torch.log10(torch.tensor(1.0) / torch.sqrt(torch.tensor(mse_val)))
            else:
                psnr_val = torch.tensor(float('inf'))
            

            # Safe SSIM calculation
            SSIM = ssim3D(image_gt, output) 
            
            # Accumulate metrics (handle inf/nan values)
            mae_val = mae.item() if not (torch.isnan(mae) or torch.isinf(mae)) else 0.0
            mse_val = mse.item() if not (torch.isnan(mse) or torch.isinf(mse)) else 0.0
            psnr_val_item = psnr_val.item() if not (torch.isnan(psnr_val) or torch.isinf(psnr_val)) else 0.0
            ssim_val_item = SSIM.mean().item() 
            
            total_mae += mae_val
            total_mse += mse_val
            total_psnr += psnr_val_item
            total_ssim += ssim_val_item
            num_samples += 1
            
            # Update progress bar
            progress_bar.set_postfix_str(
                f"MAE: {mae_val:.6f}, MSE: {mse_val:.6f}, "
                f"PSNR: {psnr_val_item:.6f}, SSIM: {ssim_val_item:.6f}"
            )
            
            # Save NIfTI files
            try:
                # Save original (ground truth)
                gt_filepath = os.path.join(sample_dir, f"{sample_id}_original.nii.gz")
                save_nifti(image_gt, gt_filepath)
                
                # Save low-resolution input
                lr_filepath = os.path.join(sample_dir, f"{sample_id}_input_lr.nii.gz")
                save_nifti(image_lr, lr_filepath)
                
                # Save model output (super-resolved)
                #sr_filepath = os.path.join(sample_dir, f"{sample_id}_output_sr.nii.gz")
                #save_nifti(output, sr_filepath)
                
            except Exception as e:
                print(f"Warning: Could not save NIfTI files for sample {sample_id}: {e}")
            
            # Clean up memory
            del batch, image_lr, image_gt, output, mae, mse, psnr_val
            
            if idx % 10 == 0:
                torch.cuda.empty_cache()

    
    # Calculate final metrics
    avg_mae = total_mae / num_samples
    avg_mse = total_mse / num_samples
    avg_psnr = total_psnr / num_samples
    avg_ssim = total_ssim / num_samples
    
    # Print results
    print("\n" + "="*60)
    print("FINAL TEST RESULTS")
    print("="*60)
    print(f"Number of samples: {num_samples}")
    print(f"Average MAE:  {avg_mae:.6f}")
    print(f"Average MSE:  {avg_mse:.6f}")
    print(f"Average PSNR: {avg_psnr:.6f} dB")
    print(f"Average SSIM: {avg_ssim:.6f}")
    print("="*60)
    
    # Save results to file
    results_file = os.path.join(sample_dir, "test_results.txt")
    with open(results_file, 'w') as f:
        f.write("TEST RESULTS\n")
        f.write("="*40 + "\n")
        f.write(f"Config file: {args.config}\n")
        f.write(f"Checkpoint: {config.checkpoint_path}\n")
        f.write(f"Number of samples: {num_samples}\n")
        f.write(f"Average MAE:  {avg_mae:.6f}\n")
        f.write(f"Average MSE:  {avg_mse:.6f}\n")
        f.write(f"Average PSNR: {avg_psnr:.6f} dB\n")
        f.write(f"Average SSIM: {avg_ssim:.6f}\n")
    
    print(f"Results saved to: {results_file}")
    print(f"NIfTI files saved to: {sample_dir}")
    
    # Final cleanup
    torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test trained super-resolution model")
    
    parser.add_argument('-c', '--config', type=str, default='configs/sr.yaml', 
                       help='Path to the config file')
    parser.add_argument('--common_config', type=str, default=None,
                        help='Path to the shared AXON config (default: <repo>/configs/common.yaml)')
    
    args = parser.parse_args()
    
    # Load config
    with open(args.config, 'r') as f:
        dict_config = yaml.load(f, Loader=yaml.FullLoader)
    
    namespace_config = dict2namespace(dict_config)

    # Apply the shared AXON configuration (dataset location, resolution,
    # HU clipping, wandb) on top of the stage config.
    common = load_common_config(args.common_config)
    namespace_config.json_data_list = datalist_path(common)
    namespace_config.data_base_dir = common["data"]["base_dir"]
    namespace_config.fold = common["data"]["fold"]
    namespace_config.lr_ct_size = volume_size(common, "volume")
    namespace_config.hr_ct_size = volume_size(common, "volume_sr")
    namespace_config.hu_range = hu_range(common)
    namespace_config.use_wandb = (
        getattr(namespace_config, "use_wandb", True) and common["wandb"].get("enabled", True)
    )
    if getattr(namespace_config, "wandb_project", None) is None:
        namespace_config.wandb_project = wandb_project(common, "SR")

    
    # Ensure required config parameters
    if not hasattr(namespace_config, 'output_dir'):
        raise ValueError("Config must contain 'output_dir' parameter")
        
    if not hasattr(namespace_config, 'trial_name'):
        raise ValueError("Config must contain 'trial_name' parameter")
    
    if not hasattr(namespace_config, 'checkpoint_path'):
        raise ValueError("Config must contain 'checkpoint_path' parameter pointing to trained model")
    
    test(namespace_config)