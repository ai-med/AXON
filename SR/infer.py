import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import numpy as np
import torch
import yaml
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


def load_model_for_inference(config, device):
    """Load trained model for inference"""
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
        print(f"Best training PSNR: {checkpoint['best_psnr']:.4f}")
    
    return model


def load_nifti(filepath):
    """Load a NIfTI file and return tensor and affine matrix"""
    nifti_img = nib.load(filepath)
    array = nifti_img.get_fdata().astype(np.float32)
    affine = nifti_img.affine
    
    # Convert to tensor with shape (1, 1, H, W, D)
    tensor = torch.from_numpy(array).float()
    if tensor.ndim == 3:
        tensor = tensor.unsqueeze(0).unsqueeze(0)  # Add batch and channel dims
    elif tensor.ndim == 4:
        tensor = tensor.unsqueeze(0)  # Add batch dim
    
    return tensor, affine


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


def resize_volume(volume, target_size, mode='trilinear'):
    """
    Resize a volume to target size
    Args:
        volume: tensor of shape (1, 1, H, W, D)
        target_size: tuple of (H, W, D) for target dimensions
        mode: interpolation mode
    """
    return F.interpolate(volume, size=target_size, mode=mode, align_corners=False)


def inference(config, source_folder, output_folder):
    """
    Run inference on all NIfTI files in source folder
    
    Args:
        config: Configuration namespace
        source_folder: Path to folder containing input NIfTI files
        output_folder: Path to folder where output files will be saved
    """
    device = torch.device(config.device)
    
    # Create output directory
    os.makedirs(output_folder, exist_ok=True)
    
    # Load model
    model = load_model_for_inference(config, device)
    
    # Get list of NIfTI files
    source_path = Path(source_folder)
    nifti_files = list(source_path.glob("*.nii")) + list(source_path.glob("*.nii.gz"))
    
    if not nifti_files:
        print(f"No NIfTI files found in {source_folder}")
        return
    
    print(f"Found {len(nifti_files)} NIfTI files to process")
    
    # Determine if using mixed precision
    use_amp = config.type.lower() == "fp16" if hasattr(config, 'type') else False
    
    # Get expected input size from config
    lr_size = config.lr_ct_size if hasattr(config, 'lr_ct_size') else None
    hr_size = config.hr_ct_size if hasattr(config, 'hr_ct_size') else None
    
    # Process each file
    progress_bar = tqdm(nifti_files, desc="Processing")
    
    with torch.no_grad():
        for nifti_path in progress_bar:
            try:
                # Update progress bar
                progress_bar.set_description(f"Processing {nifti_path.name}")
                
                # Load NIfTI file
                input_tensor, affine = load_nifti(nifti_path)
                original_shape = input_tensor.shape[2:]  # (H, W, D)
                
                # Move to device and set dtype
                input_tensor = input_tensor.to(device)
                input_tensor = input_tensor.to(dtype=torch.float16 if use_amp else torch.float32)
                
                # Resize to expected input size if specified
                if lr_size is not None and original_shape != lr_size:
                    print(f"  Resizing input from {original_shape} to {lr_size}")
                    input_tensor = resize_volume(input_tensor, lr_size)
                
                # Forward pass through model
                with autocast(enabled=use_amp, device_type=device.type):
                    output = model(input_tensor).clamp_(0, 1)
                
                # Resize output to target size if specified
                if hr_size is not None:
                    output_shape = output.shape[2:]
                    if output_shape != hr_size:
                        print(f"  Resizing output from {output_shape} to {hr_size}")
                        output = resize_volume(output, hr_size)
                
                # Prepare output filename
                output_filename = f"sr_{nifti_path.name}"
                output_path = Path(output_folder) / output_filename
                
                # Save output NIfTI
                save_nifti(output, output_path, affine)
                
                print(f"  ✓ Saved: {output_path}")
                
                # Clean up memory
                del input_tensor, output
                torch.cuda.empty_cache()
                
            except Exception as e:
                print(f"  ✗ Error processing {nifti_path.name}: {e}")
                continue
    
    print(f"\n✅ Inference complete! Processed {len(nifti_files)} files")
    print(f"Output files saved to: {output_folder}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run super-resolution inference on NIfTI files")
    
    parser.add_argument('-c', '--config', type=str, required=True,
                       help='Path to the config file')
    parser.add_argument('-s', '--source', type=str, required=True,
                       help='Path to source folder containing NIfTI files')
    parser.add_argument('-o', '--output', type=str, required=True,
                       help='Path to output folder for super-resolved NIfTI files')
    parser.add_argument('--device', type=str, default=None,
                       help='Device to use (e.g., cuda:0, cpu). Overrides config if specified')
    parser.add_argument('--fp16', action='store_true',
                       help='Use mixed precision (FP16) inference. Overrides config if specified')
    
    args = parser.parse_args()
    
    # Check if source folder exists
    if not os.path.exists(args.source):
        raise ValueError(f"Source folder does not exist: {args.source}")
    
    # Load config
    with open(args.config, 'r') as f:
        dict_config = yaml.load(f, Loader=yaml.FullLoader)
    
    namespace_config = dict2namespace(dict_config)
    
    # Override config with command line arguments if provided
    if args.device is not None:
        namespace_config.device = args.device
    if args.fp16:
        namespace_config.type = "fp16"
    
    # Ensure required config parameters
    if not hasattr(namespace_config, 'checkpoint_path'):
        raise ValueError("Config must contain 'checkpoint_path' parameter pointing to trained model")
    
    if not hasattr(namespace_config, 'device'):
        namespace_config.device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    if not hasattr(namespace_config, 'nf'):
        raise ValueError("Config must contain 'nf' parameter (number of features)")
    
    if not hasattr(namespace_config, 'num_rrdba'):
        raise ValueError("Config must contain 'num_rrdba' parameter (number of RRDB blocks)")
    
    # Run inference
    inference(namespace_config, args.source, args.output)