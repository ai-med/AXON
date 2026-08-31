import os
import argparse
import numpy as np
import pandas as pd
import nibabel as nib
import torch
import torch.nn.functional as F
from pathlib import Path
from typing import Tuple, List


def load_nifti_as_tensor(nifti_path: str) -> torch.Tensor:
    """Load a NIfTI file and convert to torch tensor."""
    nifti_img = nib.load(nifti_path)
    data = nifti_img.get_fdata()
    # Convert to torch tensor and add batch and channel dimensions
    tensor = torch.from_numpy(data).float().unsqueeze(0).unsqueeze(0)
    return tensor


def psnr(img1: torch.Tensor, img2: torch.Tensor, max_val: float = 1.0) -> torch.Tensor:
    """Calculate Peak Signal-to-Noise Ratio."""
    mse = F.mse_loss(img1, img2)
    if mse == 0:
        return torch.tensor(float('inf'))
    return 20 * torch.log10(torch.tensor(max_val) / torch.sqrt(mse))


def ssim3D(img1: torch.Tensor, img2: torch.Tensor, window_size: int = 11, 
           C1: float = 0.01**2, C2: float = 0.03**2) -> torch.Tensor:
    """
    Calculate 3D Structural Similarity Index.
    Simplified version - for production use, consider using pytorch-msssim or similar.
    """
    # Simple implementation - compute mean SSIM across patches
    # For better results, consider using a proper SSIM implementation
    mu1 = F.avg_pool3d(img1, window_size, stride=1, padding=window_size//2)
    mu2 = F.avg_pool3d(img2, window_size, stride=1, padding=window_size//2)
    
    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2
    
    sigma1_sq = F.avg_pool3d(img1 * img1, window_size, stride=1, padding=window_size//2) - mu1_sq
    sigma2_sq = F.avg_pool3d(img2 * img2, window_size, stride=1, padding=window_size//2) - mu2_sq
    sigma12 = F.avg_pool3d(img1 * img2, window_size, stride=1, padding=window_size//2) - mu1_mu2
    
    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / \
               ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
    
    return ssim_map.mean()


def find_nifti_pairs(root_folder: str) -> List[Tuple[str, str, str]]:
    """
    Find all pairs of generated and real NIfTI files.
    Returns list of tuples: (sample_id, generated_path, real_path)
    """
    root_path = Path(root_folder)
    pairs = []
    
    # Find all generated files
    generated_files = list(root_path.glob("*_syn_CT.nii.gz"))
    

    for gen_file in generated_files:
        # Extract sample ID (e.g., "LIDC-IDRI-0031" from "generated_LIDC-IDRI-0031.nii.gz")
        sample_id = gen_file.name.replace("_syn_CT", "").replace(".nii.gz", "")
        
        # Look for corresponding real file
        #real_file = root_path / f"sample_{sample_id}_gt.nii.gz"
        real_file = root_path / f"{sample_id}_real_CT.nii.gz"

        
        if real_file.exists():
            pairs.append((sample_id, str(gen_file), str(real_file)))
        else:
            print(f"Warning: No matching real file found for {gen_file.name}")

    
    return pairs


def evaluate_pair(generated_path: str, real_path: str) -> Tuple[float, float, float, float]:
    """
    Evaluate a single pair of generated and real NIfTI files.
    Returns: (MAE, MSE, PSNR, SSIM)
    """
    # Load images
    fake_img = load_nifti_as_tensor(generated_path)
    real_img = load_nifti_as_tensor(real_path)

    #print(fake_img.min(), fake_img.max())
    #print(real_img.min(), real_img.max())
    #exit()
    #fake_img = (fake_img - fake_img.min()) / (fake_img.max() - fake_img.min() + 1e-8)
    #real_img = (real_img - real_img.min()) / (real_img.max() - real_img.min() + 1e-8)
    
    
    # Ensure same shape
    if fake_img.shape != real_img.shape:
        print(f"Warning: Shape mismatch - Real: {real_img.shape}, Fake: {fake_img.shape}")
        # You might want to add resizing here if needed
    
    # Calculate metrics
    mae = F.l1_loss(real_img, fake_img).item()
    mse = F.mse_loss(real_img, fake_img).item()
    psnr_val = psnr(real_img, fake_img).item()
    ssim_val = ssim3D(real_img, fake_img).item()
    
    return mae, mse, psnr_val, ssim_val


def main():
    parser = argparse.ArgumentParser(
        description='Evaluate generated NIfTI files against ground truth')
    parser.add_argument('--root_folder', type=str, required=True,
                       help='Root folder containing generated_*.nii.gz and real_*.nii.gz files')
    parser.add_argument('--output_dir', type=str, default=None,
                       help='Output directory for results (default: same as root_folder)')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu',
                       help='Device to use for computation (cuda/cpu)')
    
    args = parser.parse_args()
    
    # Set device
    device = torch.device(args.device)
    print(f"Using device: {device}")
    
    # Set output directory
    output_dir = args.output_dir if args.output_dir else args.root_folder
    os.makedirs(output_dir, exist_ok=True)
    
    # Find all pairs
    print(f"Searching for NIfTI pairs in: {args.root_folder}")
    pairs = find_nifti_pairs(args.root_folder)
    print(f"Found {len(pairs)} pairs of files")
    
    if len(pairs) == 0:
        print("No valid pairs found! Exiting.")
        return
    
    # Evaluate all pairs
    results = []
    
    for idx, (sample_id, gen_path, real_path) in enumerate(pairs):
        print(f"Processing [{idx+1}/{len(pairs)}]: {sample_id}")
        
        mae, mse, psnr_val, ssim_val = evaluate_pair(
            gen_path, real_path)


        results.append({
            'ID': sample_id,
            'MAE': mae,
            'MSE': mse,
            'PSNR': psnr_val,
            'SSIM': ssim_val
        })
        
        print(f"  MAE: {mae:.6f}, MSE: {mse:.6f}, PSNR: {psnr_val:.6f}, SSIM: {ssim_val:.6f}")
            
    
    # Create DataFrame
    df = pd.DataFrame(results)
    
    # Calculate statistics
    print("\n" + "="*80)
    print(f"EVALUATION RESULTS - Total samples: {len(results)}")
    print("="*80)
    
    for metric in ['MAE', 'MSE', 'PSNR', 'SSIM']:
        mean_val = df[metric].mean()
        std_val = df[metric].std()
        median_val = df[metric].median()
        max_val = df[metric].max()
        min_val = df[metric].min()
        
        print(f"\n{metric}:")
        print(f"  Mean:   {mean_val:.6f}")
        print(f"  Std:    {std_val:.6f}")
        print(f"  Median: {median_val:.6f}")
        print(f"  Max:    {max_val:.6f}")
        print(f"  Min:    {min_val:.6f}")
    
    # Save results
    csv_path = os.path.join(output_dir, 'evaluation_results.csv')
    df.to_csv(csv_path, index=False)
    print(f"\nResults saved to: {csv_path}")
    
    # Save summary statistics
    summary_path = os.path.join(output_dir, 'evaluation_summary.txt')
    with open(summary_path, 'w') as f:
        f.write(f"Total samples evaluated: {len(results)}\n\n")
        for metric in ['MAE', 'MSE', 'PSNR', 'SSIM']:
            f.write(f"{metric}:\n")
            f.write(f"  Mean:   {df[metric].mean():.6f}\n")
            f.write(f"  Std:    {df[metric].std():.6f}\n")
            f.write(f"  Median: {df[metric].median():.6f}\n")
            f.write(f"  Max:    {df[metric].max():.6f}\n")
            f.write(f"  Min:    {df[metric].min():.6f}\n\n")
    
    print(f"Summary saved to: {summary_path}")


if __name__ == "__main__":
    main()