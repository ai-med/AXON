import argparse
import os
import sys
import yaml
import copy
import torch
import random
import numpy as np
import csv

from pathlib import Path

# The generation pipeline reuses the CoarseDiff implementation (model,
# runner, dataloader) instead of shipping its own copy of that code.
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))                 # common.*
sys.path.insert(0, str(REPO_ROOT / "CoarseDiff"))  # model/, runners/, utils, Register

from common.config import load_common_config, hu_range, views, datalist_path, volume_size

from utils import dict2namespace, get_runner, namespace2dict
import torch.multiprocessing as mp
import torch.distributed as dist
from runners.utils import prepare_xray_ct_dataloader, ResizeCustomd
import torch.nn.functional as F

from finediff.infer import diff_model_infer

from sr.infer import inference
from monai.transforms import Resize
from torch.utils.data import ConcatDataset, DataLoader


import nibabel as nib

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

def parse_args_and_config():
    parser = argparse.ArgumentParser(description=globals()['__doc__'])

    parser.add_argument('-c', '--config_bbm', type=str, default='configs/pipeline.yaml', help='Path to the config file')
    parser.add_argument('--common_config', type=str, default=None,
                        help='Path to the shared AXON config (default: <repo>/configs/common.yaml)')
    parser.add_argument('-s', '--seed', type=int, default=6666, help='Random seed')
    parser.add_argument('-r', '--result_path', type=str, default='results', help="The directory to save results")
    parser.add_argument('--gpu_id', type=str, default='0', help='gpu id, 0,1,2,3')
    parser.add_argument('--resume_model_bbm', type=str, default=None, help='bbm model checkpoint')
    
    parser.add_argument('--finediff_network_config', type=str, default=None)
    parser.add_argument('--finediff_controlnet_ckpt', type=str, default=None)
    parser.add_argument('--finediff_train_config', type=str, default=None)
    parser.add_argument('--finediff_unet_ckpt', type=str, default=None)
    
    parser.add_argument('--sr_config', type=str, default=None)
    parser.add_argument('--sr_ckpt', type=str, default=None)

    
    parser.add_argument('--finediff_sampling_steps', type=int, default=None)
    parser.add_argument('--log_metrics', type=str, default=None)
    parser.add_argument('--use_cond_embedding', action='store_true', help='Enable conditional embedding')
    parser.add_argument('--save_nifti', action='store_true', help='Save NIfTI results')

    args = parser.parse_args()
    

    with open(args.config_bbm, 'r') as f:
        dict_config = yaml.load(f, Loader=yaml.FullLoader)

    namespace_config = dict2namespace(dict_config)
    namespace_config.args = args

    # The CoarseDiff runner expects these flags; the pipeline only runs
    # inference, so they are always off.
    args.train = False
    args.sample_at_start = False

    # Apply the shared AXON configuration (dataset location, number of
    # views, resolution, HU clipping) on top of the pipeline config.
    common = load_common_config(args.common_config)
    dc = namespace_config.data.dataset_config
    dc.views = views(common)
    dc.json_data_list = datalist_path(common)
    dc.data_base_dir = common["data"]["base_dir"]
    dc.fold = common["data"]["fold"]
    _volume = common["resolution"]["volume"]
    dc.input_size = _volume
    dc.depth_size = _volume
    dc.ct_size = (_volume, _volume, _volume)
    dc.sr_size = volume_size(common, "volume_sr")
    dc.xray_size = common["resolution"]["xray"]
    dc.hu_min, dc.hu_max = hu_range(common)
    namespace_config.model.BB.params.target_depth = _volume
    namespace_config.model.views = dc.views

    
    if args.resume_model_bbm is not None:
        namespace_config.model.model_load_path = args.resume_model_bbm
        

    dict_config = namespace2dict(namespace_config)

    return namespace_config, dict_config


def set_random_seed(SEED=6666):
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.enabled = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True



def save_tensor_as_nifti(tensor: torch.Tensor, prefix: str, spacing=(1, 1, 1), output_dir="output"):
    """
    Save a (1, 1, D, H, W) tensor as a NIfTI file in the given output folder.

    Args:
        tensor (torch.Tensor): Input tensor of shape (1, 1, D, H, W)
        prefix (str): Filename prefix, saved as {output_dir}/{prefix}.nii.gz
        spacing (tuple): (x, y, z) voxel spacing, default (1, 1, 1)
        output_dir (str): Directory where the file will be saved (default: "output")
    """
    # Ensure output directory exists
    os.makedirs(output_dir, exist_ok=True)

    # Move to CPU and convert to numpy, cast to float32 for nibabel compatibility
    tensor_np = tensor.squeeze().detach().cpu().numpy().astype(np.float32)  # shape: (D, H, W)

    # Create affine with voxel spacing
    affine = np.diag([spacing[0], spacing[1], spacing[2], 1])

    # Create NIfTI image
    nifti_img = nib.Nifti1Image(tensor_np, affine)

    # Build full path
    filename = os.path.join(output_dir, f"{prefix}.nii.gz")

    # Save file
    nib.save(nifti_img, filename)

    print(f"✅ Saved NIfTI to {filename}")

def compute_metrics(generated_ct, gt_ct):

    #print(generated_ct.min(), generated_ct.max())
    #print(gt_ct.min(), gt_ct.max())

    MAE = F.l1_loss(gt_ct, generated_ct)
    MSE = F.mse_loss(gt_ct, generated_ct)
    PSNR = psnr(gt_ct, generated_ct).item()
    SSIM = ssim3D(gt_ct, generated_ct).item()

    return MAE, MSE, PSNR, SSIM

def main():
    config, _ = parse_args_and_config()
    args = config.args

    # Ensure result directory exists
    os.makedirs(args.result_path, exist_ok=True)

    gpu_id = args.gpu_id
    if gpu_id == "-1": # Use CPU
        config.training.use_DDP = False
        config.training.device = [torch.device("cpu")]
    else:
        gpu_list = gpu_id.split(",")
        if len(gpu_list) > 1:
            os.environ['CUDA_VISIBLE_DEVICES'] = gpu_id
            config.training.use_DDP = True
        else:
            config.training.use_DDP = False
            config.training.device = [torch.device(f"cuda:{gpu_list[0]}")]

    
    set_random_seed(config.args.seed)
    

    train_loader, val_loader, test_loader = prepare_xray_ct_dataloader(
            json_data_list=config.data.dataset_config.json_data_list,
            data_base_dir=config.data.dataset_config.data_base_dir,
            batch_size=1,
            fold=config.data.dataset_config.fold,
            cache_rate=config.data.dataset_config.cache_rate,
            rank=config.data.dataset_config.rank,
            world_size=config.data.dataset_config.world_size,
            shuffle=False,
            num_train_samples=config.data.dataset_config.num_train_samples,
            ct_size=config.data.dataset_config.ct_size,
            hu_range=(getattr(config.data.dataset_config, 'hu_min', -100),
                      getattr(config.data.dataset_config, 'hu_max', 900)),
            x_ray_size=(getattr(config.data.dataset_config, 'xray_size', 1024),) * 2,
            views=getattr(config.data.dataset_config, 'views', 2),
            sr_size=getattr(config.data.dataset_config, 'sr_size', None),
            num_validation_samples=config.data.dataset_config.num_validation_samples,
            num_test_samples=config.data.dataset_config.num_test_samples,
            include_body_region=config.data.dataset_config.include_body_region,
        )
    
    combined_dataset = ConcatDataset([
        test_loader.dataset
    ])

    combined_loader = DataLoader(
        combined_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=4
    )

    
    print(f"Number test samples: {len(combined_loader)}")

    bbm_mae_list, bbm_mse_list, bbm_psnr_list, bbm_ssim_list = [], [], [], []
    maisi_mae_list, maisi_mse_list, maisi_psnr_list, maisi_ssim_list = [], [], [], []
    esrgan_mae_list, esrgan_mse_list, esrgan_psnr_list, esrgan_ssim_list = [], [], [], []

    
    ups_mae_list, ups_mse_list, ups_psnr_list, ups_ssim_list = [], [], [], []

    device = config.training.device[0]
    
    # Create CSV file for per-sample metrics
    csv_filename = os.path.join(args.result_path, 'per_sample_metrics.csv')
    csv_file = open(csv_filename, 'w', newline='')
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow(['Sample_ID', 'CoarseDiff_MAE', 'CoarseDiff_MSE', 'CoarseDiff_PSNR', 'CoarseDiff_SSIM', 'FineDiff_MAE', 'FineDiff_MSE', 'FineDiff_PSNR', 'FineDiff_SSIM', 'SR_MAE', 'SR_MSE', 'SR_PSNR', 'SR_SSIM'])

    for idx, data in enumerate(combined_loader):

        #Stage 1 (CoarseDiff)
        
        bbm_runner = get_runner(config.runner, config)
        _, fake_output, _ = bbm_runner.test_batch(data)


        ro = data["image_original"].to(device) * 0.5 + 0.5
        fo = fake_output * 0.5 + 0.5

        if args.save_nifti:
            save_tensor_as_nifti(fo, prefix=f"{data['id'][0]}_coarsediff", output_dir=args.result_path)

        MAE, MSE, PSNR, SSIM = compute_metrics(fo, ro)
        
        bbm_mae_list.append(MAE.cpu())
        bbm_mse_list.append(MSE.cpu())
        bbm_psnr_list.append(PSNR)
        bbm_ssim_list.append(SSIM)

        print(f"CoarseDiff Stats for {data['id'][0]}")
        print('MAE: {:.6f}'.format(MAE))
        print('MSE: {:.6f}'.format(MSE))
        print('PSNR: {:.6f}'.format(PSNR))
        print('SSIM: {:.6f}'.format(SSIM))
        print()

        del bbm_runner.net  # Remove the reference
        torch.cuda.empty_cache()  # Release unreferenced cached memory
        torch.cuda.ipc_collect()  # Clean up interprocess memory (optional)
        
        #Stage 2 (FineDiff)
        if args.use_cond_embedding:
            # Apply your custom resize transform to 'fo'
            
            fo_nb = fo.squeeze(0)

            resize_transform = ResizeCustomd(
                dimension_key="dim",
                keys=["bbm_output"],
                shape=(512, 512, 512),
                mode="trilinear",
            )

            out_nb = resize_transform({"bbm_output": fo_nb})["bbm_output"]  # [C, 512, 512, 512]
            data["bbm_output"] = out_nb.unsqueeze(0)  # add batch back -> [1, 1, 512, 512, 512]
        else:
            data["bbm_output"] = fo

        generated, images = diff_model_infer(data, args.finediff_network_config, args.finediff_train_config, args.finediff_controlnet_ckpt, args.finediff_unet_ckpt, gpu=gpu_id, num_sampling_steps=args.finediff_sampling_steps, use_cond_embedding=args.use_cond_embedding)
        
        global_min = torch.min(generated.min(), images.min())
        global_max = torch.max(generated.max(), images.max())

        fo = (generated - global_min) / (global_max - global_min)
        ro = (images - global_min) / (global_max - global_min)

        if args.save_nifti:
            save_tensor_as_nifti(generated, prefix=f"{data['id'][0]}_finediff", output_dir=args.result_path)

       
        MAE, MSE, PSNR, SSIM = compute_metrics(fo, ro)
        
        maisi_mae_list.append(MAE.cpu())
        maisi_mse_list.append(MSE.cpu())
        maisi_psnr_list.append(PSNR)
        maisi_ssim_list.append(SSIM)

        print(f"FineDiff Stats for {data['id'][0]}")
        print('MAE: {:.6f}'.format(MAE))
        print('MSE: {:.6f}'.format(MSE))
        print('PSNR: {:.6f}'.format(PSNR))
        print('SSIM: {:.6f}'.format(SSIM))
        print()

        
        sr_generated = inference(args.sr_config, args.sr_ckpt, device, fo)

        if args.save_nifti:
            save_tensor_as_nifti(sr_generated, prefix=f"{data['id'][0]}_sr", output_dir=args.result_path)

        gt = (data["image_original_sr"].to(device) - global_min) / (global_max - global_min)


        MAE, MSE, PSNR, SSIM = compute_metrics(sr_generated, gt)
        print(f"SR Stats for {data['id'][0]}")
        print('MAE: {:.6f}'.format(MAE))
        print('MSE: {:.6f}'.format(MSE))
        print('PSNR: {:.6f}'.format(PSNR))
        print('SSIM: {:.6f}'.format(SSIM))
        print()


        esrgan_mae_list.append(MAE.cpu())
        esrgan_mse_list.append(MSE.cpu())
        esrgan_psnr_list.append(PSNR)
        esrgan_ssim_list.append(SSIM)




        #sr_generated = inference(args.sr_config, args.sr_ckpt, device, fo)



        upscale = Resize(spatial_size=(256, 256, 256),
            mode="trilinear",
            align_corners=False)
        
        lr = fo.squeeze(0)
        lr_up = upscale(lr)
    

        lr_up = lr_up.unsqueeze(0).to(device)


        MAE, MSE, PSNR, SSIM = compute_metrics(lr_up, gt)
        print(f"Trilinear-upsampled Stats for {data['id'][0]}")
        print('MAE: {:.6f}'.format(MAE))
        print('MSE: {:.6f}'.format(MSE))
        print('PSNR: {:.6f}'.format(PSNR))
        print('SSIM: {:.6f}'.format(SSIM))
        print()


        ups_mae_list.append(MAE.cpu())
        ups_mse_list.append(MSE.cpu())
        ups_psnr_list.append(PSNR)
        ups_ssim_list.append(SSIM)

        # Write per-sample metrics to CSV
        csv_writer.writerow([
            data['id'][0],
            f"{bbm_mae_list[-1]:.6f}",
            f"{bbm_mse_list[-1]:.6f}",
            f"{bbm_psnr_list[-1]:.6f}",
            f"{bbm_ssim_list[-1]:.6f}",
            f"{maisi_mae_list[-1]:.6f}",
            f"{maisi_mse_list[-1]:.6f}",
            f"{maisi_psnr_list[-1]:.6f}",
            f"{maisi_ssim_list[-1]:.6f}",
            f"{esrgan_mae_list[-1]:.6f}",
            f"{esrgan_mse_list[-1]:.6f}",
            f"{esrgan_psnr_list[-1]:.6f}",
            f"{esrgan_ssim_list[-1]:.6f}"
        ])

    # Close CSV file
    csv_file.close()
    print(f"✅ Per-sample metrics saved to {csv_filename}")

    print("=" * 50)
    print("Mean Metrics for Stage 1 (CoarseDiff)")
    print('MAE:  {:.6f} ± {:.6f}'.format(np.mean(bbm_mae_list), np.std(bbm_mae_list)))
    print('MSE:  {:.6f} ± {:.6f}'.format(np.mean(bbm_mse_list), np.std(bbm_mse_list)))
    print('PSNR: {:.6f} ± {:.6f}'.format(np.mean(bbm_psnr_list), np.std(bbm_psnr_list)))
    print('SSIM: {:.6f} ± {:.6f}'.format(np.mean(bbm_ssim_list), np.std(bbm_ssim_list)))
    print("=" * 50)
    print("Mean Metrics for Stage 2 (FineDiff)")
    print('MAE:  {:.6f} ± {:.6f}'.format(np.mean(maisi_mae_list), np.std(maisi_mae_list)))
    print('MSE:  {:.6f} ± {:.6f}'.format(np.mean(maisi_mse_list), np.std(maisi_mse_list)))
    print('PSNR: {:.6f} ± {:.6f}'.format(np.mean(maisi_psnr_list), np.std(maisi_psnr_list)))
    print('SSIM: {:.6f} ± {:.6f}'.format(np.mean(maisi_ssim_list), np.std(maisi_ssim_list)))
    print("=" * 50)
    
    print("Mean Metrics for Stage 3 (SR)")
    print('MAE:  {:.6f} ± {:.6f}'.format(np.mean(esrgan_mae_list), np.std(esrgan_mae_list)))
    print('MSE:  {:.6f} ± {:.6f}'.format(np.mean(esrgan_mse_list), np.std(esrgan_mse_list)))
    print('PSNR: {:.6f} ± {:.6f}'.format(np.mean(esrgan_psnr_list), np.std(esrgan_psnr_list)))
    print('SSIM: {:.6f} ± {:.6f}'.format(np.mean(esrgan_ssim_list), np.std(esrgan_ssim_list)))
    print("=" * 50)
    print("Mean Metrics for Upsacled LR")
    print('MAE:  {:.6f} ± {:.6f}'.format(np.mean(ups_mae_list), np.std(ups_mae_list)))
    print('MSE:  {:.6f} ± {:.6f}'.format(np.mean(ups_mse_list), np.std(ups_mse_list)))
    print('PSNR: {:.6f} ± {:.6f}'.format(np.mean(ups_psnr_list), np.std(ups_psnr_list)))
    print('SSIM: {:.6f} ± {:.6f}'.format(np.mean(ups_ssim_list), np.std(ups_ssim_list)))
    print("=" * 50)
    

    # === Write metrics to log file ===
    log_content = []
    log_content.append("=" * 50)
    log_content.append("Mean Metrics for Stage 1 (CoarseDiff)")
    log_content.append('MAE:  {:.6f} ± {:.6f}'.format(np.mean(bbm_mae_list), np.std(bbm_mae_list)))
    log_content.append('MSE:  {:.6f} ± {:.6f}'.format(np.mean(bbm_mse_list), np.std(bbm_mse_list)))
    log_content.append('PSNR: {:.6f} ± {:.6f}'.format(np.mean(bbm_psnr_list), np.std(bbm_psnr_list)))
    log_content.append('SSIM: {:.6f} ± {:.6f}'.format(np.mean(bbm_ssim_list), np.std(bbm_ssim_list)))
    log_content.append("=" * 50)
    log_content.append("Mean Metrics for Stage 2 (FineDiff)")
    log_content.append('MAE:  {:.6f} ± {:.6f}'.format(np.mean(maisi_mae_list), np.std(maisi_mae_list)))
    log_content.append('MSE:  {:.6f} ± {:.6f}'.format(np.mean(maisi_mse_list), np.std(maisi_mse_list)))
    log_content.append('PSNR: {:.6f} ± {:.6f}'.format(np.mean(maisi_psnr_list), np.std(maisi_psnr_list)))
    log_content.append('SSIM: {:.6f} ± {:.6f}'.format(np.mean(maisi_ssim_list), np.std(maisi_ssim_list)))
    log_content.append("=" * 50)
    
    log_content.append("Mean Metrics for Stage 3 (SR)")
    log_content.append('MAE:  {:.6f} ± {:.6f}'.format(np.mean(esrgan_mae_list), np.std(esrgan_mae_list)))
    log_content.append('MSE:  {:.6f} ± {:.6f}'.format(np.mean(esrgan_mse_list), np.std(esrgan_mse_list)))
    log_content.append('PSNR: {:.6f} ± {:.6f}'.format(np.mean(esrgan_psnr_list), np.std(esrgan_psnr_list)))
    log_content.append('SSIM: {:.6f} ± {:.6f}'.format(np.mean(esrgan_ssim_list), np.std(esrgan_ssim_list)))
    log_content.append("=" * 50)
    



    # Write to file
    with open(args.log_metrics, "a") as f:  # use "w" to overwrite instead of append
        f.write("\n".join(log_content) + "\n")
    print(f"Metrics successfully written to {args.log_metrics}")

    return


if __name__ == "__main__":
    main()
