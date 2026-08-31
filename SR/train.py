import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import numpy as np
import torch
import yaml
import RRDBNet_arch as arch
import numpy as np
import argparse
from data.load_data_utils import prepare_json_low_dataloader
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.config import (load_common_config, hu_range, volume_size, wandb_project,
                           datalist_path, wandb_enabled, tensorboard_enabled)

import omegaconf.dictconfig
from torch.cuda.amp import GradScaler  # KEEP
from torch.amp import autocast 
import torch.nn.functional as F
from evaluation.ssim import *
import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import glob
import torchvision.utils as vutils

# Add wandb import with optional support
try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False
    print("⚠️ wandb not installed. Install with 'pip install wandb' to enable wandb logging.")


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

def update_learning_rate(optimizer, global_step, initial_lr=2e-4, decay_steps=200000, decay_factor=0.5):
    """
    Update learning rate according to the specified schedule:
    LR starts at initial_lr and decays by decay_factor every decay_steps
    """
    # Calculate how many decay periods have passed
    decay_periods = global_step // decay_steps
    # Calculate current learning rate
    current_lr = initial_lr * (decay_factor ** decay_periods)
    
    # Update all parameter groups
    for param_group in optimizer.param_groups:
        param_group['lr'] = current_lr
    
    return current_lr

def save_checkpoint(model, optimizer, scaler, epoch, global_step, checkpoint_dir, save_best, best_psnr, use_wandb=False):
    os.makedirs(checkpoint_dir, exist_ok=True)

    # Delete previous epoch checkpoint (if exists)
    for f in glob.glob(os.path.join(checkpoint_dir, "ckpt_epoch_*.pt")):
        os.remove(f)

    # Save new checkpoint for this epoch
    checkpoint_path = os.path.join(checkpoint_dir, f"ckpt_epoch_{epoch}.pt")
    checkpoint = {
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'epoch': epoch,
        'global_step': global_step,
        'best_psnr': best_psnr
    }
    if scaler is not None:
        checkpoint['scaler_state_dict'] = scaler.state_dict()

    torch.save(checkpoint, checkpoint_path)
    print(f"✅ Saved checkpoint to {checkpoint_path}")

    # Save best model if flagged
    if save_best:
        best_path = os.path.join(checkpoint_dir, "best_checkpoint.pth")
        torch.save(checkpoint, best_path)
        print(f"🌟 Saved best model to {best_path} (PSNR: {best_psnr:.4f})")
        
        # Log best model to wandb if enabled
        if use_wandb and WANDB_AVAILABLE and wandb.run is not None:
            # Create wandb artifact for best model
            artifact = wandb.Artifact(
                name=f"best_model_{wandb.run.name}", 
                type="model",
                description=f"Best model with PSNR: {best_psnr:.4f}"
            )
            artifact.add_file(best_path)
            wandb.log_artifact(artifact)
            
            # Update wandb summary
            wandb.run.summary["best_psnr"] = best_psnr
            wandb.run.summary["best_epoch"] = epoch

    # ADD: Clear cache after saving
    torch.cuda.empty_cache()

def load_checkpoint(config, model, optimizer=None, scaler=None, map_location='cuda'):
    checkpoint_path = config.checkpoint_path
    assert os.path.isfile(checkpoint_path), f"Checkpoint not found at {checkpoint_path}"

    checkpoint = torch.load(checkpoint_path, map_location=map_location)
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"✅ Loaded model from {checkpoint_path}")

    if optimizer is not None and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        print("✅ Loaded optimizer state")

    if scaler is not None and 'scaler_state_dict' in checkpoint:
        scaler.load_state_dict(checkpoint['scaler_state_dict'])
        print("✅ Loaded AMP scaler state")

    epoch = checkpoint.get('epoch', 0)
    global_step = checkpoint.get('global_step', 0)
    best_psnr = checkpoint.get('best_psnr', 0)

    print(f"Starting from epoch {epoch}")
    print(f"Starting from global_step {global_step}")
    print(f"Starting with best_psnr {best_psnr}")

    return epoch, global_step, best_psnr

def sample(model, val_loader, device, epoch, log_dir, writer, use_wandb=False, use_tensorboard=True):
    model.eval()

    num_batches = 0

    val_progress = tqdm(val_loader, desc=f"[Sample] Epoch {epoch}")

    mae_score = 0
    mse_score = 0
    psnr_score = 0
    ssim_score = 0
    
    # Store sample images for visualization
    sample_images = None
    sample_gt = None
    sample_output = None

    with torch.no_grad():
        for batch_idx, batch in enumerate(val_progress):
            image = batch['image_lowres'].to(device)
            image_gt = batch['image_original'].to(device)

            del batch

            with autocast(enabled=image.dtype == torch.float16, device_type=device.type):
                output = model(image).clamp_(0, 1)
                
                MAE = F.l1_loss(image_gt, output)
                MSE = F.mse_loss(image_gt, output)
                PSNR = psnr(image_gt, output)
                SSIM = ssim3D(image_gt, output)
                
                # Store first batch for visualization (take center slices for 3D data)
                if batch_idx == 0 and sample_images is None:
                    # Take middle slice for 3D visualization
                    mid_slice = image.shape[-1] // 2
                    sample_images = image[:min(4, image.shape[0]), :, :, :, mid_slice].cpu()
                    sample_gt = image_gt[:min(4, image_gt.shape[0]), :, :, :, mid_slice].cpu()
                    sample_output = output[:min(4, output.shape[0]), :, :, :, mid_slice].cpu()

            num_batches += 1
            mae_score += MAE.item()
            mse_score += MSE.item()
            psnr_score += PSNR.mean().item()
            ssim_score += SSIM.mean().item()
            val_progress.set_postfix_str(f"MAE: {MAE.item():.6f}, MSE: {MSE.item():.6f}, PSNR: {PSNR.mean().item():.6f}, SSIM: {SSIM.mean().item():.6f}")

            # ADD: Delete intermediate tensors
            del output, MAE, MSE, PSNR, SSIM
            
            # ADD: Clear cache every few batches during validation
            if num_batches % 10 == 0:
                torch.cuda.empty_cache()

    avg_mae = mae_score / num_batches
    avg_mse = mse_score / num_batches
    avg_psnr = psnr_score / num_batches
    avg_ssim = ssim_score / num_batches
    
    # Log to TensorBoard if enabled
    if use_tensorboard and writer is not None:
        writer.add_scalar("val/mae", avg_mae, epoch)
        writer.add_scalar("val/mse", avg_mse, epoch)
        writer.add_scalar("val/psnr", avg_psnr, epoch)
        writer.add_scalar("val/ssim", avg_ssim, epoch)
        
        # Log sample images to TensorBoard
        if sample_images is not None:
            comparison_grid = torch.cat([sample_images, sample_output, sample_gt], dim=0)
            writer.add_image("val/comparison", vutils.make_grid(comparison_grid, nrow=sample_images.shape[0], normalize=True), epoch)
    
    # Log to wandb if enabled
    if use_wandb and WANDB_AVAILABLE and wandb.run is not None:
        log_dict = {
            "val/mae": avg_mae,
            "val/mse": avg_mse,
            "val/psnr": avg_psnr,
            "val/ssim": avg_ssim,
            "epoch": epoch
        }
        
        # Log sample images to wandb
        if sample_images is not None:
            images_wandb = []
            for i in range(sample_images.shape[0]):
                # Create a comparison image
                comparison = torch.cat([sample_images[i], sample_output[i], sample_gt[i]], dim=2)
                images_wandb.append(wandb.Image(
                    comparison.squeeze().numpy(),
                    caption=f"Sample {i}: Input | Output | GT"
                ))
            log_dict["val/samples"] = images_wandb
        
        wandb.log(log_dict)

    # ADD: Clear cache after validation
    torch.cuda.empty_cache()

    model.train()

    return avg_psnr


def train(config):
    device = torch.device(config.device)
    
    # Check TensorBoard and wandb settings
    use_tensorboard = getattr(config, 'use_tensorboard', True)  # Default to True if not specified
    use_wandb = getattr(config, 'use_wandb', False) and WANDB_AVAILABLE
    
    # Initialize wandb if enabled
    if use_wandb:
        # Initialize wandb with configuration
        wandb_config = {
            "trial_name": config.trial_name,
            "batch_size": config.batch_size,
            "acc_grad_batch": getattr(config, "acc_grad_batch", 1),
            "max_epoch": config.max_epoch,
            "learning_rate": config.initial_lr,
            "decay_steps": config.decay_steps,
            "decay_factor": config.decay_factor,
            "loss_function": config.loss,
            "model_type": "RRDBNet",
            "nf": config.nf,
            "num_rrdba": config.num_rrdba,
            "lr_ct_size": list(config.lr_ct_size),
            "hr_ct_size": list(config.hr_ct_size),
            "amp_type": config.type if config.type.lower() in ["fp16", "bf16"] else "none",
            "cache_rate": config.cache_rate,
            "fold": config.fold,
            "augmentation_train": config.augmentatin_factor_train,
            "augmentation_val": config.augmentatin_factor_val,
        }
        
        # Get wandb settings from config
        wandb_project = getattr(config, 'wandb_project', 'ct-super-resolution')
        wandb_name = getattr(config, 'wandb_name', config.trial_name)
        wandb_entity = getattr(config, 'wandb_entity', None)
        wandb_group = getattr(config, 'wandb_group', None)
        wandb_tags = getattr(config, 'wandb_tags', None)
        wandb_notes = getattr(config, 'wandb_notes', None)
        
        # Convert tags to list if needed
        if wandb_tags and not isinstance(wandb_tags, list):
            wandb_tags = [wandb_tags]
        
        wandb.init(
            project=wandb_project,
            entity=wandb_entity,
            group=wandb_group,
            tags=wandb_tags,
            notes=wandb_notes,
            name=wandb_name,
            config=wandb_config,
            resume="allow"  # Allow resuming if run exists
        )
        
        print(f"✅ Initialized wandb logging - Project: {wandb_project}, Run: {wandb_name}")
    else:
        if not WANDB_AVAILABLE and getattr(config, 'use_wandb', False):
            print("⚠️ wandb requested but not available. Continuing with TensorBoard only.")
        elif not getattr(config, 'use_wandb', False):
            print("ℹ️ wandb disabled in config. Using TensorBoard only." if use_tensorboard else "ℹ️ Both wandb and TensorBoard disabled.")

    # Model setup
    model = arch.RRDBNet(1, 1, config.nf, config.num_rrdba, gc=32).to(device)
    model.train()
    model.to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Log model info to wandb
    if use_wandb and wandb.run is not None:
        wandb.run.summary["total_params"] = total_params
        wandb.run.summary["trainable_params"] = trainable_params
        # Watch model for gradient tracking (reduced frequency for performance)
        wandb.watch(model, log="gradients", log_freq=500)

    # Loss and optimizer
    if config.loss == 'l1':
        criterion = nn.L1Loss()
        print(f"Criterion: L1")
    elif config.loss == 'l2':
        criterion = nn.MSELoss()
        print(f"Criterion: L2")
    else:
        criterion = nn.MSELoss()
        print(f"Criterion: L2")
    
    # Optimizer initialization
    initial_lr = config.initial_lr
    optimizer = torch.optim.Adam(model.parameters(), lr=initial_lr)
    print(f"Initial learning rate: {initial_lr}")

    start_epoch = 1
    global_step = 0
    best_psnr = -1

    # AMP support
    use_amp = config.type.lower() in ["fp16", "bf16"]
    dtype = torch.bfloat16 if config.type.lower() == "bf16" else torch.float16
    scaler = GradScaler(init_scale=65536.0) if use_amp and config.type.lower() == "fp16" else None
    
    print(f"Using AMP: {use_amp} ({'bfloat16' if dtype == torch.bfloat16 else 'float16' if use_amp else 'disabled'})")

    if hasattr(config, 'checkpoint_path') and config.checkpoint_path:
        start_epoch, global_step, best_psnr = load_checkpoint(
            config,
            model,
            optimizer=optimizer,
            scaler=scaler if use_amp and config.type.lower() == "fp16" else None,
            map_location=device
        )
        
        # Resume wandb run if loading checkpoint
        if use_wandb and wandb.run is not None:
            wandb.run.summary["resumed_from_epoch"] = start_epoch
            wandb.run.summary["resumed_from_step"] = global_step
            wandb.run.summary["resumed_best_psnr"] = best_psnr

    # Setup directories
    checkpoint_dir = os.path.join(config.output_dir, config.trial_name, "checkpoints")
    os.makedirs(checkpoint_dir, exist_ok=True)

    # TensorBoard writer (only if enabled)
    writer = None
    if use_tensorboard:
        log_dir = os.path.join(config.output_dir, config.trial_name, "logs")
        os.makedirs(log_dir, exist_ok=True)
        writer = SummaryWriter(log_dir=log_dir)
        print(f"✅ TensorBoard logging enabled - Log dir: {log_dir}")
    else:
        print("ℹ️ TensorBoard logging disabled")

    # Load data
    train_loader, val_loader, _ = prepare_json_low_dataloader(
        json_data_list=config.json_data_list,
        data_base_dir=config.data_base_dir,
        batch_size=config.batch_size,
        fold=config.fold,
        cache_rate=config.cache_rate,
        rank=config.rank,
        augmentatin_factor_train=config.augmentatin_factor_train,
        augmentatin_factor_val=config.augmentatin_factor_val,
        augmentatin_factor_test=config.augmentatin_factor_test,
        world_size=config.world_size,
        shuffle=config.shuffle,
        lr_ct_size=config.lr_ct_size,
        hr_ct_size=config.hr_ct_size,
        hu_range=getattr(config, 'hu_range', (-100, 900)),
    )

    print(f"Number of Training-Samples: {len(train_loader)}")
    print(f"Number of Validation-Samples: {len(val_loader)}")
    
    # Log dataset info to wandb
    if use_wandb and wandb.run is not None:
        wandb.run.summary["num_train_batches"] = len(train_loader)
        wandb.run.summary["num_val_batches"] = len(val_loader)

    accum_steps = getattr(config, "acc_grad_batch", 1)
    optimizer.zero_grad()
    accum_counter = 0  # Tracks how many batches have been accumulated

    # Training loop
    for epoch in range(start_epoch, config.max_epoch + 1):
        model.train()
        epoch_loss = 0
        epoch_loss_count = 0

        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch}/{config.max_epoch}")

        for batch_idx, batch in enumerate(progress_bar):
            image_gt = batch['image_original'].to(device)
            image = batch['image_lowres'].to(device)
            del batch

            # Use autocast for both fp16 and bf16
            with autocast(device_type=config.device.split(':')[0], enabled=use_amp, dtype=dtype):
                output = model(image).clamp_(0, 1)
                loss = criterion(output, image_gt) / accum_steps  # scale loss

                # Check for NaN/Inf
                if torch.isnan(loss) or torch.isinf(loss):
                    print(f"Warning: NaN/Inf loss detected at step {global_step}")
                    if use_wandb and wandb.run is not None:
                        wandb.alert(
                            title="NaN/Inf Loss Detected",
                            text=f"NaN or Inf loss detected at global step {global_step}, epoch {epoch}",
                            level=wandb.AlertLevel.WARN
                        )
                    continue  # Skip this batch

            # Store the loss value before deleting tensor
            loss_value = loss.item()

            # Backward pass
            if use_amp and config.type.lower() == "fp16":
                scaler.scale(loss).backward()
            else:
                loss.backward()

            accum_counter += 1

            # Optimizer step after accumulation
            if accum_counter % accum_steps == 0:
                # Update learning rate before optimizer step
                current_lr = update_learning_rate(optimizer, global_step, 
                                                initial_lr=config.initial_lr, 
                                                decay_steps=config.decay_steps, 
                                                decay_factor=config.decay_factor)
                
                if use_amp and config.type.lower() == "fp16":
                    # Gradient clipping for stability
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    # Gradient clipping for stability
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()

                optimizer.zero_grad()  # reset gradients
                accum_counter = 0
                
                # Log learning rate
                if use_tensorboard and writer is not None:
                    writer.add_scalar("train/learning_rate", current_lr, global_step)
                
                if use_wandb and wandb.run is not None and global_step % 10 == 0:
                    wandb.log({
                        "train/learning_rate": current_lr,
                        "train/global_step": global_step
                    })
                
                # Clear cache after optimizer step
                torch.cuda.empty_cache()
            
            # Delete tensors that won't be used again
            del output, loss
            if global_step % 100 == 0:  # Every 100 steps
                torch.cuda.empty_cache()

            # Logging
            actual_loss = loss_value * accum_steps  # reverse scaling for logging
            epoch_loss += actual_loss
            epoch_loss_count += 1
            
            # Log to TensorBoard
            if use_tensorboard and writer is not None:
                writer.add_scalar("train/loss", actual_loss, global_step)
            
            # Log to wandb with configurable frequency
            wandb_log_freq = getattr(config, 'wandb_log_freq', 10)  # Default log every 10 steps
            if use_wandb and wandb.run is not None and global_step % wandb_log_freq == 0:
                wandb.log({
                    "train/loss": actual_loss,
                    "train/epoch": epoch,
                    "train/batch_idx": batch_idx,
                    "train/global_step": global_step
                })
            
            # Get current learning rate for display
            current_display_lr = optimizer.param_groups[0]['lr']
            progress_bar.set_postfix_str(f"loss: {actual_loss:.6f}, lr: {current_display_lr:.2e}")

            global_step += 1

        # Epoch summary
        avg_loss = epoch_loss / epoch_loss_count if epoch_loss_count > 0 else 0
        print(f"Epoch {epoch} Avg Loss: {avg_loss:.6f}")
        
        # Log epoch summary to wandb
        if use_wandb and wandb.run is not None:
            wandb.log({
                "train/epoch_avg_loss": avg_loss,
                "epoch": epoch
            })

        # Validation and checkpointing
        if epoch % config.sample_interval == 0:
            current_psnr = sample(model, val_loader, device, epoch, 
                                config.output_dir if use_tensorboard else None, 
                                writer, use_wandb=use_wandb, use_tensorboard=use_tensorboard)
            save_best = False
            print(f"Current PSNR: {current_psnr:.4f}, Best PSNR: {best_psnr:.4f}")
            if current_psnr > best_psnr:
                best_psnr = current_psnr
                save_best = True
                print(f"🎉 New best PSNR achieved: {best_psnr:.4f}")
            save_checkpoint(model, optimizer, scaler, epoch, global_step, 
                          checkpoint_dir, save_best, best_psnr, use_wandb=use_wandb)

        # Periodic aggressive cleanup
        if epoch % 5 == 0:
            import gc
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.synchronize()

    # Cleanup
    if use_tensorboard and writer is not None:
        writer.close()
        print("✅ Closed TensorBoard writer")
    
    # Finish wandb run
    if use_wandb and wandb.run is not None:
        # Save final model as artifact
        final_checkpoint_path = os.path.join(checkpoint_dir, f"final_model_epoch_{config.max_epoch}.pth")
        checkpoint = {
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'epoch': config.max_epoch,
            'global_step': global_step,
            'best_psnr': best_psnr
        }
        torch.save(checkpoint, final_checkpoint_path)
        
        artifact = wandb.Artifact(
            name=f"final_model_{wandb.run.name}", 
            type="model",
            description=f"Final model after {config.max_epoch} epochs"
        )
        artifact.add_file(final_checkpoint_path)
        wandb.log_artifact(artifact)
        
        wandb.finish()
        print("✅ Finished wandb logging")


if __name__=="__main__":
    
    parser = argparse.ArgumentParser(description=globals()['__doc__'])

    parser.add_argument('-c', '--config', type=str, default='configs/sr.yaml', help='Path to the config file')
    parser.add_argument('--common_config', type=str, default=None,
                        help='Path to the shared AXON config (default: <repo>/configs/common.yaml)')

    args = parser.parse_args()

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
        getattr(namespace_config, "use_wandb", True) and wandb_enabled(common)
    )
    namespace_config.use_tensorboard = (
        getattr(namespace_config, "use_tensorboard", True) and tensorboard_enabled(common)
    )
    if getattr(namespace_config, "wandb_project", None) is None:
        namespace_config.wandb_project = wandb_project(common, "SR")

    train(namespace_config)