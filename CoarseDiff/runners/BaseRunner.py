import argparse
import datetime
import time

import yaml
import os
import traceback

import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torch.nn.parallel import DistributedDataParallel as DDP

from abc import ABC, abstractmethod
from tqdm.autonotebook import tqdm

from runners.base.EMA import EMA
from runners.utils import make_save_dirs, make_dir, get_dataset, remove_file, prepare_xray_ct_dataloader

from torchvision import transforms as T, utils
import nibabel as nib
from evaluation.ssim import *
import torch.nn.functional as F
import torchio as tio
import numpy as np
import pandas as pd
import wandb


class _NoOpWriter:
    """Stand-in for SummaryWriter when TensorBoard logging is disabled.

    Swallows add_scalar/add_image/... so the call sites do not need guards.
    """

    def __getattr__(self, name):
        def _noop(*args, **kwargs):
            return None
        return _noop


affine = np.array([[  -1.  ,  0.  ,  0. ,  90.],
                    [   0.  ,  1.  ,  0. , -126.],
                    [   0.  ,  0.  ,  1. , -72.],
                    [   0.  ,  0.  ,  0. ,   1.]])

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


def resize_img(img, h_size, w_size, d_size):
    *_, h, w, d = img.shape
    device = img.device
    if h != h_size or w != w_size or d != d_size:
        cop = tio.Resize((h_size, w_size, d_size))
        resized_img = []
        for i in range(img.shape[0]):
            resized_img.append(torch.from_numpy(cop(img[i].cpu().numpy())).unsqueeze(0).to(device))
        resized_img = torch.cat(resized_img, dim=0)
    return resized_img

class BaseRunner(ABC):
    def __init__(self, config):
        self.net = None  # Neural Network
        self.optimizer = None  # optimizer
        self.scheduler = None  # scheduler
        self.config = config  # config from configuration file

        # set training params
        self.global_epoch = 0  # global epoch
        if config.args.sample_at_start:
            self.global_step = -1  # global step
        else:
            self.global_step = 0
        
        # set cls training params
        self.global_cls_epoch = 0  # global epoch
        self.global_cls_step = 0

        self.topk_checkpoints = {}  # Top K checkpoints

        # set log and save destination
        self.config.result = argparse.Namespace()
        self.config.result.image_path, \
        self.config.result.ckpt_path, \
        self.config.result.log_path, \
        self.config.result.sample_path, \
        self.config.result.sample_to_eval_path = make_save_dirs(self.config.args,
                                                                prefix=self.config.data.dataset_name,
                                                                suffix=self.config.model.model_name)

        self.save_config()  # save configuration file
        # initialize SummaryWriter (disabled via tensorboard.enabled in configs/common.yaml)
        if getattr(self.config.tensorboard, "use_tensorboard", True):
            self.writer = SummaryWriter(self.config.result.log_path)
            print(f"TensorBoard logging enabled -> {self.config.result.log_path}")
        else:
            self.writer = _NoOpWriter()

        # initialize model
        self.net, self.optimizer, self.scheduler = self.initialize_model_optimizer_scheduler(self.config)

        self.print_model_summary(self.net)
        
        # initialize EMA
        self.use_ema = False if not self.config.model.__contains__('EMA') else self.config.model.EMA.use_ema
        if self.use_ema:
            self.ema = EMA(self.config.model.EMA.ema_decay)
            self.update_ema_interval = self.config.model.EMA.update_ema_interval
            self.start_ema_step = self.config.model.EMA.start_ema_step
            self.ema.register(self.net)

        # Initialize wandb before loading checkpoint
        self.wandb_run_id = None
        self.wandb_initialized = False
        
        # load model from checkpoint (this will also load wandb_run_id if exists)
        self.load_model_from_checkpoint()
        
        # Initialize wandb with the loaded or new run_id
        self.initialize_wandb()

        # initialize DDP
        if self.config.training.use_DDP:
            self.net = DDP(self.net, device_ids=[self.config.training.local_rank], output_device=self.config.training.local_rank)
        else:
            self.net = self.net.to(self.config.training.device[0])
        # self.ema.reset_device(self.net)

    def initialize_wandb(self):
        """Initialize wandb with support for resuming"""
        # Only initialize wandb on main process
        if not self.config.training.use_DDP or (self.config.training.use_DDP and self.config.training.local_rank == 0):
            # Check if wandb should be used (add this to your config if not present)
            use_wandb = self.config.wandb.use_wandb
            
            if use_wandb:
                # Optional: Set API key programmatically (not recommended for security)
                # import os
                # os.environ["WANDB_API_KEY"] = "your-api-key-here"
                
                # Or get from config file
                if "api_key" in self.config.wandb and self.config.wandb.api_key:
                    import os
                    os.environ["WANDB_API_KEY"] = self.config.wandb.api_key
                # If we have a run_id from checkpoint, resume that run
                if self.wandb_run_id is not None:
                    print(f"Resuming wandb run with id: {self.wandb_run_id}")
                    wandb.init(
                        project=self.config.wandb.project,
                        id=self.wandb_run_id,
                        resume="must",  # This will resume the run with the same id
                        config=self.config
                    )
                else:
                    # Start a new run
                    print("Starting new wandb run")
                    run = wandb.init(
                        project=self.config.wandb.project,
                        name=self.config.wandb.name,
                        config=self.config,
                        resume="allow"
                    )
                    self.wandb_run_id = run.id
                
                self.wandb_initialized = True

    # save configuration file
    def save_config(self):
        save_path = os.path.join(self.config.result.ckpt_path, 'config.yaml')
        save_config = self.config
        with open(save_path, 'w') as f:
            yaml.dump(save_config, f)

    def initialize_model_optimizer_scheduler(self, config, is_test=False):
        """
        get model, optimizer, scheduler
        :param args: args
        :param config: config
        :param is_test: is_test
        :return: net: Neural Network, nn.Module;
                 optimizer: a list of optimizers;
                 scheduler: a list of schedulers or None;
        """
        net = self.initialize_model(config)
        optimizer, scheduler = None, None
        if not is_test:
            optimizer, scheduler = self.initialize_optimizer_scheduler(net, config)
        return net, optimizer, scheduler
    

    # load model, EMA, optimizer, scheduler from checkpoint
    def load_model_from_checkpoint(self):
        model_states = None
        if self.config.model.__contains__('model_load_path') and self.config.model.model_load_path is not None:
            print(f"load model {self.config.model.model_name} from {self.config.model.model_load_path}")
            model_states = torch.load(self.config.model.model_load_path, map_location='cpu')

            self.global_epoch = model_states['epoch']
            self.global_step = model_states['step']
            
            # Load wandb run id if it exists
            if 'wandb_run_id' in model_states:
                self.wandb_run_id = model_states['wandb_run_id']
                print(f"Found wandb run id in checkpoint: {self.wandb_run_id}")

            # load model
            self.net.load_state_dict(model_states['model'])

            # load ema
            if self.use_ema:
                self.ema.shadow = model_states['ema']
                self.ema.reset_device(self.net)

            # load optimizer and scheduler
            if self.config.args.train:
                if self.config.model.__contains__('optim_sche_load_path') and self.config.model.optim_sche_load_path is not None:
                    optimizer_scheduler_states = torch.load(self.config.model.optim_sche_load_path, map_location='cpu')
                    for i in range(len(self.optimizer)):
                        self.optimizer[i].load_state_dict(optimizer_scheduler_states['optimizer'][i])

                    if self.scheduler is not None:
                        for i in range(len(self.optimizer)):
                            self.scheduler[i].load_state_dict(optimizer_scheduler_states['scheduler'][i])
        return model_states
    

    def get_checkpoint_states(self, stage='epoch_end'):
        optimizer_state = []
        for i in range(len(self.optimizer)):
            optimizer_state.append(self.optimizer[i].state_dict())

        scheduler_state = []
        for i in range(len(self.scheduler)):
            scheduler_state.append(self.scheduler[i].state_dict())

        optimizer_scheduler_states = {
            'optimizer': optimizer_state,
            'scheduler': scheduler_state
        }

        model_states = {
            'step': self.global_step,
            'wandb_run_id': self.wandb_run_id,  # Save wandb run id
        }

        if self.config.training.use_DDP:
            model_states['model'] = self.net.module.state_dict()
        else:
            model_states['model'] = self.net.state_dict()

        if stage == 'exception':
            model_states['epoch'] = self.global_epoch
        else:
            model_states['epoch'] = self.global_epoch + 1

        if self.use_ema:
            model_states['ema'] = self.ema.shadow
        return model_states, optimizer_scheduler_states
    

    # EMA part
    def step_ema(self):
        with_decay = False if self.global_step < self.start_ema_step else True
        if self.config.training.use_DDP:
            self.ema.update(self.net.module, with_decay=with_decay)
        else:
            self.ema.update(self.net, with_decay=with_decay)

    def apply_ema(self):
        if self.use_ema:
            if self.config.training.use_DDP:
                self.ema.apply_shadow(self.net.module)
            else:
                self.ema.apply_shadow(self.net)

    def restore_ema(self):
        if self.use_ema:
            if self.config.training.use_DDP:
                self.ema.restore(self.net.module)
            else:
                self.ema.restore(self.net)

    # Evaluation and sample part
    @torch.no_grad()
    def validation_step(self, val_batch, epoch, step):
        self.apply_ema()
        self.net.eval()
        loss = self.loss_fn(net=self.net,
                            batch=val_batch,
                            epoch=epoch,
                            step=step,
                            opt_idx=0,
                            stage='val_step',
                            )
        
        # Log validation loss to wandb
        if self.wandb_initialized:
            wandb.log({
                'val_step/loss': loss.item() if hasattr(loss, 'item') else loss,
                'val_step/epoch': epoch
            }, step=step)
        
        if len(self.optimizer) > 1:
            loss = self.loss_fn(net=self.net,
                                batch=val_batch,
                                epoch=epoch,
                                step=step,
                                opt_idx=1,
                                stage='val_step',
                                )
            if self.wandb_initialized:
                wandb.log({
                    'val_step/dloss': loss.item() if hasattr(loss, 'item') else loss,
                }, step=step)
        
        self.restore_ema()

    @torch.no_grad()
    def validation_epoch(self, val_loader, epoch):
        self.apply_ema()
        self.net.eval()

        pbar = tqdm(val_loader, total=len(val_loader), smoothing=0.01)
        step = 0
        loss_sum = 0.
        dloss_sum = 0.
        
        mae_sum = 0.
        dmae_sum = 0.
        
        mse_sum = 0.
        dmse_sum = 0.
        
        psnr_sum = 0.
        dpsnr_sum = 0.
        
        ssim_sum = 0.
        dssim_sum = 0.
        
        # Flag to log images only for the first validation sample
        first_sample_logged = False
        
        for val_batch in pbar:
            loss = self.loss_fn(net=self.net,
                                batch=val_batch,
                                epoch=epoch,
                                step=step,
                                opt_idx=0,
                                stage='val',
                                write=False)
            loss_sum += loss

            MAE, MSE, PSNR, SSIM = self.psnr_fn(net=self.net,
                                batch=val_batch,
                                epoch=epoch,
                                step=step,
                                opt_idx=0,
                                stage='val',
                                write=False)

            mae_sum += MAE
            mse_sum += MSE
            psnr_sum += PSNR
            ssim_sum += SSIM

            # Log images for the first validation sample only
            if not first_sample_logged and self.wandb_initialized:
                try:
                    # Get ground truth and prediction for the first sample
                    real_output, fake_output, fused_condition = self.sample_results(self.net, val_batch)
                    
                    # Apply normalization if needed
                    if self.config.data.dataset_config.to_normal:
                        real_output = real_output * 0.5 + 0.5
                        fake_output = fake_output * 0.5 + 0.5
                    
                    # Get first sample only - shape should be (1, C, W, D, H)
                    real_first = real_output[0:1]  # (1, C, W, D, H)
                    fake_first = fake_output[0:1]  # (1, C, W, D, H)
                    fused_condition_first = fused_condition[0:1]  # (1, C, W, D, H)
                    
                    # Get middle slices along W and D dimensions
                    mid_h = real_first.shape[4] // 2  # Middle of H dimension
                    
                    real_slice_d = real_first[0, 0, :, :, mid_h].cpu().numpy()  # Middle H slice (W, D)
                    fake_slice_d = fake_first[0, 0, :, :, mid_h].cpu().numpy()  # Middle H slice (W, D)

                    fused_condition_d = fused_condition_first[0, 0, :, :, mid_h].cpu().numpy()  # Middle Condition slice
                    
                    # Normalize slices for better visualization
                    real_slice_d = (real_slice_d - real_slice_d.min()) / (real_slice_d.max() - real_slice_d.min() + 1e-8)
                    fake_slice_d = (fake_slice_d - fake_slice_d.min()) / (fake_slice_d.max() - fake_slice_d.min() + 1e-8)
                    fused_condition_d = (fused_condition_d - fused_condition_d.min()) / (fused_condition_d.max() - fused_condition_d.min() + 1e-8)
                    
                    # Log images to wandb with epoch information
                    wandb_images = {
                        f"val_images/ground_truth_slice_H{mid_h}": wandb.Image(real_slice_d, caption=f"Epoch {epoch} - Ground Truth - H slice {mid_h}"),
                        f"val_images/prediction_slice_H{mid_h}": wandb.Image(fake_slice_d, caption=f"Epoch {epoch} - Prediction - H slice {mid_h}"),
                        f"val_images/fused_condition_slice_H{mid_h}": wandb.Image(fused_condition_d, caption=f"Epoch {epoch} - Fused Condition - H slice {mid_h}"),
                    }
                    
                    wandb.log(wandb_images, step=self.global_step)
                    first_sample_logged = True
                    
                except Exception as e:
                    print(f"Warning: Could not log validation images to wandb: {e}")

            if len(self.optimizer) > 1:
                loss = self.loss_fn(net=self.net,
                                    batch=val_batch,
                                    epoch=epoch,
                                    step=step,
                                    opt_idx=1,
                                    stage='val',
                                    write=False)
                dloss_sum += loss

                MAE, MSE, PSNR, SSIM = self.psnr_fn(net=self.net,
                                batch=val_batch,
                                epoch=epoch,
                                step=step,
                                opt_idx=1,
                                stage='val',
                                write=False)
                dmae_sum += MAE
                dmse_sum += MSE
                dpsnr_sum += PSNR
                dssim_sum += SSIM
            step += 1
            
        average_loss = loss_sum / step
        average_mae = mae_sum / step
        average_mse = mse_sum / step
        average_psnr = psnr_sum / step
        average_ssim = ssim_sum / step

        # TensorBoard logging (existing)
        self.writer.add_scalar(f'val_epoch/loss', average_loss, epoch)
        self.writer.add_scalar(f'val_epoch/mae', average_mae, epoch)
        self.writer.add_scalar(f'val_epoch/mse', average_mse, epoch)
        self.writer.add_scalar(f'val_epoch/psnr', average_psnr, epoch)
        self.writer.add_scalar(f'val_epoch/ssim', average_ssim, epoch)
        
        # Weights & Biases logging
        if self.wandb_initialized:
            wandb.log({
                'val_epoch/loss': average_loss.item() if hasattr(average_loss, 'item') else average_loss,
                'val_epoch/mae': average_mae.item() if hasattr(average_mae, 'item') else average_mae,
                'val_epoch/mse': average_mse.item() if hasattr(average_mse, 'item') else average_mse,
                'val_epoch/psnr': average_psnr.item() if hasattr(average_psnr, 'item') else average_psnr,
                'val_epoch/ssim': average_ssim.item() if hasattr(average_ssim, 'item') else average_ssim,
                'epoch': epoch
            }, step=self.global_step)
        
        if len(self.optimizer) > 1:
            average_dloss = dloss_sum / step
            average_dmae = dmae_sum / step
            average_dmse = dmse_sum / step
            average_dpsnr = dpsnr_sum / step
            average_dssim = dssim_sum / step
            
            # TensorBoard logging for discriminator metrics (existing)
            self.writer.add_scalar(f'val_dloss_epoch/loss', average_dloss, epoch)
            self.writer.add_scalar(f'val_dmae_epoch/mae', average_dmae, epoch)
            self.writer.add_scalar(f'val_dmse_epoch/mse', average_dmse, epoch)
            self.writer.add_scalar(f'val_dpsnr_epoch/psnr', average_dpsnr, epoch)
            self.writer.add_scalar(f'val_dssim_epoch/ssim', average_dssim, epoch)
            
            # Weights & Biases logging for discriminator metrics
            if self.wandb_initialized:
                wandb.log({
                    'val_dloss_epoch/loss': average_dloss.item() if hasattr(average_dloss, 'item') else average_dloss,
                    'val_dmae_epoch/mae': average_dmae.item() if hasattr(average_dmae, 'item') else average_dmae,
                    'val_dmse_epoch/mse': average_dmse.item() if hasattr(average_dmse, 'item') else average_dmse,
                    'val_dpsnr_epoch/psnr': average_dpsnr.item() if hasattr(average_dpsnr, 'item') else average_dpsnr,
                    'val_dssim_epoch/ssim': average_dssim.item() if hasattr(average_dssim, 'item') else average_dssim,
                    'epoch': epoch
                }, step=self.global_step)
        
        self.restore_ema()
        return average_loss
    

    @torch.no_grad()
    def sample_step(self, train_batch, val_batch):
        self.apply_ema()
        self.net.eval()
        sample_path = make_dir(os.path.join(self.config.result.image_path, str(self.global_step)))
        if self.config.training.use_DDP:
            self.sample(self.net.module, train_batch, sample_path, stage='train')
            self.sample(self.net.module, val_batch, sample_path, stage='val')
        else:
            self.sample(self.net, train_batch, sample_path, stage='train')
            self.sample(self.net, val_batch, sample_path, stage='val')
        self.restore_ema()

    # abstract methods
    @abstractmethod
    def print_model_summary(self, net):
        pass

    @abstractmethod
    def initialize_model(self, config):
        """
        initialize model
        :param config: config
        :return: nn.Module
        """
        pass


    @abstractmethod
    def initialize_optimizer_scheduler(self, net, config):
        """
        initialize optimizer and scheduler
        :param net: nn.Module
        :param config: config
        :return: a list of optimizers; a list of schedulers
        """
        pass
    

    @abstractmethod
    def loss_fn(self, net, batch, epoch, step, opt_idx=0, stage='train', write=True):
        """
        loss function
        :param net: nn.Module
        :param batch: batch
        :param epoch: global epoch
        :param step: global step
        :param opt_idx: optimizer index, default is 0; set it to 1 for GAN discriminator
        :param stage: train, val, test
        :param write: write loss information to SummaryWriter
        :return: a scalar of loss
        """
        pass


    @abstractmethod
    def sample(self, net, batch, sample_path, stage='train'):
        """
        sample a single batch
        :param net: nn.Module
        :param batch: batch
        :param sample_path: path to save samples
        :param stage: train, val, test
        :return:
        """
        pass

    @abstractmethod
    def sample_to_eval(self, net, test_loader, sample_path):
        """
        sample among the test dataset to calculate evaluation metrics
        :param net: nn.Module
        :param test_loader: test dataloader
        :param sample_path: path to save samples
        :return:
        """
        pass

    def on_save_checkpoint(self, net, train_loader, val_loader, epoch, step):
        """
        additional operations whilst saving checkpoint
        :param net: nn.Module
        :param train_loader: train data loader
        :param val_loader: val data loader
        :param epoch: epoch
        :param step: step
        :return:
        """
        pass

    def train(self):
        print(self.__class__.__name__)
        train_dataset, val_dataset, test_dataset = prepare_xray_ct_dataloader(
                json_data_list=self.config.data.dataset_config.json_data_list,
                data_base_dir=self.config.data.dataset_config.data_base_dir,
                batch_size=self.config.data.dataset_config.batch_size,
                fold=self.config.data.dataset_config.fold,
                cache_rate=self.config.data.dataset_config.cache_rate,
                rank=self.config.data.dataset_config.rank,
                world_size=self.config.data.dataset_config.world_size,
                shuffle=self.config.data.dataset_config.shuffle,
                ct_size=self.config.data.dataset_config.ct_size,
                hu_range=(getattr(self.config.data.dataset_config, 'hu_min', -100),
                          getattr(self.config.data.dataset_config, 'hu_max', 900)),
                x_ray_size=(getattr(self.config.data.dataset_config, 'xray_size', 1024),) * 2,
                views=getattr(self.config.data.dataset_config, 'views', 2),
                sr_size=getattr(self.config.data.dataset_config, 'sr_size', None),
                augmentatin_factor_train=self.config.data.dataset_config.augmentation_factor_train,
                augmentatin_factor_val=self.config.data.dataset_config.augmentation_factor_val,
                augmentatin_factor_test=self.config.data.dataset_config.augmentation_factor_test,
                num_train_samples=self.config.data.dataset_config.num_train_samples,
                num_validation_samples=self.config.data.dataset_config.num_validation_samples,
                num_test_samples=self.config.data.dataset_config.num_test_samples,
                include_body_region=self.config.data.dataset_config.include_body_region,
            )

        train_sampler = None
        val_sampler = None
        test_sampler = None
        if self.config.training.use_DDP:
            train_sampler = torch.utils.data.distributed.DistributedSampler(train_dataset)
            val_sampler = torch.utils.data.distributed.DistributedSampler(val_dataset)
            test_sampler = torch.utils.data.distributed.DistributedSampler(test_dataset)
            train_loader, val_loader, test_loader = prepare_xray_ct_dataloader(
                json_data_list=self.config.data.dataset_config.json_data_list,
                data_base_dir=self.config.data.dataset_config.data_base_dir,
                batch_size=self.config.data.dataset_config.batch_size,
                fold=self.config.data.dataset_config.fold,
                cache_rate=self.config.data.dataset_config.cache_rate,
                rank=self.config.data.dataset_config.rank,
                world_size=self.config.data.dataset_config.world_size,
                shuffle=self.config.data.dataset_config.shuffle,
                ct_size=self.config.data.dataset_config.ct_size,
                hu_range=(getattr(self.config.data.dataset_config, 'hu_min', -100),
                          getattr(self.config.data.dataset_config, 'hu_max', 900)),
                x_ray_size=(getattr(self.config.data.dataset_config, 'xray_size', 1024),) * 2,
                views=getattr(self.config.data.dataset_config, 'views', 2),
                sr_size=getattr(self.config.data.dataset_config, 'sr_size', None),
                augmentatin_factor_train=self.config.data.dataset_config.augmentation_factor_train,
                augmentatin_factor_val=self.config.data.dataset_config.augmentation_factor_val,
                augmentatin_factor_test=self.config.data.dataset_config.augmentation_factor_test,
                num_train_samples=self.config.data.dataset_config.num_train_samples,
                num_validation_samples=self.config.data.dataset_config.num_validation_samples,
                num_test_samples=self.config.data.dataset_config.num_test_samples,
                include_body_region=self.config.data.dataset_config.include_body_region,
                train_sample=train_sampler,
                val_sampler=val_sampler,
                test_sampler=test_sampler
            )
            
        else:
            train_loader, val_loader, test_loader = prepare_xray_ct_dataloader(
                json_data_list=self.config.data.dataset_config.json_data_list,
                data_base_dir=self.config.data.dataset_config.data_base_dir,
                batch_size=self.config.data.dataset_config.batch_size,
                fold=self.config.data.dataset_config.fold,
                cache_rate=self.config.data.dataset_config.cache_rate,
                rank=self.config.data.dataset_config.rank,
                world_size=self.config.data.dataset_config.world_size,
                shuffle=self.config.data.dataset_config.shuffle,
                ct_size=self.config.data.dataset_config.ct_size,
                hu_range=(getattr(self.config.data.dataset_config, 'hu_min', -100),
                          getattr(self.config.data.dataset_config, 'hu_max', 900)),
                x_ray_size=(getattr(self.config.data.dataset_config, 'xray_size', 1024),) * 2,
                views=getattr(self.config.data.dataset_config, 'views', 2),
                sr_size=getattr(self.config.data.dataset_config, 'sr_size', None),
                augmentatin_factor_train=self.config.data.dataset_config.augmentation_factor_train,
                augmentatin_factor_val=self.config.data.dataset_config.augmentation_factor_val,
                augmentatin_factor_test=self.config.data.dataset_config.augmentation_factor_test,
                num_train_samples=self.config.data.dataset_config.num_train_samples,
                num_validation_samples=self.config.data.dataset_config.num_validation_samples,
                num_test_samples=self.config.data.dataset_config.num_test_samples,
                include_body_region=self.config.data.dataset_config.include_body_region,
            )


        print(f"Traindataset length: {len(train_loader)}")
        print(f"Validationdataset length: {len(val_loader)}")


        epoch_length = len(train_loader)
        start_epoch = self.global_epoch
        print(
            f"start training {self.config.model.model_name} on {self.config.data.dataset_name}, {len(train_loader)} iters per epoch")

        try:
            accumulate_grad_batches = self.config.training.accumulate_grad_batches
            best_val_loss = -1.0

            for epoch in range(start_epoch, self.config.training.n_epochs):
                if self.global_step > self.config.training.n_steps:
                    break

                if self.config.training.use_DDP:
                    train_sampler.set_epoch(epoch)
                    val_sampler.set_epoch(epoch)

                pbar = tqdm(train_loader, total=len(train_loader), smoothing=0.01)
                self.global_epoch = epoch
                start_time = time.time()
                
                # Track losses for epoch average
                epoch_losses = []
                epoch_dlosses = []
                
                for train_batch in pbar:
                    self.global_step += 1
                    self.net.train()

                    losses = []
                    for i in range(len(self.optimizer)):
                        loss = self.loss_fn(net=self.net,
                                            batch=train_batch,
                                            epoch=epoch,
                                            step=self.global_step,
                                            opt_idx=i,
                                            stage='train',)

                        loss.backward()
                        if self.global_step % accumulate_grad_batches == 0:
                            self.optimizer[i].step()
                            self.optimizer[i].zero_grad()
                            if self.scheduler is not None:
                                self.scheduler[i].step(loss)
                        losses.append(loss.detach().mean())
                    
                    # Store losses for epoch average
                    epoch_losses.append(losses[0].item())
                    if len(losses) > 1:
                        epoch_dlosses.append(losses[1].item())
                    
                    # Log training losses to wandb
                    if self.wandb_initialized:
                        log_dict = {
                            'train/loss': losses[0].item(),
                            'train/epoch': epoch,
                            'train/learning_rate': self.optimizer[0].param_groups[0]['lr']
                        }
                        if len(losses) > 1:
                            log_dict['train/dloss'] = losses[1].item()
                            if len(self.optimizer) > 1:
                                log_dict['train/d_learning_rate'] = self.optimizer[1].param_groups[0]['lr']
                        
                        wandb.log(log_dict, step=self.global_step)

                    if self.use_ema and self.global_step % (self.update_ema_interval*accumulate_grad_batches) == 0:
                        self.step_ema()

                    if len(self.optimizer) > 1:
                        pbar.set_description(
                            (
                                f'Epoch: [{epoch + 1} / {self.config.training.n_epochs}] '
                                f'iter: {self.global_step} loss-1: {losses[0]:.4f} loss-2: {losses[1]:.4f}'
                            )
                        )
                    else:
                        pbar.set_description(
                            (
                                f'Epoch: [{epoch + 1} / {self.config.training.n_epochs}] '
                                f'iter: {self.global_step} loss: {losses[0]:.4f}'
                            )
                        )

                    with torch.no_grad():
                        if self.global_step % 50 == 0:
                            val_batch = next(iter(val_loader))
                            self.validation_step(val_batch=val_batch, epoch=epoch, step=self.global_step)

                        if self.global_step % int(self.config.training.sample_interval * epoch_length) == 0:
                            if not self.config.training.use_DDP or \
                                    (self.config.training.use_DDP and self.config.training.local_rank) == 0:
                                val_batch = next(iter(val_loader))
                                self.sample_step(val_batch=val_batch, train_batch=train_batch)
                                torch.cuda.empty_cache()
                
                # Log average training loss for the epoch
                if self.wandb_initialized and epoch_losses:
                    avg_epoch_loss = sum(epoch_losses) / len(epoch_losses)
                    log_dict = {
                        'train_epoch/average_loss': avg_epoch_loss,
                        'train_epoch/epoch': epoch
                    }
                    if epoch_dlosses:
                        avg_epoch_dloss = sum(epoch_dlosses) / len(epoch_dlosses)
                        log_dict['train_epoch/average_dloss'] = avg_epoch_dloss
                    
                    wandb.log(log_dict, step=self.global_step)

                end_time = time.time()
                elapsed_rounded = int(round((end_time-start_time)))
                print("training time: " + str(datetime.timedelta(seconds=elapsed_rounded)))

                # validation
                if (epoch + 1) % self.config.training.validation_interval == 0 or (
                        epoch + 1) == self.config.training.n_epochs:
                    if not self.config.training.use_DDP or \
                            (self.config.training.use_DDP and self.config.training.local_rank) == 0:
                        with torch.no_grad():
                            print("validating epoch...")
                            average_loss = self.validation_epoch(val_loader, epoch)

                            if best_val_loss == -1.0 or average_loss < best_val_loss:
                                best_val_loss = average_loss
                                
                                # Log best validation loss to wandb
                                if self.wandb_initialized:
                                    wandb.log({
                                        'val_epoch/best_loss': best_val_loss.item(),
                                    }, step=self.global_step)
                                
                                if self.config.args.save_best_val:
                                    print(f"saving best checkpoint on val at epoch {epoch}...")
                                    self.on_save_checkpoint(self.net, train_loader, val_loader, epoch, self.global_step)
                                    model_states, optimizer_scheduler_states = self.get_checkpoint_states(stage='epoch_end')
                                    torch.save(model_states,
                                               os.path.join(self.config.result.ckpt_path, f'best_model.pth'))
                                    torch.save(optimizer_scheduler_states,
                                               os.path.join(self.config.result.ckpt_path, f'best_optim_sche.pth'))

                            torch.cuda.empty_cache()
                            print("validating epoch success")

                # save checkpoint
                if (epoch + 1) % self.config.training.save_interval == 0 or \
                        (epoch + 1) == self.config.training.n_epochs or \
                        self.global_step > self.config.training.n_steps:
                    if not self.config.training.use_DDP or \
                            (self.config.training.use_DDP and self.config.training.local_rank) == 0:
                        with torch.no_grad():
                            print("saving latest checkpoint...")
                            self.on_save_checkpoint(self.net, train_loader, val_loader, epoch, self.global_step)
                            model_states, optimizer_scheduler_states = self.get_checkpoint_states(stage='epoch_end')

                            # save latest checkpoint
                            temp = 0
                            while temp < epoch + 1:
                                remove_file(os.path.join(self.config.result.ckpt_path, f'latest_model_{temp}.pth'))
                                remove_file(
                                    os.path.join(self.config.result.ckpt_path, f'latest_optim_sche_{temp}.pth'))
                                temp += 1
                            torch.save(model_states,
                                       os.path.join(self.config.result.ckpt_path,
                                                    f'latest_model_{epoch + 1}.pth'))
                            torch.save(optimizer_scheduler_states,
                                       os.path.join(self.config.result.ckpt_path,
                                                    f'latest_optim_sche_{epoch + 1}.pth'))
                            torch.save(model_states,
                                       os.path.join(self.config.result.ckpt_path,
                                                    f'last_model.pth'))
                            torch.save(optimizer_scheduler_states,
                                       os.path.join(self.config.result.ckpt_path,
                                                    f'last_optim_sche.pth'))

                            # save top_k checkpoints
                            model_ckpt_name = f'top_model_epoch_{epoch + 1}.pth'
                            optim_sche_ckpt_name = f'top_optim_sche_epoch_{epoch + 1}.pth'

                            if self.config.args.save_top:
                                print("save top model start...")
                                top_key = 'top'
                                if top_key not in self.topk_checkpoints:
                                    print('top key not in topk_checkpoints')
                                    self.topk_checkpoints[top_key] = {"loss": average_loss,
                                                                      'model_ckpt_name': model_ckpt_name,
                                                                      'optim_sche_ckpt_name': optim_sche_ckpt_name}

                                    print(f"saving top checkpoint: average_loss={average_loss} epoch={epoch + 1}")
                                    torch.save(model_states,
                                               os.path.join(self.config.result.ckpt_path, model_ckpt_name))
                                    torch.save(optimizer_scheduler_states,
                                               os.path.join(self.config.result.ckpt_path, optim_sche_ckpt_name))
                                else:
                                    if average_loss < self.topk_checkpoints[top_key]["loss"]:
                                        print("remove " + self.topk_checkpoints[top_key]["model_ckpt_name"])
                                        remove_file(os.path.join(self.config.result.ckpt_path,
                                                                 self.topk_checkpoints[top_key]['model_ckpt_name']))
                                        remove_file(os.path.join(self.config.result.ckpt_path,
                                                                 self.topk_checkpoints[top_key]['optim_sche_ckpt_name']))

                                        print(
                                            f"saving top checkpoint: average_loss={average_loss} epoch={epoch + 1}")

                                        self.topk_checkpoints[top_key] = {"loss": average_loss,
                                                                          'model_ckpt_name': model_ckpt_name,
                                                                          'optim_sche_ckpt_name': optim_sche_ckpt_name}

                                        torch.save(model_states,
                                                   os.path.join(self.config.result.ckpt_path, model_ckpt_name))
                                        torch.save(optimizer_scheduler_states,
                                                   os.path.join(self.config.result.ckpt_path, optim_sche_ckpt_name))
            
            # Finish wandb run normally
            if self.wandb_initialized:
                wandb.finish()
                
        except BaseException as e:
            if not self.config.training.use_DDP or (self.config.training.use_DDP and self.config.training.local_rank) == 0:
                print("exception save model start....")
                print(self.__class__.__name__)
                model_states, optimizer_scheduler_states = self.get_checkpoint_states(stage='exception')
                torch.save(model_states,
                           os.path.join(self.config.result.ckpt_path, f'last_model.pth'))
                torch.save(optimizer_scheduler_states,
                           os.path.join(self.config.result.ckpt_path, f'last_optim_sche.pth'))

                print("exception save model success!")
                
                # Mark wandb run as crashed but allow resuming
                if self.wandb_initialized:
                    wandb.run.summary["crashed"] = True
                    wandb.run.summary["crash_epoch"] = self.global_epoch
                    wandb.run.summary["crash_step"] = self.global_step
                    wandb.finish(exit_code=1)

            print('str(Exception):\t', str(Exception))
            print('str(e):\t\t', str(e))
            print('repr(e):\t', repr(e))
            print('traceback.print_exc():')
            traceback.print_exc()
            print('traceback.format_exc():\n%s' % traceback.format_exc())

    @torch.no_grad()
    def test_batch(self, data):
        """Run inference on a single pre-loaded batch and return
        (ground_truth, synthesized_volume, fused_condition). Used by the
        generation pipeline, which drives the data loading itself."""
        if self.use_ema:
            self.apply_ema()
        self.net.eval()
        return self.sample_results(self.net, data)

    @torch.no_grad()
    def test(self):

        print(f"Testing epoch {self.global_epoch}")
        print(f"data list {self.config.data.dataset_config.json_data_list}")

        train_loader, val_loader, test_loader = prepare_xray_ct_dataloader(
                json_data_list=self.config.data.dataset_config.json_data_list,
                data_base_dir=self.config.data.dataset_config.data_base_dir,
                batch_size=self.config.data.dataset_config.batch_size,
                fold=self.config.data.dataset_config.fold,
                cache_rate=self.config.data.dataset_config.cache_rate,
                rank=self.config.data.dataset_config.rank,
                world_size=self.config.data.dataset_config.world_size,
                shuffle=False,
                num_train_samples=self.config.data.dataset_config.num_train_samples,
                ct_size=self.config.data.dataset_config.ct_size,
                hu_range=(getattr(self.config.data.dataset_config, 'hu_min', -100),
                          getattr(self.config.data.dataset_config, 'hu_max', 900)),
                x_ray_size=(getattr(self.config.data.dataset_config, 'xray_size', 1024),) * 2,
                views=getattr(self.config.data.dataset_config, 'views', 2),
                sr_size=getattr(self.config.data.dataset_config, 'sr_size', None),
                num_validation_samples=self.config.data.dataset_config.num_validation_samples,
                num_test_samples=self.config.data.dataset_config.num_test_samples,
                include_body_region=self.config.data.dataset_config.include_body_region,
            )

        if self.use_ema:
            self.apply_ema()

        self.net.eval()
        
        sample_path = self.config.result.sample_to_eval_path
        sample_path = make_dir(os.path.join(sample_path, 'Test_samples'))

        mae_score = []
        mse_score = []
        psnr_score = []
        ssim_score = []

        eva_data = []

        print(f"Number test samples: {len(test_loader)}")

        for idx, data in enumerate(val_loader):
            
                
            scan_id = data["id"]
            

            whole_real_scan = []
            whole_fake_scan = []

            real_B, fake_B = [], []

            real_output, fake_output, _ = self.sample_results(self.net, data)

            if self.config.data.dataset_config.to_normal:
                real_output = real_output * 0.5 + 0.5
                fake_output = fake_output * 0.5 + 0.5
            
            target_shape = (128, 128, 128) # target MRI shape
            #real_output = resize_img(real_output, target_shape[0], target_shape[1], target_shape[2])
            #fake_output = resize_img(fake_output, target_shape[0], target_shape[1], target_shape[2])

            real_B.append(real_output)
            fake_B.append(fake_output)

            whole_real_scan.append(real_output)
            whole_fake_scan.append(fake_output)

            whole_real_scan = torch.cat(whole_real_scan, dim=0).cpu().numpy()
            whole_fake_scan = torch.cat(whole_fake_scan, dim=0).cpu().numpy()
        
            if self.config.testing.save_syn_scans:                         
                for batch_idx in range(whole_real_scan.shape[0]):
                    name = str(scan_id[batch_idx])
                    _whole_fake_scan = nib.Nifti1Image(whole_fake_scan[batch_idx].squeeze(), affine=affine)
                    _whole_fake_scan.to_filename(os.path.join(sample_path, f'{name}_syn_CT.nii.gz'))
                    _whole_real_scan = nib.Nifti1Image(whole_real_scan[batch_idx].squeeze(), affine=affine)
                    _whole_real_scan.to_filename(os.path.join(sample_path, f'{name}_real_CT.nii.gz'))
                
            real_B = torch.cat(real_B, dim=0)
            fake_B = torch.cat(fake_B, dim=0)

            MAE = F.l1_loss(real_B, fake_B)
            MSE = F.mse_loss(real_B, fake_B)
            PSNR = psnr(real_B, fake_B)
            SSIM = ssim3D(real_B, fake_B) 

            
            print(f'____ID: {scan_id} ____')
            print('MAE: {:.6f}'.format(MAE))
            print('MSE: {:.6f}'.format(MSE))
            print('PSNR: {:.6f}'.format(PSNR.mean().item()))
            print('SSIM: {:.6f}'.format(SSIM.item()))

            mae_score.append(MAE)  
            mse_score.append(MSE)  
            psnr_score.append(PSNR.mean().item())
            ssim_score.append(SSIM.item())

            eva_data.append([str(scan_id[0]), MAE.item(), MSE.item(), PSNR.mean().item(), SSIM.item()])
            

        MAE = sum(mae_score) / len(mae_score)
        MSE = sum(mse_score) / len(mse_score)
        PSNR = sum(psnr_score) / len(psnr_score)
        SSIM = sum(ssim_score) / len(ssim_score)

        print('______Total avg________')
        print('MAE: {:.6f}'.format(MAE))
        print('MSE: {:.6f}'.format(MSE))
        print('PSNR: {:.6f}'.format(PSNR))
        print('SSIM: {:.6f}'.format(SSIM))

        score_file = os.path.join(sample_path, '_scores.txt')

        
        df = pd.DataFrame(eva_data, columns=['ID', 'MAE', 'MSE', 'PSNR', 'SSIM'])

        mean_ssim = df['SSIM'].mean()
        median_ssim = df['SSIM'].median()
        max_ssim = df['SSIM'].max()
        min_ssim = df['SSIM'].min()
        std_ssim = df['SSIM'].std()
        
        mean_psnr = df['PSNR'].mean()
        median_psnr = df['PSNR'].median()
        max_psnr = df['PSNR'].max()
        min_psnr = df['PSNR'].min()
        std_psnr = df['PSNR'].std()
            
        mean_mse = df['MSE'].mean()
        median_mse = df['MSE'].median()
        max_mse = df['MSE'].max()
        min_mse = df['MSE'].min()
        std_mse = df['MSE'].std()

        mean_mae = df['MAE'].mean()
        median_mae = df['MAE'].median()
        max_mae = df['MAE'].max()
        min_mae = df['MAE'].min()
        std_mae = df['MAE'].std()

        print("+++++++++total number of samples = {} ++++++++".format(len(eva_data)))
        print(f"MAE: MEAN {mean_mae}, STD {std_mae}, Median {median_mae}, Max {max_mae}, Min {min_mae}")
        print(f"MSE: MEAN {mean_mse},STD {std_mse}, Median {median_mse}, Max {max_mse}, Min {min_mse}")
        print(f"PSNR: MEAN {mean_psnr}, STD {std_psnr}, Median {median_psnr}, Max {max_psnr}, Min {min_psnr}")
        print(f"SSIM: MEAN {mean_ssim}, STD {std_ssim}, Median {median_ssim}, Max {max_ssim}, Min {min_ssim}")
        
