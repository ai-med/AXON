import os

import torch.optim.lr_scheduler
from torch.utils.data import DataLoader
import torch.nn as nn

from PIL import Image
from Register import Registers
from model.BrownianBridge.BrownianBridgeModel import BrownianBridgeModel
from model.BrownianBridge.DecodingBrownianBridgeModel import DecodingBrownianBridgeModel

from runners.DiffusionBasedModelRunners.DiffusionBaseRunner import DiffusionBaseRunner
from runners.utils import weights_init, get_optimizer, get_dataset, make_dir, get_image_grid
from tqdm.autonotebook import tqdm
from torchsummary import summary
import random
import nibabel as nib
from pathlib import Path
from evaluation.ssim import *
import torch.nn.functional as F
import matplotlib.pyplot as plt
from torchvision.utils import save_image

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




@Registers.runners.register_with_name('CoarseDiffRunner')
class CoarseDiffRunner(DiffusionBaseRunner):
    def __init__(self, config):
        super().__init__(config)

    def initialize_model(self, config):
        

        if config.model.model_type == "BBM":
            bbdmnet = BrownianBridgeModel(config.model).to(config.training.device[0])
        elif config.model.model_type == "CoarseDiff":
            bbdmnet = DecodingBrownianBridgeModel(config.model).to(config.training.device[0])
        else:
            raise NotImplementedError
        bbdmnet.apply(weights_init)
        return bbdmnet

    def load_model_from_checkpoint(self):
        states = super().load_model_from_checkpoint()


    def print_model_summary(self, net):
        def get_parameter_number(model):
            total_num = sum(p.numel() for p in model.parameters())
            trainable_num = sum(p.numel() for p in model.parameters() if p.requires_grad)
            return total_num, trainable_num

        total_num, trainable_num = get_parameter_number(net)
        print("Total Number of parameter: %.2fM" % (total_num / 1e6))
        print("Trainable Number of parameter: %.2fM" % (trainable_num / 1e6))

    def initialize_optimizer_scheduler(self, net, config):
        optimizer = get_optimizer(config.model.BB.optimizer, net.get_parameters())
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer=optimizer,
                                                               mode='min',
                                                               threshold_mode='rel',
                                                               **vars(config.model.BB.lr_scheduler))
        return [optimizer], [scheduler]
    

    @torch.no_grad()
    def get_checkpoint_states(self, stage='epoch_end'):
        model_states, optimizer_scheduler_states = super().get_checkpoint_states()
        return model_states, optimizer_scheduler_states

    def psnr_fn(self, net, batch, epoch, step, opt_idx=0, stage='train', write=True):

        if len(batch["image_original"]) > 3:
            (condition, condition_name) = batch[2]
            condition = condition.to(self.config.training.device[0])
        else:
            condition = None

        whole_real_scan = []
        whole_fake_scan = []

        real_B, fake_B = [], []

        real_output, fake_output, _ = self.sample_results(self.net, batch)

        if self.config.data.dataset_config.to_normal:
            real_output = real_output * 0.5 + 0.5
            fake_output = fake_output * 0.5 + 0.5

        real_B.append(real_output)
        fake_B.append(fake_output)

        whole_real_scan.append(real_output)
        whole_fake_scan.append(fake_output)

        whole_real_scan = torch.cat(whole_real_scan, dim=0).cpu().numpy()
        whole_fake_scan = torch.cat(whole_fake_scan, dim=0).cpu().numpy()

        real_B = torch.cat(real_B, dim=0)
        fake_B = torch.cat(fake_B, dim=0)

        MAE = F.l1_loss(real_B, fake_B)
        MSE = F.mse_loss(real_B, fake_B)
        PSNR = psnr(real_B, fake_B)
        SSIM = ssim3D(real_B, fake_B) 

        
        return MAE.item(), MSE.item(), PSNR.item(), SSIM.item()
    

    def save_ct_as_nifti(self, ct_tensor, out_path="ct_volume.nii.gz", spacing=(1.0, 1.0, 1.0)):
        """
        Save a CT volume to NIfTI.
        ct_tensor: torch.Tensor with shape [1,1,D,H,W] or [D,H,W]
        spacing: (sx, sy, sz) voxel sizes in mm for X, Y, Z.
        Note: ct_tensor is [D,H,W] (Z,Y,X). We transpose to (X,Y,Z) for NIfTI.
        """
        if ct_tensor.ndim == 5:
            vol = ct_tensor[0, 0]  # [D,H,W]
        elif ct_tensor.ndim == 3:
            vol = ct_tensor
        else:
            raise ValueError("ct_tensor must be shape [1,1,D,H,W] or [D,H,W]")

        vol_np = vol.detach().cpu().numpy().astype(np.float32)  # [D,H,W] = (Z,Y,X)
        vol_xyz = np.transpose(vol_np, (2, 1, 0))               # -> [X,Y,Z]
        sx, sy, sz = spacing
        affine = np.diag([sx, sy, sz, 1.0])                     # voxel sizes on diag
        img = nib.Nifti1Image(vol_xyz, affine)
        nib.save(img, out_path)

    def get_labels(self, batch):
        """Stack the conditioning X-ray view(s) of a batch into a tensor of
        shape (views, B, C, H, W). views is taken from the shared AXON
        config: 2 -> frontal + lateral, 1 -> frontal only."""
        device = self.config.training.device[0]
        views = getattr(self.config.data.dataset_config, 'views', 2)
        if views == 2:
            return torch.stack((batch["label_front"].to(device),
                                batch["label_side"].to(device)), dim=0)
        return batch["label"].to(device).unsqueeze(0)

    def loss_fn(self, net, batch, epoch, step, opt_idx=0, stage='train', write=True):
        images = batch["image_original"].to(self.config.training.device[0])
        labels = self.get_labels(batch)

        if len(batch["image_original"]) > 3:
            (condition, condition_name) = batch[2]
            condition = condition.to(self.config.training.device[0])
        else:
            condition = None

        loss, additional_info = net(images, labels, condition=condition)
        
        if write:
            self.writer.add_scalar(f'loss/{stage}', loss, step)
            if additional_info.__contains__('recloss_noise'):
                self.writer.add_scalar(f'recloss_noise/{stage}', additional_info['recloss_noise'], step)
            if additional_info.__contains__('recloss_xy'):
                self.writer.add_scalar(f'recloss_xy/{stage}', additional_info['recloss_xy'], step)
        return loss
    
    
    @torch.no_grad()
    def sample(self, net, batch, sample_path, stage='train'):
        # Intermediate sampling during training is handled via
        # sample_results(); this hook intentionally does nothing.
        return

    @torch.no_grad()
    def sample_results(self, net, test_batch):

        x = test_batch["image_original"].to(self.config.training.device[0])
        labels = self.get_labels(test_batch)

        if len(test_batch["image_original"]) > 3:
            (condition, condition_name) = test_batch[2]
            condition = condition.to(self.config.training.device[0])
        else:
            condition = None

        sample, condition = net.sample(labels, condition=condition, clip_denoised=self.config.testing.clip_denoised, target_shape=x.shape[-3:])
        
        return x, sample, condition
        
    @torch.no_grad()
    def sample_to_eval(self, net, test_loader, sample_path):
        pass

