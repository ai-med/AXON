##### 3D Shape-to-Image Brownian Bridge Diffusion for Brain MRI Synthesis from Cortical Surfaces #####
# code based on BBDM (https://arxiv.org/abs/2205.07680) #
#########################################################

import torch
import torch.nn as nn
import torch.nn.functional as F
from functools import partial
from tqdm.autonotebook import tqdm
import numpy as np
import nibabel as nib

from model.utils import extract, default
from model.BrownianBridge.base.modules.diffusionmodules.openaimodel import UNetModel


class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.same_shape = (in_channels == out_channels) and (stride == 1)

        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1)
        self.bn1 = nn.GroupNorm(8, out_channels)
        self.relu = nn.ReLU(inplace=True)

        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.GroupNorm(8, out_channels)

        if not self.same_shape:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride),
                nn.GroupNorm(8, out_channels)
            )
        else:
            self.downsample = nn.Identity()

    def forward(self, x):
        identity = self.downsample(x)

        out = self.relu(self.bn1(self.conv1(x)))

        out = self.bn2(self.conv2(out))

        out = self.relu(out + identity)
        return out


class FlexibleXRayEncoder(nn.Module):
    def __init__(self, num_downsamples=4, target_d=128):
        super().__init__()
        self.num_downsamples = num_downsamples
        self.total_stride = 2 ** num_downsamples
        self.target_d = target_d

        self.encoder_blocks = nn.ModuleList()
        in_channels = 1
        out_channels = 16
        base_channels = 16

        # Encoder: Downsample H, W and increase channels
        for i in range(num_downsamples):
            mid_channels = min(base_channels * (2 ** i), 256)
            out_channels = min(mid_channels * 2, 256)

            block = nn.Sequential(
                ResidualBlock(in_channels, mid_channels, stride=2),
                ResidualBlock(mid_channels, out_channels, stride=1)
            )
            self.encoder_blocks.append(block)
            in_channels = out_channels

        # Final projection to match target_D
        if in_channels != target_d:
            self.project_to_depth = nn.Sequential(
                nn.Conv2d(in_channels, target_d, kernel_size=1),
                nn.GroupNorm(8, target_d),
                nn.ReLU(inplace=True)
            )
        else:
            self.project_to_depth = nn.Identity()

    def forward(self, xray, target_shape, permutation=(0, 2, 1, 3)):
        """
        xray: [B, 1, H_raw, W_raw]
        target_shape: (W, D, H)
        """
        xray = xray.to(dtype=next(self.parameters()).dtype)
        B = xray.shape[0]

        target_W, target_D, target_H = target_shape
        required_H = target_H * self.total_stride
        required_W = target_W * self.total_stride

        xray = F.interpolate(xray, size=(required_H, required_W), mode='bilinear', align_corners=False)

        feat = xray
        for i, block in enumerate(self.encoder_blocks):
            feat = block(feat)

        # Project channels to target depth
        feat = self.project_to_depth(feat)

        if feat.shape[1] != target_D:
            raise ValueError(f"Output channels ({feat.shape[1]}) != target_D ({target_D})")

        feat = feat.permute(permutation).unsqueeze(1)
        return feat

class FusionBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv3d(2, 32, 3, padding=1)
        self.gn1 = nn.GroupNorm(8, 32)
        self.conv2 = nn.Conv3d(32, 32, 3, padding=1)
        self.gn2 = nn.GroupNorm(8, 32)
        self.conv3 = nn.Conv3d(32, 16, 3, padding=1)
        self.gn3 = nn.GroupNorm(4, 16)
        self.conv4 = nn.Conv3d(16, 1, 1)
        
        self.skip = nn.Conv3d(2, 1, 1)
        
    def forward(self, x):
        identity = self.skip(x)
        
        out = F.relu(self.gn1(self.conv1(x)))
        out = F.relu(self.gn2(self.conv2(out)))
        out = F.relu(self.gn3(self.conv3(out)))
        out = self.conv4(out)
        
        return out + identity

class DecodingBrownianBridgeModel(nn.Module):
    def __init__(self, model_config):
        super().__init__()
        self.model_config = model_config
        # model hyperparameters
        model_params = model_config.BB.params
        self.num_timesteps = model_params.num_timesteps
        self.mt_type = model_params.mt_type
        self.max_var = model_params.max_var if model_params.__contains__("max_var") else 1
        self.eta = model_params.eta if model_params.__contains__("eta") else 1
        self.skip_sample = model_params.skip_sample
        self.sample_type = model_params.sample_type
        self.sample_step = model_params.sample_step
        self.target_depth = model_params.target_depth
        self.steps = None
        self.register_schedule()

        # loss and objective
        self.loss_type = model_params.loss_type
        self.objective = model_params.objective

        # UNet
        self.image_size = model_params.UNetParams.image_size
        self.channels = model_params.UNetParams.in_channels
        self.condition_key = model_params.UNetParams.condition_key

        self.denoise_fn = UNetModel(**vars(model_params.UNetParams))

        self.condition_encoder = FlexibleXRayEncoder(target_d=self.target_depth)

        # Number of conditioning X-ray views (1 = frontal only, 2 = frontal +
        # lateral). Set from the shared AXON config (data.views).
        self.views = getattr(model_config, "views", 2)
        # The fusion block combines the encodings of the two views; it is
        # only needed (and only trained) in the 2-view setting.
        self.fuse3d = FusionBlock() if self.views == 2 else None

    def encode_condition(self, y, target_shape):
        """Encode the conditioning X-ray view(s) into a 3D volume.

        Args:
            y: stacked views of shape (views, B, C, H, W); y[0] is the
               frontal view, y[1] (2-view setting only) the lateral view.
            target_shape: spatial shape of the target CT volume.
        """
        if self.views == 2:
            y_enc_front = self.condition_encoder(y[0], target_shape)
            y_enc_side = self.condition_encoder(y[1], target_shape, permutation=(0, 1, 2, 3))
            return self.fuse3d(torch.cat((y_enc_front, y_enc_side), dim=1))
        return self.condition_encoder(y[0], target_shape)


    def register_schedule(self):
        T = self.num_timesteps

        if self.mt_type == "linear":
            m_min, m_max = 0.001, 0.999
            m_t = np.linspace(m_min, m_max, T)
        elif self.mt_type == "sin":
            m_t = 1.0075 ** np.linspace(0, T, T)
            m_t = m_t / m_t[-1]
            m_t[-1] = 0.999
        else:
            raise NotImplementedError
        m_tminus = np.append(0, m_t[:-1])

        variance_t = 2. * (m_t - m_t ** 2) * self.max_var
        variance_tminus = np.append(0., variance_t[:-1])
        variance_t_tminus = variance_t - variance_tminus * ((1. - m_t) / (1. - m_tminus)) ** 2
        posterior_variance_t = variance_t_tminus * variance_tminus / variance_t

        to_torch = partial(torch.tensor, dtype=torch.float32)
        self.register_buffer('m_t', to_torch(m_t))
        self.register_buffer('m_tminus', to_torch(m_tminus))
        self.register_buffer('variance_t', to_torch(variance_t))
        self.register_buffer('variance_tminus', to_torch(variance_tminus))
        self.register_buffer('variance_t_tminus', to_torch(variance_t_tminus))
        self.register_buffer('posterior_variance_t', to_torch(posterior_variance_t))

        if self.skip_sample:
            if self.sample_type == 'linear':
                midsteps = torch.arange(self.num_timesteps - 1, 1,
                                        step=-((self.num_timesteps - 1) / (self.sample_step - 2))).long()
                self.steps = torch.cat((midsteps, torch.Tensor([1, 0]).long()), dim=0)
            elif self.sample_type == 'cosine':
                steps = np.linspace(start=0, stop=self.num_timesteps, num=self.sample_step + 1)
                steps = (np.cos(steps / self.num_timesteps * np.pi) + 1.) / 2. * self.num_timesteps
                self.steps = torch.from_numpy(steps)
        else:
            self.steps = torch.arange(self.num_timesteps-1, -1, -1)

    def apply(self, weight_init):
        self.denoise_fn.apply(weight_init)
        self.condition_encoder.apply(weight_init)
        if self.fuse3d is not None:
            self.fuse3d.apply(weight_init)
        return self

    def get_parameters(self):
        parameters = list(self.denoise_fn.parameters()) + list(self.condition_encoder.parameters())
        if self.fuse3d is not None:
            parameters += list(self.fuse3d.parameters())
        return parameters

    def forward(self, x, y, condition=None, context=None):
        if self.condition_key == "nocond":
            context = None
        else:
            context = y if context is None else context
            if condition is not None:
                context = torch.cat((context, condition), dim=1)
    
        b, c, h, w, l, device, img_size, = *x.shape, x.device, self.image_size
        # assert h == img_size and w == img_size and l == img_size, f'height and width and depth of image must be {img_size}, but got {h} and {w} and {l}'
        t = torch.randint(0, self.num_timesteps, (b,), device=device).long()
        return self.p_losses(x, y, context=context, t=t)

    def p_losses(self, x0, y, context, t, noise=None):
        """
        model loss
        """
        b, c, h, w, l = x0.shape

        noise = default(noise, lambda: torch.randn_like(x0))


        #Encode condition
        y_enc = self.encode_condition(y, x0.shape[-3:])

        x_t, objective = self.q_sample(x0, y_enc, t, noise)

        objective_recon = self.denoise_fn(x_t, timesteps=t, context=y_enc)

        if self.loss_type == 'l1':
            recloss = (objective - objective_recon).abs().mean()
        elif self.loss_type == 'l2':
            recloss = (objective - objective_recon).pow(2).mean()
            # recloss = F.mse_loss(objective, objective_recon)
        elif self.loss_type == 'l1l2':
            recloss = 1 * (objective - objective_recon).abs().mean() + 0.5 * (objective - objective_recon).pow(2).mean()
            # recloss = F.mse_loss(objective, objective_recon)
        else:
            raise NotImplementedError()
          
        x0_recon = self.predict_x0_from_objective(x_t, y_enc, t, objective_recon)
        log_dict = {
            "loss": recloss,
            "x0_recon": x0_recon
        }
        return recloss, log_dict

    def q_sample(self, x0, y, t, noise=None):
        noise = default(noise, lambda: torch.randn_like(x0))
        m_t = extract(self.m_t, t, x0.shape)
        var_t = extract(self.variance_t, t, x0.shape)
        sigma_t = torch.sqrt(var_t)

        if self.objective == 'grad':
            objective = m_t * (y - x0) + sigma_t * noise
        elif self.objective == 'noise':
            objective = noise
        elif self.objective == 'ysubx':
            objective = y - x0
        else:
            raise NotImplementedError()

        return (
            (1. - m_t) * x0 + m_t * y + sigma_t * noise,
            objective
        )

    def predict_x0_from_objective(self, x_t, y, t, objective_recon):
        if self.objective == 'grad':
            x0_recon = x_t - objective_recon
        elif self.objective == 'noise':
            m_t = extract(self.m_t, t, x_t.shape)
            var_t = extract(self.variance_t, t, x_t.shape)
            sigma_t = torch.sqrt(var_t)
            x0_recon = (x_t - m_t * y - sigma_t * objective_recon) / (1. - m_t)
        elif self.objective == 'ysubx':
            x0_recon = y - objective_recon
        else:
            raise NotImplementedError
        return x0_recon

    @torch.no_grad()
    def q_sample_loop(self, x0, y):
        imgs = [x0]
        for i in tqdm(range(self.num_timesteps), desc='q sampling loop', total=self.num_timesteps):
            t = torch.full((y.shape[0],), i, device=x0.device, dtype=torch.long)
            img, _ = self.q_sample(x0, y, t)
            imgs.append(img)
        return imgs

    @torch.no_grad()
    def p_sample(self, x_t, y, context, i, clip_denoised=False):
        b, *_, device = *x_t.shape, x_t.device
        if self.steps[i] == 0:
            t = torch.full((x_t.shape[0],), self.steps[i], device=x_t.device, dtype=torch.long)

            objective_recon = self.denoise_fn(x_t, timesteps=t, context=y)
            x0_recon = self.predict_x0_from_objective(x_t, y, t, objective_recon=objective_recon)
            if clip_denoised:
                x0_recon.clamp_(-1., 1.)
            return x0_recon, x0_recon
        else:
            t = torch.full((x_t.shape[0],), self.steps[i], device=x_t.device, dtype=torch.long)
            n_t = torch.full((x_t.shape[0],), self.steps[i+1], device=x_t.device, dtype=torch.long)
            objective_recon = self.denoise_fn(x_t, timesteps=t, context=y)
            x0_recon = self.predict_x0_from_objective(x_t, y, t, objective_recon=objective_recon)

            if clip_denoised:
                x0_recon.clamp_(-1., 1.)

            m_t = extract(self.m_t, t, x_t.shape)
            m_nt = extract(self.m_t, n_t, x_t.shape)
            var_t = extract(self.variance_t, t, x_t.shape)
            var_nt = extract(self.variance_t, n_t, x_t.shape)
            sigma2_t = (var_t - var_nt * (1. - m_t) ** 2 / (1. - m_nt) ** 2) * var_nt / var_t
            sigma_t = torch.sqrt(sigma2_t) * self.eta

            noise = torch.randn_like(x_t)
            x_tminus_mean = (1. - m_nt) * x0_recon + m_nt * y + torch.sqrt((var_nt - sigma2_t) / var_t) * \
                            (x_t - (1. - m_t) * x0_recon - m_t * y)

            return x_tminus_mean + sigma_t * noise, x0_recon

    @torch.no_grad()
    def p_sample_loop(self, y, context=None, condition=None, clip_denoised=True, sample_mid_step=False):

        if self.condition_key == "nocond":
            context = None
        else:
            context = y if context is None else context
            if condition is not None:
                context = torch.cat((context, condition), dim=1)

        if sample_mid_step:
            imgs, one_step_imgs = [y], []
            for i in tqdm(range(len(self.steps)), desc=f'sampling loop time step', total=len(self.steps)):
                img, x0_recon = self.p_sample(x_t=imgs[-1], y=y, context=context, i=i, clip_denoised=clip_denoised)
                imgs.append(img)
                one_step_imgs.append(x0_recon)
            return imgs, one_step_imgs
        else:
            img = y
            for i in tqdm(range(len(self.steps)), desc=f'sampling loop time step', total=len(self.steps)):
                img, _ = self.p_sample(x_t=img, y=y, context=context, i=i, clip_denoised=clip_denoised)
            return img

    @torch.no_grad()
    def sample(self, y, target_shape, context=None, condition=None, clip_denoised=True, sample_mid_step=False):

        y_enc = self.encode_condition(y, target_shape)

        return self.p_sample_loop(y_enc, context=context, condition=condition, clip_denoised=clip_denoised, sample_mid_step=sample_mid_step), y_enc
    
