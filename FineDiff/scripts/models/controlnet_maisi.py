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

from collections.abc import Sequence

import torch

from scripts.models.controlnet import ControlNet

from monai.networks.nets.diffusion_model_unet import get_timestep_embedding

import torch.nn as nn
import torch.nn.functional as F



def weights_init(m):
    classname = m.__class__.__name__
    if classname.find('Conv2d') != -1:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif classname.find('Linear') != -1:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif classname.find('Parameter') != -1:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif classname.find('BatchNorm') != -1:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0)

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

class ControlNetMaisi(ControlNet):
    """
    Control network for diffusion models based on Zhang and Agrawala "Adding Conditional Control to Text-to-Image
    Diffusion Models" (https://arxiv.org/abs/2302.05543)

    Args:
        spatial_dims: number of spatial dimensions.
        in_channels: number of input channels.
        num_res_blocks: number of residual blocks (see ResnetBlock) per level.
        num_channels: tuple of block output channels.
        attention_levels: list of levels to add attention.
        norm_num_groups: number of groups for the normalization.
        norm_eps: epsilon for the normalization.
        resblock_updown: if True use residual blocks for up/downsampling.
        num_head_channels: number of channels in each attention head.
        with_conditioning: if True add spatial transformers to perform conditioning.
        transformer_num_layers: number of layers of Transformer blocks to use.
        cross_attention_dim: number of context dimensions to use.
        num_class_embeds: if specified (as an int), then this model will be class-conditional with `num_class_embeds`
            classes.
        upcast_attention: if True, upcast attention operations to full precision.
        conditioning_embedding_in_channels: number of input channels for the conditioning embedding.
        conditioning_embedding_num_channels: number of channels for the blocks in the conditioning embedding.
        use_checkpointing: if True, use activation checkpointing to save memory.
        include_fc: whether to include the final linear layer. Default to False.
        use_combined_linear: whether to use a single linear layer for qkv projection, default to False.
        use_flash_attention: if True, use flash attention for a memory efficient attention mechanism.
    """

    def __init__(
        self,
        spatial_dims: int,
        in_channels: int,
        num_res_blocks: Sequence[int] | int = (2, 2, 2, 2),
        num_channels: Sequence[int] = (32, 64, 64, 64),
        attention_levels: Sequence[bool] = (False, False, True, True),
        norm_num_groups: int = 32,
        norm_eps: float = 1e-6,
        resblock_updown: bool = False,
        num_head_channels: int | Sequence[int] = 8,
        with_conditioning: bool = False,
        transformer_num_layers: int = 1,
        cross_attention_dim: int | None = None,
        num_class_embeds: int | None = None,
        upcast_attention: bool = False,
        conditioning_embedding_in_channels: int = 1,
        conditioning_embedding_num_channels: Sequence[int] = (16, 32, 96, 256),
        use_checkpointing: bool = True,
        include_fc: bool = False,
        use_combined_linear: bool = False,
        use_flash_attention: bool = False,
        use_cond_embedding: bool = True,
        use_clipping: bool = False,
        use_resnet_encoder: bool = False,
    ) -> None:
        super().__init__(
            spatial_dims,
            in_channels,
            num_res_blocks,
            num_channels,
            attention_levels,
            norm_num_groups,
            norm_eps,
            resblock_updown,
            num_head_channels,
            with_conditioning,
            transformer_num_layers,
            cross_attention_dim,
            num_class_embeds,
            upcast_attention,
            conditioning_embedding_in_channels,
            conditioning_embedding_num_channels,
            include_fc,
            use_combined_linear,
            use_flash_attention,
            use_cond_embedding
        )
        self.use_checkpointing = use_checkpointing
        self.use_clipping = use_clipping
        self.use_resnet_encoder = use_resnet_encoder

        if use_resnet_encoder:
            
            self.condition_encoder = FlexibleXRayEncoder(target_d=128)

            self.fuse3d = FusionBlock()
            
            self.condition_encoder.apply(weights_init)
            self.fuse3d.apply(weights_init)


    def forward(
        self,
        x: torch.Tensor,
        timesteps: torch.Tensor,
        controlnet_cond: torch.Tensor,
        conditioning_scale: float = 1.0,
        context: torch.Tensor | None = None,
        class_labels: torch.Tensor | None = None,
    ) -> tuple[list[torch.Tensor], torch.Tensor]:
        emb = self._prepare_time_and_class_embedding(x, timesteps, class_labels)
        h = self._apply_initial_convolution(x)

        if self.use_resnet_encoder:
            
            with torch.cuda.amp.autocast(enabled=False):
                controlnet_cond_front = self.condition_encoder(controlnet_cond[0, 0].unsqueeze(0).unsqueeze(0), x.shape[-3:])
                controlnet_cond_side = self.condition_encoder(controlnet_cond[0, 1].unsqueeze(0).unsqueeze(0), x.shape[-3:])

                controlnet_cond = torch.cat((controlnet_cond_front, controlnet_cond_side), dim=1) 

                controlnet_cond = self.fuse3d(controlnet_cond)  # Conv3D block

                if torch.isnan(controlnet_cond_front).any():
                    print("NaN in condition encoder output controlnet_cond_front")
                    print("Input range:", controlnet_cond_front.min(), controlnet_cond_front.max())
                
                if torch.isnan(controlnet_cond_side).any():
                    print("NaN in condition encoder output controlnet_cond_side")
                    print("Input range:", controlnet_cond_side.min(), controlnet_cond_side.max())
                
                if torch.isnan(controlnet_cond).any():
                    print("NaN in condition encoder output controlnet_cond")
                    print("Input range:", controlnet_cond.min(), controlnet_cond.max())

        if self.use_cond_embedding:
            if self.use_checkpointing:
                controlnet_cond = torch.utils.checkpoint.checkpoint(
                    self.controlnet_cond_embedding, controlnet_cond, use_reentrant=False
                )
            else:
                controlnet_cond = self.controlnet_cond_embedding(controlnet_cond)
        else: 
            controlnet_cond = controlnet_cond.repeat(1, 64, 1, 1, 1)


        
        h += controlnet_cond
        down_block_res_samples, h = self._apply_down_blocks(emb, context, h)
        h = self._apply_mid_block(emb, context, h)
        down_block_res_samples, mid_block_res_sample = self._apply_controlnet_blocks(h, down_block_res_samples)
        # scaling
        down_block_res_samples = [h * conditioning_scale for h in down_block_res_samples]
        mid_block_res_sample *= conditioning_scale

        return down_block_res_samples, mid_block_res_sample

    def _prepare_time_and_class_embedding(self, x, timesteps, class_labels):
        # 1. time
        t_emb = get_timestep_embedding(timesteps, self.block_out_channels[0])

        # timesteps does not contain any weights and will always return f32 tensors
        # but time_embedding might actually be running in fp16. so we need to cast here.
        # there might be better ways to encapsulate this.
        t_emb = t_emb.to(dtype=x.dtype)
        emb = self.time_embed(t_emb)

        # 2. class
        if self.num_class_embeds is not None:
            if class_labels is None:
                raise ValueError("class_labels should be provided when num_class_embeds > 0")
            class_emb = self.class_embedding(class_labels)
            class_emb = class_emb.to(dtype=x.dtype)
            emb = emb + class_emb

        return emb

    def _apply_initial_convolution(self, x):
        # 3. initial convolution
        h = self.conv_in(x)
        return h

    def _apply_down_blocks(self, emb, context, h):
        # 4. down
        if context is not None and self.with_conditioning is False:
            raise ValueError("model should have with_conditioning = True if context is provided")
        down_block_res_samples: list[torch.Tensor] = [h]
        for downsample_block in self.down_blocks:
            h, res_samples = downsample_block(hidden_states=h, temb=emb, context=context)
            for residual in res_samples:
                down_block_res_samples.append(residual)

        return down_block_res_samples, h

    def _apply_mid_block(self, emb, context, h):
        # 5. mid
        h = self.middle_block(hidden_states=h, temb=emb, context=context)
        return h

    def _apply_controlnet_blocks(self, h, down_block_res_samples):
        # 6. Control net blocks
        controlnet_down_block_res_samples = []
        for down_block_res_sample, controlnet_block in zip(down_block_res_samples, self.controlnet_down_blocks):
            down_block_res_sample = controlnet_block(down_block_res_sample)
            controlnet_down_block_res_samples.append(down_block_res_sample)

        mid_block_res_sample = self.controlnet_mid_block(h)

        return controlnet_down_block_res_samples, mid_block_res_sample