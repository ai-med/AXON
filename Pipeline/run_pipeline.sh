#!/usr/bin/env bash
# Run the full AXON generation pipeline:
#   X-ray(s) -> CoarseDiff -> FineDiff -> SR
# on the test fold. The number of conditioning views (1 or 2) is set via
# data.views in ../configs/common.yaml; the checkpoints below must have
# been trained with the same view setting.
#
# Expected checkpoints (see README for how to obtain them):
#   ./checkpoints/coarsediff.pth          - trained CoarseDiff model (stage 1)
#   ./checkpoints/finediff_diff_unet.pt   - trained FineDiff diffusion UNet (stage 2a)
#   ./checkpoints/finediff_controlnet.pt  - trained FineDiff ControlNet (stage 2b)
#   ./checkpoints/sr.pt                   - trained SR model (stage 3)
python3 main.py \
    --config_bbm configs/pipeline.yaml \
    --gpu_id 0 \
    --resume_model_bbm ./checkpoints/coarsediff.pth \
    --finediff_network_config configs/config_network.json \
    --finediff_train_config configs/config_train.json \
    --finediff_unet_ckpt ./checkpoints/finediff_diff_unet.pt \
    --finediff_controlnet_ckpt ./checkpoints/finediff_controlnet.pt \
    --finediff_sampling_steps 100 \
    --sr_config configs/sr.yaml \
    --sr_ckpt ./checkpoints/sr.pt \
    --log_metrics ./results/pipeline_metrics.txt \
    --save_nifti \
    --result_path ./results
