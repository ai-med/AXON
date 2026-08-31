#!/usr/bin/env bash
# Train the AXON-FineDiff diffusion UNet (stage 2a).
# Shared data settings are read from ../configs/common.yaml.
# Compute nodes have no outbound internet: log to wandb offline and run
# `wandb sync wandb/offline-run-*` from a login node afterwards.
# Override with WANDB_MODE=online, or disable via wandb.enabled in configs/common.yaml.
export WANDB_MODE="${WANDB_MODE:-offline}"

python3 -m scripts.train_diff_unet \
    --env_config ./configs/environment_diff_unet.json \
    --model_config ./configs/config_train_diff_unet.json \
    --model_def ./configs/config_network.json \
    --num_gpus 1 \
    --use_wandb
