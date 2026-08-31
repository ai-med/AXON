#!/usr/bin/env bash
# Train the AXON-FineDiff ControlNet (stage 2b), conditioned on the
# CoarseDiff outputs referenced by the "bbm_output" entries of the
# datalist. Requires the trained diffusion UNet from stage 2a
# (see configs/environment_controlnet.json).
# Compute nodes have no outbound internet: log to wandb offline and run
# `wandb sync wandb/offline-run-*` from a login node afterwards.
# Override with WANDB_MODE=online, or disable via wandb.enabled in configs/common.yaml.
export WANDB_MODE="${WANDB_MODE:-offline}"

python3 -m scripts.train_controlnet \
    --env_config ./configs/environment_controlnet.json \
    --model_config ./configs/config_train_controlnet.json \
    --model_def ./configs/config_network.json \
    --num_gpus 1 \
    --use_wandb
