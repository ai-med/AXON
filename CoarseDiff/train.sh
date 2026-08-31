#!/usr/bin/env bash
# Train AXON-CoarseDiff (stage 1).
# Shared data settings are read from ../configs/common.yaml.
# Compute nodes have no outbound internet: log to wandb offline and run
# `wandb sync wandb/offline-run-*` from a login node afterwards.
# Override with WANDB_MODE=online, or disable via wandb.enabled in configs/common.yaml.
export WANDB_MODE="${WANDB_MODE:-offline}"

python3 main.py \
    --config configs/coarsediff.yaml \
    --gpu_ids 0 \
    --train \
    --sample_at_start \
    --save_best_val
