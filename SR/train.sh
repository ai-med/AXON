#!/usr/bin/env bash
# Train AXON-SR (stage 3). Shared data settings are read from
# ../configs/common.yaml.
# Compute nodes have no outbound internet: log to wandb offline and run
# `wandb sync wandb/offline-run-*` from a login node afterwards.
# Override with WANDB_MODE=online, or disable via wandb.enabled in configs/common.yaml.
export WANDB_MODE="${WANDB_MODE:-offline}"

python3 train.py --config configs/sr.yaml
