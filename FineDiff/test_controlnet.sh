#!/usr/bin/env bash
# Evaluate the trained AXON-FineDiff ControlNet on the test fold.
python3 -m scripts.infer_controlnet \
    --env_config ./configs/environment_controlnet.json \
    --model_config ./configs/config_train_controlnet.json \
    --model_def ./configs/config_network.json \
    --test_ckpt_filepath ./models/finediff_controlnet_best.pt \
    --output_dir ./test_results \
    --save_outputs
