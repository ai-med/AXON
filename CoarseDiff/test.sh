#!/usr/bin/env bash
# Run AXON-CoarseDiff inference on the test fold. This also writes the
# synthesized coarse CT volumes (needed to train FineDiff) to the results
# folder.
python3 main.py \
    --config configs/coarsediff.yaml \
    --gpu_ids 0 \
    --resume_model ./results/LIDC_IDRI/coarsediff/checkpoint/best_model.pth \
    --resume_optim ./results/LIDC_IDRI/coarsediff/checkpoint/best_optim_sche.pth
