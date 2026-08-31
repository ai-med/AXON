#!/usr/bin/env bash
# Generate the CoarseDiff outputs FineDiff (stage 2) is trained on.
#
# Runs inference over ALL cases of the datalist - training, validation and
# test split - and writes <id>_syn_CT.nii.gz to the folder the datalists'
# `bbm_output` entries point at:
#   <data.base_dir>/bbdm_2_views_output/   (data.views: 2 in configs/common.yaml)
#   <data.base_dir>/bbdm_one_view_output/  (data.views: 1)
#
# Existing volumes are skipped, so the script can be restarted after a
# cancelled job; pass --overwrite to regenerate them.
python3 generate_finediff_data.py \
    --config configs/coarsediff.yaml \
    --gpu_ids 0 \
    --resume_model ./results/LIDC_IDRI/coarsediff/checkpoint/best_model.pth \
    "$@"
