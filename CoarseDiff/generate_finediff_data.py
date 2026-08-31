"""Generate the CoarseDiff outputs that FineDiff (stage 2) is conditioned on.

FineDiff's ControlNet needs a synthesized coarse CT for *every* case of the
datalist, not just for one fold. This script runs CoarseDiff inference over
the training, validation and test split in a single pass and writes the
volumes to the directory the datalists' ``bbm_output`` entries point at:

    <data.base_dir>/bbdm_2_views_output/<id>_syn_CT.nii.gz   (data.views: 2)
    <data.base_dir>/bbdm_one_view_output/<id>_syn_CT.nii.gz  (data.views: 1)

The volumes are stored exactly like ``BaseRunner.test()`` stores them -
128^3, intensities in [0, 1] - which is what the FineDiff dataloader
expects (it maps them back to [-1, 1]).

Cases whose output file already exists are skipped, so an interrupted run
can simply be restarted; pass --overwrite to regenerate everything.

Example:
    python3 generate_finediff_data.py \\
        --config configs/coarsediff.yaml \\
        --gpu_ids 0 \\
        --resume_model ./results/LIDC_IDRI/coarsediff/checkpoint/best_model.pth
"""

import argparse
import os
import sys
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from main import apply_common_config, set_random_seed
from runners.BaseRunner import affine
from runners.utils import prepare_xray_ct_dataloader
from utils import dict2namespace, get_runner

# Output folder names referenced by the ``bbm_output`` entries of the
# datalists, see configs/datalists/ and the data preparation section of the
# README.
OUTPUT_DIR_NAME = {1: "bbdm_one_view_output", 2: "bbdm_2_views_output"}


def parse_args_and_config():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)

    parser.add_argument('-c', '--config', type=str, default='configs/coarsediff.yaml',
                        help='Path to the CoarseDiff config file')
    parser.add_argument('--common_config', type=str, default=None,
                        help='Path to the shared AXON config (default: <repo>/configs/common.yaml)')
    parser.add_argument('-s', '--seed', type=int, default=6666, help='Random seed')
    parser.add_argument('-r', '--result_path', type=str, default='results',
                        help='Directory the runner keeps its logs in (no samples are written there)')

    parser.add_argument('--gpu_ids', type=str, default='0', help='gpu id, -1 for cpu')
    parser.add_argument('--resume_model', type=str, default=None,
                        help='CoarseDiff checkpoint used for the generation')

    parser.add_argument('--output_dir', type=str, default=None,
                        help='Where to write the volumes '
                             '(default: <data.base_dir>/bbdm_2_views_output resp. '
                             '<data.base_dir>/bbdm_one_view_output)')
    parser.add_argument('--splits', type=str, default='train,val,test',
                        help='Comma separated list of splits to generate')
    parser.add_argument('--overwrite', action='store_true',
                        help='Regenerate cases whose output file already exists')

    args = parser.parse_args()

    with open(args.config, 'r') as f:
        dict_config = yaml.load(f, Loader=yaml.FullLoader)

    namespace_config = dict2namespace(dict_config)
    namespace_config.args = args

    # The runner expects these flags; this script only runs inference.
    args.train = False
    args.sample_at_start = False
    args.save_top = False
    args.save_best_val = False

    apply_common_config(namespace_config, args.common_config)

    # Pure inference job: no experiment tracking.
    namespace_config.wandb.use_wandb = False
    namespace_config.tensorboard.use_tensorboard = False

    if args.resume_model is not None:
        namespace_config.model.model_load_path = args.resume_model

    return namespace_config


def resolve_output_dir(config):
    args = config.args
    if args.output_dir is not None:
        return args.output_dir
    dc = config.data.dataset_config
    return os.path.join(dc.data_base_dir, OUTPUT_DIR_NAME[dc.views])


def build_loaders(config):
    dc = config.data.dataset_config
    return prepare_xray_ct_dataloader(
        json_data_list=dc.json_data_list,
        data_base_dir=dc.data_base_dir,
        batch_size=1,
        fold=dc.fold,
        cache_rate=dc.cache_rate,
        rank=dc.rank,
        world_size=dc.world_size,
        shuffle=False,
        num_train_samples=dc.num_train_samples,
        ct_size=dc.ct_size,
        hu_range=(getattr(dc, 'hu_min', -100), getattr(dc, 'hu_max', 900)),
        x_ray_size=(getattr(dc, 'xray_size', 1024),) * 2,
        views=getattr(dc, 'views', 2),
        sr_size=getattr(dc, 'sr_size', None),
        num_validation_samples=dc.num_validation_samples,
        num_test_samples=dc.num_test_samples,
        include_body_region=dc.include_body_region,
    )


@torch.no_grad()
def generate_split(runner, loader, split, output_dir, to_normal, overwrite):
    """Run CoarseDiff over one split and write <id>_syn_CT.nii.gz per case."""
    written, skipped = 0, 0
    total = len(loader)

    for idx, data in enumerate(loader):
        scan_ids = data["id"]

        out_paths = [os.path.join(output_dir, f'{scan_id}_syn_CT.nii.gz') for scan_id in scan_ids]
        if not overwrite and all(os.path.exists(p) for p in out_paths):
            skipped += len(out_paths)
            print(f'[{split} {idx + 1}/{total}] {", ".join(map(str, scan_ids))}: exists, skipped',
                  flush=True)
            continue

        start = time.time()
        _, fake_output, _ = runner.test_batch(data)

        if to_normal:
            fake_output = fake_output * 0.5 + 0.5

        fake_output = fake_output.cpu().numpy()

        for batch_idx, out_path in enumerate(out_paths):
            volume = nib.Nifti1Image(fake_output[batch_idx].squeeze().astype(np.float32),
                                     affine=affine)
            volume.to_filename(out_path)
            written += 1

        print(f'[{split} {idx + 1}/{total}] {", ".join(map(str, scan_ids))}: '
              f'saved in {time.time() - start:.1f}s', flush=True)

    return written, skipped


def main():
    config = parse_args_and_config()
    args = config.args

    if args.gpu_ids == "-1":
        config.training.use_DDP = False
        config.training.device = [torch.device("cpu")]
    else:
        gpu_list = args.gpu_ids.split(",")
        if len(gpu_list) > 1:
            raise NotImplementedError("Generation runs on a single device; pass one gpu id.")
        config.training.use_DDP = False
        config.training.device = [torch.device(f"cuda:{gpu_list[0]}")]

    set_random_seed(args.seed)

    output_dir = resolve_output_dir(config)
    os.makedirs(output_dir, exist_ok=True)
    print(f'Writing CoarseDiff outputs to {output_dir}')

    train_loader, val_loader, test_loader = build_loaders(config)
    loaders = {'train': train_loader, 'val': val_loader, 'test': test_loader}

    requested = [s.strip() for s in args.splits.split(',') if s.strip()]
    unknown = [s for s in requested if s not in loaders]
    if unknown:
        raise ValueError(f'Unknown split(s) {unknown}; choose from {list(loaders)}')

    print('Cases per split: ' + ', '.join(f'{s}={len(loaders[s])}' for s in requested))

    runner = get_runner(config.runner, config)

    to_normal = config.data.dataset_config.to_normal
    total_written, total_skipped = 0, 0
    for split in requested:
        written, skipped = generate_split(runner, loaders[split], split, output_dir,
                                          to_normal, args.overwrite)
        print(f'--- {split}: {written} written, {skipped} skipped ---', flush=True)
        total_written += written
        total_skipped += skipped

    print(f'Done: {total_written} volumes written, {total_skipped} skipped, '
          f'{len(os.listdir(output_dir))} files in {output_dir}')


if __name__ == "__main__":
    main()
