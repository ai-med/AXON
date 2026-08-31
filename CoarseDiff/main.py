import argparse
import os
import sys
import yaml
import copy
import torch
import random
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.config import (load_common_config, hu_range, wandb_project, views,
                           datalist_path, wandb_enabled, tensorboard_enabled)

from utils import dict2namespace, get_runner, namespace2dict
import torch.multiprocessing as mp
import torch.distributed as dist


def apply_common_config(namespace_config, common_config_path=None):
    """Apply the shared AXON configuration on top of a CoarseDiff stage config.

    Overrides dataset location, datalist, resolution, HU clipping and the
    logging switches with the values of configs/common.yaml, so that they
    only ever have to be maintained in one place.

    Args:
        namespace_config: stage config as returned by ``dict2namespace``.
        common_config_path: optional path to an alternative shared config.

    Returns:
        The loaded shared config as a dict.
    """
    common = load_common_config(common_config_path)
    dc = namespace_config.data.dataset_config
    dc.views = views(common)
    dc.json_data_list = datalist_path(common)
    dc.data_base_dir = common["data"]["base_dir"]
    dc.fold = common["data"]["fold"]
    volume = common["resolution"]["volume"]
    dc.input_size = volume
    dc.depth_size = volume
    dc.ct_size = (volume, volume, volume)
    dc.xray_size = common["resolution"]["xray"]
    dc.hu_min, dc.hu_max = hu_range(common)
    namespace_config.model.BB.params.target_depth = volume
    namespace_config.model.views = dc.views
    namespace_config.wandb.use_wandb = (
        wandb_enabled(common) and namespace_config.wandb.use_wandb
    )
    if getattr(namespace_config.wandb, "project", None) is None:
        namespace_config.wandb.project = wandb_project(common, "CoarseDiff")
    if not hasattr(namespace_config, "tensorboard"):
        namespace_config.tensorboard = argparse.Namespace(use_tensorboard=True)
    namespace_config.tensorboard.use_tensorboard = (
        tensorboard_enabled(common)
        and getattr(namespace_config.tensorboard, "use_tensorboard", True)
    )
    return common


def parse_args_and_config():
    parser = argparse.ArgumentParser(description=globals()['__doc__'])

    parser.add_argument('-c', '--config', type=str, default='configs/coarsediff.yaml', help='Path to the config file')
    parser.add_argument('--common_config', type=str, default=None,
                        help='Path to the shared AXON config (default: <repo>/configs/common.yaml)')
    parser.add_argument('-s', '--seed', type=int, default=6666, help='Random seed')
    parser.add_argument('-r', '--result_path', type=str, default='results', help="The directory to save results")

    parser.add_argument('-t', '--train', action='store_true', default=False, help='train the model')
    parser.add_argument('--sample_to_eval', action='store_true', default=False, help='sample for evaluation')
    parser.add_argument('--sample_at_start', action='store_true', default=False, help='sample at start(for debug)')
    parser.add_argument('--save_top', action='store_true', default=False, help="save top loss checkpoint")
    parser.add_argument('--save_best_val', action='store_true', default=False, help="save checkpoint with best performance on val")

    parser.add_argument('--gpu_ids', type=str, default='0', help='gpu ids, 0,1,2,3 cpu=-1')
    parser.add_argument('--port', type=str, default='12355', help='DDP master port')

    parser.add_argument('--resume_model', type=str, default=None, help='model checkpoint')
    parser.add_argument('--resume_optim', type=str, default=None, help='optimizer checkpoint')

    parser.add_argument('--max_epoch', type=int, default=None, help='optimizer checkpoint')
    parser.add_argument('--max_steps', type=int, default=None, help='optimizer checkpoint')

    args = parser.parse_args()

    with open(args.config, 'r') as f:
        dict_config = yaml.load(f, Loader=yaml.FullLoader)

    namespace_config = dict2namespace(dict_config)
    namespace_config.args = args

    # Apply the shared AXON configuration (dataset location, resolution,
    # HU clipping, wandb) on top of the stage config.
    apply_common_config(namespace_config, args.common_config)

    if args.resume_model is not None:
        namespace_config.model.model_load_path = args.resume_model
    if args.resume_optim is not None:
        namespace_config.model.optim_sche_load_path = args.resume_optim
    if args.max_epoch is not None:
        namespace_config.training.n_epochs = args.max_epoch
    if args.max_steps is not None:
        namespace_config.training.n_steps = args.max_steps

    dict_config = namespace2dict(namespace_config)

    return namespace_config, dict_config


def set_random_seed(SEED=6666):
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.enabled = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def DDP_run_fn(rank, world_size, config):
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = config.args.port
    dist.init_process_group(backend='nccl', rank=rank, world_size=world_size)

    set_random_seed(config.args.seed)

    local_rank = dist.get_rank()
    torch.cuda.set_device(local_rank)
    config.training.device = [torch.device("cuda:%d" % local_rank)]
    print('using device:', config.training.device)
    config.training.local_rank = local_rank
    runner = get_runner(config.runner, config)
    if config.args.train:
        runner.train()
    else:
        with torch.no_grad():
            runner.test()
    return


def CPU_singleGPU_launcher(config):
    set_random_seed(config.args.seed)
    runner = get_runner(config.runner, config)
    if config.args.train:
        runner.train()
    else:
        with torch.no_grad():
            runner.test()
    return


def DDP_launcher(world_size, run_fn, config):
    mp.spawn(run_fn,
             args=(world_size, copy.deepcopy(config)),
             nprocs=world_size,
             join=True)


def main():
    nconfig, dconfig = parse_args_and_config()
    args = nconfig.args

    gpu_ids = args.gpu_ids
    if gpu_ids == "-1": # Use CPU
        nconfig.training.use_DDP = False
        nconfig.training.device = [torch.device("cpu")]
        CPU_singleGPU_launcher(nconfig)
    else:
        gpu_list = gpu_ids.split(",")
        if len(gpu_list) > 1:
            os.environ['CUDA_VISIBLE_DEVICES'] = gpu_ids
            nconfig.training.use_DDP = True
            DDP_launcher(world_size=len(gpu_list), run_fn=DDP_run_fn, config=nconfig)
        else:
            nconfig.training.use_DDP = False
            nconfig.training.device = [torch.device(f"cuda:{gpu_list[0]}")]
            CPU_singleGPU_launcher(nconfig)
    return


if __name__ == "__main__":
    main()