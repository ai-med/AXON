# Copyright (c) MONAI Consortium
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import copy
import json
import logging
import math
import os
from argparse import Namespace
from datetime import timedelta
from typing import Any, Sequence
from torch.utils.data.sampler import (
    Sampler
)
import numpy as np
import skimage
import torch
from monai.data import CacheDataset, DataLoader, partition_dataset, pad_list_data_collate
import torch.distributed as dist
from monai.bundle import ConfigParser
from monai.config import DtypeLike, NdarrayOrTensor
from monai.data import CacheDataset, DataLoader, partition_dataset
from monai.transforms import Compose, EnsureTyped, EnsureChannelFirstd, Lambdad, LoadImaged, Orientationd, ScaleIntensityRanged, Resized, Rotate90d, NormalizeIntensityd, ThresholdIntensityd, ScaleIntensityd, Flipd, Spacingd, CopyItemsd
from monai.transforms.utils_morphological_ops import dilate, erode
from monai.utils import TransformBackends, convert_data_type, convert_to_dst_type, get_equivalent_dtype
from scipy import stats
from torch import Tensor
from .custom_loader import LoadTiffImaged, ResizeCustomd, LoadPyTorchTensord, NormalizeCustomd

from torch.utils.data.distributed import DistributedSampler

def remap_labels(mask, label_dict_remap_json):
    """
    Remap labels in the mask according to the provided label dictionary.

    This function reads a JSON file containing label mapping information and applies
    the mapping to the input mask.

    Args:
        mask (Tensor): The input mask tensor to be remapped.
        label_dict_remap_json (str): Path to the JSON file containing the label mapping dictionary.

    Returns:
        Tensor: The remapped mask tensor.
    """
    with open(label_dict_remap_json, "r") as f:
        mapping_dict = json.load(f)
    mapper = MapLabelValue(
        orig_labels=[pair[0] for pair in mapping_dict.values()],
        target_labels=[pair[1] for pair in mapping_dict.values()],
        dtype=torch.uint8,
    )
    return mapper(mask[0, ...])[None, ...].to(mask.device)


def get_index_arr(img):
    """
    Generate an index array for the given image.

    This function creates a 3D array of indices corresponding to the dimensions of the input image.

    Args:
        img (ndarray): The input image array.

    Returns:
        ndarray: A 3D array containing the indices for each dimension of the input image.
    """
    return np.moveaxis(
        np.moveaxis(
            np.stack(np.meshgrid(np.arange(img.shape[0]), np.arange(img.shape[1]), np.arange(img.shape[2]))), 0, 3
        ),
        0,
        1,
    )


def supress_non_largest_components(img, target_label, default_val=0):
    """
    Suppress all components except the largest one(s) for specified target labels.

    This function identifies the largest component(s) for each target label and
    suppresses all other smaller components.

    Args:
        img (ndarray): The input image array.
        target_label (list): List of label values to process.
        default_val (int, optional): Value to assign to suppressed voxels. Defaults to 0.

    Returns:
        tuple: A tuple containing:
            - ndarray: Modified image with non-largest components suppressed.
            - int: Number of voxels that were changed.
    """
    index_arr = get_index_arr(img)
    img_mod = copy.deepcopy(img)
    new_background = np.zeros(img.shape, dtype=np.bool_)
    for label in target_label:
        label_cc = skimage.measure.label(img == label, connectivity=3)
        uv, uc = np.unique(label_cc, return_counts=True)
        dominant_vals = uv[np.argsort(uc)[::-1][:2]]
        if len(dominant_vals) >= 2:  # Case: no predictions
            new_background = np.logical_or(
                new_background,
                np.logical_not(np.logical_or(label_cc == dominant_vals[0], label_cc == dominant_vals[1])),
            )

    for voxel in index_arr[new_background]:
        img_mod[tuple(voxel)] = default_val
    diff = np.sum((img - img_mod) > 0)

    return img_mod, diff


def erode_one_img(mask_t: Tensor, filter_size: int | Sequence[int] = 3, pad_value: float = 1.0) -> Tensor:
    """
    Erode 2D/3D binary mask with data type as torch tensor.

    Args:
        mask_t: input 2D/3D binary mask, [M,N] or [M,N,P] torch tensor.
        filter_size: erosion filter size, has to be odd numbers, default to be 3.
        pad_value: the filled value for padding. We need to pad the input before filtering
                   to keep the output with the same size as input. Usually use default value
                   and not changed.

    Return:
        Tensor: eroded mask, same shape as input.
    """
    return (
        erode(
            mask_t.float()
            .unsqueeze(0)
            .unsqueeze(
                0,
            ),
            filter_size,
            pad_value=pad_value,
        )
        .squeeze(0)
        .squeeze(0)
    )


def dilate_one_img(mask_t: Tensor, filter_size: int | Sequence[int] = 3, pad_value: float = 0.0) -> Tensor:
    """
    Dilate 2D/3D binary mask with data type as torch tensor.

    Args:
        mask_t: input 2D/3D binary mask, [M,N] or [M,N,P] torch tensor.
        filter_size: dilation filter size, has to be odd numbers, default to be 3.
        pad_value: the filled value for padding. We need to pad the input before filtering
                   to keep the output with the same size as input. Usually use default value
                   and not changed.

    Return:
        Tensor: dilated mask, same shape as input.
    """
    return (
        dilate(
            mask_t.float()
            .unsqueeze(0)
            .unsqueeze(
                0,
            ),
            filter_size,
            pad_value=pad_value,
        )
        .squeeze(0)
        .squeeze(0)
    )


def binarize_labels(x: Tensor, bits: int = 8) -> Tensor:
    """
    Convert input tensor to binary representation.

    This function takes an input tensor and converts it to a binary representation
    using the specified number of bits.

    Args:
        x (Tensor): Input tensor with shape (B, 1, H, W, D).
        bits (int, optional): Number of bits to use for binary representation. Defaults to 8.

    Returns:
        Tensor: Binary representation of the input tensor with shape (B, bits, H, W, D).
    """
    mask = 2 ** torch.arange(bits).to(x.device, x.dtype)
    return x.unsqueeze(-1).bitwise_and(mask).ne(0).byte().squeeze(1).permute(0, 4, 1, 2, 3)


def setup_ddp(rank: int, world_size: int) -> torch.device:
    """
    Initialize the distributed process group.

    Args:
        rank (int): rank of the current process.
        world_size (int): number of processes participating in the job.

     Returns:
        torch.device: device of the current process.
    """
    dist.init_process_group(
        backend="nccl", init_method="env://", timeout=timedelta(seconds=36000), rank=rank, world_size=world_size
    )
    dist.barrier()
    device = torch.device(f"cuda:{rank}")
    return device


def define_instance(args: Namespace, instance_def_key: str) -> Any:
    """
    Define and instantiate an object based on the provided arguments and instance definition key.

    This function uses a ConfigParser to parse the arguments and instantiate an object
    defined by the instance_def_key.

    Args:
        args: An object containing the arguments to be parsed.
        instance_def_key (str): The key used to retrieve the instance definition from the parsed content.

    Returns:
        The instantiated object as defined by the instance_def_key in the parsed configuration.
    """
    parser = ConfigParser(vars(args))
    parser.parse(True)
    return parser.get_parsed_content(instance_def_key, instantiate=True)


def add_data_dir2path(list_files: list, data_dir: str, fold: int = None, test_fold: int = 2) -> tuple[list, list]:
    """
    Read a list of data dictionary.

    Args:
        list_files (list): input data to load and transform to generate dataset for model.
        data_dir (str): directory of files.
        fold (int, optional): fold index for cross validation. Defaults to None.

    Returns:
        tuple[list, list]: A tuple of two arrays (training, validation).
    """
    new_list_files = copy.deepcopy(list_files)
    if fold is not None:
        new_list_files_train = []
        new_list_files_val = []
        new_list_files_test = []
    for d in new_list_files:
        d["image"] = os.path.join(data_dir, d["image"])

        if "bbm_output" in d:
            d["bbm_output"] = os.path.join(data_dir, d["bbm_output"])

        if "label" in d:
            d["label"] = os.path.join(data_dir, d["label"])

        
        if "label_side" in d:
            d["label_side"] = os.path.join(data_dir, d["label_side"])

        if "label_front" in d:
            d["label_front"] = os.path.join(data_dir, d["label_front"])

        if fold is not None:
            if d["fold"] == fold:
                new_list_files_val.append(copy.deepcopy(d))
            elif d["fold"] == test_fold:
                new_list_files_test.append(copy.deepcopy(d))
            else:
                new_list_files_train.append(copy.deepcopy(d))

    if fold is not None:
        return new_list_files_train, new_list_files_val, new_list_files_test
    else:
        return new_list_files, []


def check_body_region_disabled(include_body_region):
    """AXON trains MAISI without body-region conditioning.

    ``include_body_region`` is fixed to False in configs/config_network.json,
    so the datalists carry no ``top_region_index`` / ``bottom_region_index``
    and the dataloaders no longer prepare those tensors. Fail loudly rather
    than silently feeding the UNet unscaled values.
    """
    if include_body_region:
        raise ValueError(
            "include_body_region=True is not supported by AXON: the datalists "
            "carry no top_region_index/bottom_region_index and the dataloaders "
            "do not build them. Set include_body_region to false in "
            "FineDiff/configs/config_network.json, or re-add those keys to the "
            "datalist and restore the corresponding transforms in this file."
        )


def prepare_ct_dataloader(
    json_data_list: list | str,
    data_base_dir: list | str,
    batch_size: int = 1,
    fold: int = 0,
    cache_rate: float = 0.0,
    rank: int = 0,
    world_size: int = 1,
    ct_size: tuple = None,
    hu_range: tuple = (-100, 900),
) -> tuple[DataLoader, DataLoader]:
    """
    Prepare dataloaders for training and validation.

    Args:
        json_data_list (list | str): the name of JSON files listing the data.
        data_base_dir (list | str): directory of files.
        batch_size (int, optional): how many samples per batch to load. Defaults to 1.
        fold (int, optional): fold index for cross validation. Defaults to 0.
        cache_rate (float, optional): percentage of cached data in total. Defaults to 0.0.
        rank (int, optional): rank of the current process. Defaults to 0.
        world_size (int, optional): number of processes participating in the job. Defaults to 1.
        ct_size (tuple, optional): target CT size for resizing.

    Returns:
        tuple[DataLoader, DataLoader]: A tuple of two dataloaders (training, validation).
    """
    use_ddp = world_size > 1
    
    # Load data lists
    if isinstance(json_data_list, list):
        assert isinstance(data_base_dir, list)
        list_train = []
        list_valid = []
        list_test = []
        for data_list, data_root in zip(json_data_list, data_base_dir):
            with open(data_list, "r") as f:
                json_data = json.load(f)["training"]
            train, val, test = add_data_dir2path(json_data, data_root, fold)
            list_train += train
            list_valid += val
            list_test += test
    else:
        with open(json_data_list, "r") as f:
            json_data = json.load(f)["training"]
        list_train, list_valid, list_test = add_data_dir2path(json_data, data_base_dir, fold)

    # Define transforms
    common_transform = [
        LoadTiffImaged(keys=["image"], image_only=True, ensure_channel_first=True),
        Orientationd(keys=["image"], axcodes="RAS"),
        Spacingd(
            keys=["image"],
            pixdim=(1.0, 1.0, 1.0),
            mode=("trilinear"),
            align_corners=False,
        ),
        EnsureTyped(keys=["image"], dtype=torch.float32, track_meta=False),
        ResizeCustomd(dimension_key="dim", shape=ct_size, keys=["image"], mode="trilinear"),
        ThresholdIntensityd(keys=["image"], threshold=hu_range[0], above=True, cval=hu_range[0]),
        ThresholdIntensityd(keys=["image"], threshold=hu_range[1], above=False, cval=hu_range[1]),
        NormalizeCustomd(keys=["image"], target_min=-1, target_max=1),
        # Volumes are resampled to 1 mm isotropic above, so spacing is a
        # constant; the datalist value is intentionally discarded.
        Lambdad(
            keys="spacing",
            func=lambda _: torch.tensor([1.0, 1.0, 1.0], dtype=torch.float32),
            allow_missing_keys=True,
        ),
        Lambdad(keys="spacing", func=lambda x: torch.FloatTensor(x)),
        Lambdad(
            keys=["spacing"], 
            func=lambda x: x * 1e2, 
            allow_missing_keys=True
        ),
    ]
    
    train_transforms = Compose(common_transform)
    val_transforms = Compose(common_transform)

    # ===== TRAINING DATALOADER =====
    # Create dataset with FULL data (don't partition manually)
    train_ds = CacheDataset(
        data=list_train,  # Use full training list
        transform=train_transforms, 
        cache_rate=cache_rate, 
        num_workers=4
    )
    
    # Create sampler
    if use_ddp:
        train_sampler = DistributedSampler(
            train_ds,  # Now train_ds exists!
            num_replicas=world_size,
            rank=rank,
            shuffle=True,
            drop_last=True  # Equivalent to even_divisible=True
        )
    else:
        train_sampler = None
    
    # Create dataloader
    train_loader = DataLoader(
        train_ds, 
        batch_size=batch_size, 
        sampler=train_sampler,
        shuffle=(train_sampler is None),  # Only shuffle if not using sampler
        num_workers=4, 
        pin_memory=True
    )

    # ===== VALIDATION DATALOADER =====
    # Create dataset with FULL data (don't partition manually)
    val_ds = CacheDataset(
        data=list_valid,  # Use full validation list
        transform=val_transforms,
        cache_rate=cache_rate,
        num_workers=4,
    )
    
    # Create sampler
    if use_ddp:
        val_sampler = DistributedSampler(
            val_ds,  # Now val_ds exists!
            num_replicas=world_size,
            rank=rank,
            shuffle=False,  # Don't shuffle validation
            drop_last=False
        )
    else:
        val_sampler = None
    
    # Create dataloader
    val_loader = DataLoader(
        val_ds, 
        batch_size=1, 
        sampler=val_sampler,
        shuffle=False, 
        num_workers=1, 
        pin_memory=False
    )

    return train_loader, val_loader


def prepare_controlnet_dataloader(
    json_data_list: list | str,
    data_base_dir: list | str,
    batch_size: int = 1,
    fold: int = 0,
    cache_rate: float = 0.0,
    rank: int = 0,
    world_size: int = 1,
    ct_size:tuple = None,
    hu_range: tuple = (-100, 900),
) -> tuple[DataLoader, DataLoader]:
    """
    Prepare dataloaders for training and validation.

    Args:
        json_data_list (list | str): the name of JSON files listing the data.
        data_base_dir (list | str): directory of files.
        batch_size (int, optional): how many samples per batch to load . Defaults to 1.
        fold (int, optional): fold index for cross validation. Defaults to 0.
        cache_rate (float, optional): percentage of cached data in total. Defaults to 0.0.
        rank (int, optional): rank of the current process. Defaults to 0.
        world_size (int, optional): number of processes participating in the job. Defaults to 1.

    Returns:
        tuple[DataLoader, DataLoader]:  A tuple of two dataloaders (training, validation).
    """
    use_ddp = world_size > 1
    if isinstance(json_data_list, list):
        assert isinstance(data_base_dir, list)
        list_train = []
        list_valid = []
        list_test = []
        for data_list, data_root in zip(json_data_list, data_base_dir):
            with open(data_list, "r") as f:
                json_data = json.load(f)["training"]
            train, val, test = add_data_dir2path(json_data, data_root, fold)
            list_train += train
            list_valid += val
            list_test += test
    else:
        with open(json_data_list, "r") as f:
            json_data = json.load(f)["training"]
        list_train, list_valid, list_test = add_data_dir2path(json_data, data_base_dir, fold)

    common_transform = [
        LoadTiffImaged(keys=["image", "bbm_output"], image_only=True, ensure_channel_first=True),
        Spacingd(
            keys=["image"],             # keys to apply the transform
            pixdim=(1.0, 1.0, 1.0),              # target spacing in mm
            mode=("trilinear"),        # interpolation: image = linear, label = nearest
            align_corners=False,
        ),
        ResizeCustomd(dimension_key="dim", shape=ct_size, keys=["image"], mode="trilinear"),
        CopyItemsd(keys=["bbm_output"], times=1, names=["bbm_output_copy"]),

        
        

        ThresholdIntensityd(keys=["image"], threshold=hu_range[0], above=True, cval=hu_range[0]),
        ThresholdIntensityd(keys=["image"], threshold=hu_range[1], above=False, cval=hu_range[1]), 
        #ThresholdIntensityd(keys=["image"], threshold=-940, above=True, cval=-940), 

        
        NormalizeCustomd(keys=["image"], target_min=-1, target_max=1),


        Lambdad(
            keys=["bbm_output"],
            func=lambda x: (x.astype(x.dtype) if hasattr(x, "astype") else x) * 2 - 1
        ),

        Lambdad(
            keys=["bbm_output_copy"],
            func=lambda x: (x.astype(x.dtype) if hasattr(x, "astype") else x) * 2 - 1
        ),

        
        # Volumes are resampled to 1 mm isotropic above, so spacing is a
        # constant; the datalist value is intentionally discarded.
        Lambdad(
            keys="spacing",
            func=lambda _ : torch.tensor([1.0, 1.0, 1.0], dtype=torch.float32),
            allow_missing_keys=True,
        ),
        Lambdad(keys="spacing", func=lambda x: torch.FloatTensor(x)),
        Lambdad(keys=["spacing"], func=lambda x: x * 1e2, allow_missing_keys=True),
    ]
    train_transforms, val_transforms = Compose(common_transform), Compose(common_transform)

    train_loader = None

    if use_ddp:
        list_train = partition_dataset(
            data=list_train,
            shuffle=True,
            num_partitions=world_size,
            even_divisible=True,
        )[rank]
    train_ds = CacheDataset(data=list_train, transform=train_transforms, cache_rate=cache_rate, num_workers=3)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=3, pin_memory=True)


    if use_ddp:
        list_valid = partition_dataset(
            data=list_valid,
            shuffle=True,
            num_partitions=world_size,
            even_divisible=False,
        )[rank]
    val_ds = CacheDataset(
        data=list_valid,
        transform=val_transforms,
        cache_rate=cache_rate,
        num_workers=1,
    )
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=1, pin_memory=False)

    if use_ddp:
        list_test = partition_dataset(
            data=list_test,
            shuffle=True,
            num_partitions=world_size,
            even_divisible=False,
        )[rank]
    test_ds = CacheDataset(
        data=list_test,
        transform=val_transforms,
        cache_rate=cache_rate,
        num_workers=1,
    )
    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False, num_workers=1, pin_memory=False)

    return train_loader, val_loader, test_loader


