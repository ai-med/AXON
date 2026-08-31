import os
import torch
import torch.nn as nn
from PIL import Image
from datetime import datetime
from torchvision.utils import make_grid, save_image
from Register import Registers
import numpy as np


from monai.transforms import Compose, EnsureTyped, NormalizeIntensityd, CopyItemsd, Flipd, Rotate90d, Resized, Lambdad, LoadImaged, Orientationd, RandZoomd, RandAffined, RandGaussianNoised, ThresholdIntensityd, RandShiftIntensityd, RandHistogramShiftd, Spacingd
import json
from monai.data import CacheDataset, DataLoader, partition_dataset, pad_list_data_collate
import copy
from monai.config import KeysCollection
from monai.transforms.transform import MapTransform
from monai.config import DtypeLike
from monai.utils.enums import PostFix
from monai.transforms.io.array import LoadImage
from PIL import TiffImagePlugin
from typing import  Sequence
from monai.config import PathLike
from monai.data.utils import is_supported_format
from PIL.TiffImagePlugin import TiffImageFile
from monai.utils import ensure_tuple, ensure_tuple_rep
from monai.utils import MetaKeys
from monai.data.image_reader import ImageReader, _stack_images, _copy_compatible_dict
from skimage.transform import resize
from torch.utils.data.sampler import (
    Sampler
)
from monai.transforms.spatial.array import (
    Resize
)
from monai.transforms.inverse import InvertibleTransform
from monai.transforms.transform import LazyTransform, MapTransform
from monai.config import SequenceStr
from monai.utils import (
    InterpolateMode
)
from collections.abc import Hashable, Mapping, Sequence
from torch.utils.data import Subset, DataLoader

def remove_file(fpath):
    if os.path.exists(fpath):
        os.remove(fpath)


def make_dir(dir):
    os.makedirs(dir, exist_ok=True)
    return dir


def make_save_dirs(args, prefix, suffix=None, with_time=False):
    time_str = datetime.now().strftime("%Y-%m-%dT%H-%M-%S") if with_time else ""
    suffix = suffix if suffix is not None else ""

    result_path = make_dir(os.path.join(args.result_path, prefix, suffix, time_str))
    image_path = make_dir(os.path.join(result_path, "image"))
    log_path = make_dir(os.path.join(result_path, "log"))
    checkpoint_path = make_dir(os.path.join(result_path, "checkpoint"))
    sample_path = make_dir(os.path.join(result_path, "samples"))
    sample_to_eval_path = make_dir(os.path.join(result_path, "sample_to_eval"))
    print("create output path " + result_path)
    return image_path, checkpoint_path, log_path, sample_path, sample_to_eval_path


def weights_init(m):
    classname = m.__class__.__name__
    if classname.find('Conv2d') != -1:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif classname.find('Linear') != -1:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif classname.find('Parameter') != -1:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif classname.find('BatchNorm') != -1:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0)


def get_optimizer(optim_config, parameters):
    if optim_config.optimizer == 'Adam':
        return torch.optim.Adam(parameters, lr=optim_config.lr, weight_decay=optim_config.weight_decay,
                                betas=(optim_config.beta1, 0.999))
    elif optim_config.optimizer == 'RMSProp':
        return torch.optim.RMSprop(parameters, lr=optim_config.lr, weight_decay=optim_config.weight_decay)
    elif optim_config.optimizer == 'SGD':
        return torch.optim.SGD(parameters, lr=optim_config.lr, momentum=0.9)
    else:
        return NotImplementedError('Optimizer {} not understood.'.format(optim_config.optimizer))


def get_dataset(data_config, which_one = None):
    if which_one == 'test':
        test_dataset = Registers.datasets[data_config.dataset_type](data_config.dataset_config, stage='test')
        return test_dataset
    else:
        train_dataset = Registers.datasets[data_config.dataset_type](data_config.dataset_config, stage='train')
        val_dataset = Registers.datasets[data_config.dataset_type](data_config.dataset_config, stage='val')
        test_dataset = Registers.datasets[data_config.dataset_type](data_config.dataset_config, stage='test')
        return train_dataset, val_dataset, test_dataset


@torch.no_grad()
def save_single_image(image, save_path, file_name, to_normal=True):
    image = image.detach().clone()
    if to_normal:
        image = image.mul_(0.5).add_(0.5).clamp_(0, 1.)
    # image = image.mul_(255).add_(0.5).clamp_(0, 255).permute(1, 2, 0).to('cpu', torch.uint8).numpy()
    im = Image.fromarray((image.squeeze(0) * 255).to('cpu').numpy().astype(np.uint8))
    im.save(os.path.join(save_path, file_name))


@torch.no_grad()
def get_image_grid(batch, grid_size=4, to_normal=True):
    batch = batch.detach().clone()
    image_grid = make_grid(batch, nrow=grid_size)
    if to_normal:
        image_grid = image_grid.mul_(0.5).add_(0.5).clamp_(0, 1.)
    image_grid = image_grid.mul_(255).add_(0.5).clamp_(0, 255).permute(1, 2, 0).to('cpu', torch.uint8).numpy()
    return image_grid



"""------------------------------------------------------------"""




class TiffReader(ImageReader):
    """
    Load 2D-Images which consists of float values.
    """

    def __init__(self, resize:tuple = None, ensure_normalization:bool = False
    ):
        super().__init__()
        self.resize = resize
        self.ensure_normalization = ensure_normalization

    def verify_suffix(self, filename):
        """
        Verify whether the specified file or files format is supported to read in 2D files with float like datatype.

        Args:
            filename: file name or a list of file names to read.
                if a list of files, verify all the suffixes.

        """
        suffixes: Sequence[str] = ["tif", "tiff"]
        return is_supported_format(filename, suffixes)

    def read(self, data):
        img_: list[TiffImageFile] = []

        filenames: Sequence[PathLike] = ensure_tuple(data)

        for name in filenames:
            img = Image.open(name)
            if self.resize:
                img = img.resize(self.resize)
            img_.append(img)  # type: ignore

        return img_ if len(filenames) > 1 else img_[0]

    def get_data(self, img):
        img_array: list[np.ndarray] = []
        compatible_meta: dict = {}

        for i in ensure_tuple(img):
            metadata = self._get_meta_dict(i)
            data = self._get_array_data(i)
            img_array.append(data)
            metadata[MetaKeys.ORIGINAL_CHANNEL_DIM] = "no_channel"
            _copy_compatible_dict(metadata, compatible_meta)


        return _stack_images(img_array, compatible_meta), compatible_meta


    def _get_meta_dict(self, img):
        def convert_to_float(obj):
            if isinstance(obj, (int, float, TiffImagePlugin.IFDRational)):
                return float(obj)
            elif isinstance(obj, (list, tuple)):
                return type(obj)(convert_to_float(x) for x in obj)
            elif isinstance(obj, dict):
                return {k: convert_to_float(v) for k, v in obj.items()}
            else:
                return obj 
    
        converted_info = convert_to_float(img.info)
        return converted_info

    def _get_affine(self, img):
        return 0

    def _get_spatial_shape(self, img):
        return 0

    def _get_array_data(self, img):
        img = np.array(img)

        if self.ensure_normalization:
            range_ = img.max() - img.min()
            if range_ == 0:
                img = np.zeros_like(img)
            else:
                img = 2 * ((img - img.min()) / range_) - 1

        return img

import h5py
class H5Reader(ImageReader):
    """
    Load CT Volumes
    """

    def __init__(self, resize:tuple = None, ensure_normalization:bool = False
    ):
        super().__init__()
        self.ensure_normalization = ensure_normalization

    def verify_suffix(self, filename):
        """
        Verify whether the specified file or files format is supported to read in 2D files with float like datatype.

        Args:
            filename: file name or a list of file names to read.
                if a list of files, verify all the suffixes.

        """
        suffixes: Sequence[str] = ["h5"]
        return is_supported_format(filename, suffixes)

    def read(self, data):
        volume_data_: list = []

        filenames: Sequence[PathLike] = ensure_tuple(data)

        for name in filenames:
            volume_data = self.read_h5_volume(name)
            volume_data_.append(volume_data)  # type: ignore

        return volume_data_ 

    def get_data(self, volume_data):
        img_array: list[np.ndarray] = []
        compatible_meta: dict = {}

        for i in volume_data:
            metadata = self._get_meta_dict(i)
            data = self._get_array_data(i)
            img_array.append(data)
            metadata[MetaKeys.ORIGINAL_CHANNEL_DIM] = "no_channel"
            _copy_compatible_dict(metadata, compatible_meta)
            

        return _stack_images(img_array, compatible_meta), compatible_meta

    def read_h5_volume(self, h5_path):
        with h5py.File(h5_path, 'r') as f:
            volume = f["volume"][:]   # (H, W, D) as float16
            affine = f["affine"][:]   # 4x4 matrix
            spacing = f["spacing"][:] # [sx, sy, sz]
        return (volume, affine, spacing)

    def _get_meta_dict(self, img):
        converted_info = dict()
        converted_info['affine'] = img[1]
        converted_info['spacing'] = img[2]
        return converted_info

    def _get_affine(self, img):
        return img[1]

    def _get_spatial_shape(self, img):
        return img[0].shape

    def _get_array_data(self, img):
        img = np.array(img[0])

        if self.ensure_normalization:
            range_ = img.max() - img.min()
            if range_ == 0:
                img = np.zeros_like(img)
            else:
                img = 2 * ((img - img.min()) / range_) - 1

        return torch.from_numpy(img)

class LoadTiffImaged(MapTransform):
    """
    Dictionary-based wrapper of :py:class:`monai.transforms.LoadImage`,
    It can load both image data and metadata. When loading a list of files in one key,
    the arrays will be stacked and a new dimension will be added as the first dimension
    In this case, the metadata of the first image will be used to represent the stacked result.
    The affine transform of all the stacked images should be same.
    The output metadata field will be created as ``meta_keys`` or ``key_{meta_key_postfix}``.

    If reader is not specified, this class automatically chooses readers
    based on the supported suffixes and in the following order:

        - User-specified reader at runtime when calling this loader.
        - User-specified reader in the constructor of `LoadImage`.
        - Readers from the last to the first in the registered list.
        - Current default readers: (nii, nii.gz -> NibabelReader), (png, jpg, bmp -> PILReader),
          (npz, npy -> NumpyReader), (dcm, DICOM series and others -> ITKReader).

    Please note that for png, jpg, bmp, and other 2D formats, readers by default swap axis 0 and 1 after
    loading the array with ``reverse_indexing`` set to ``True`` because the spatial axes definition
    for non-medical specific file formats is different from other common medical packages.

    Note:

        - If `reader` is specified, the loader will attempt to use the specified readers and the default supported
          readers. This might introduce overheads when handling the exceptions of trying the incompatible loaders.
          In this case, it is therefore recommended setting the most appropriate reader as
          the last item of the `reader` parameter.

    See also:

        - tutorial: https://github.com/Project-MONAI/tutorials/blob/master/modules/load_medical_images.ipynb

    """

    def __init__(
        self,
        keys: KeysCollection,
        reader = None,
        dtype: DtypeLike = np.float32,
        meta_keys = None,
        meta_key_postfix: str = PostFix.meta(),
        overwriting: bool = False,
        image_only: bool = True,
        ensure_channel_first: bool = False,
        simple_keys: bool = False,
        prune_meta_pattern: str = None,
        prune_meta_sep: str = ".",
        allow_missing_keys: bool = False,
        expanduser: bool = True,
        resize:tuple=None,
        ensure_normalization:bool=False,
        *args,
        **kwargs,
    ) -> None:
        """
        Args:
            keys: keys of the corresponding items to be transformed.
                See also: :py:class:`monai.transforms.compose.MapTransform`
            reader: reader to load image file and metadata
                - if `reader` is None, a default set of `SUPPORTED_READERS` will be used.
                - if `reader` is a string, it's treated as a class name or dotted path
                (such as ``"monai.data.ITKReader"``), the supported built-in reader classes are
                ``"ITKReader"``, ``"NibabelReader"``, ``"NumpyReader"``.
                a reader instance will be constructed with the `*args` and `**kwargs` parameters.
                - if `reader` is a reader class/instance, it will be registered to this loader accordingly.
            dtype: if not None, convert the loaded image data to this data type.
            meta_keys: explicitly indicate the key to store the corresponding metadata dictionary.
                the metadata is a dictionary object which contains: filename, original_shape, etc.
                it can be a sequence of string, map to the `keys`.
                if None, will try to construct meta_keys by `key_{meta_key_postfix}`.
            meta_key_postfix: if meta_keys is None, use `key_{postfix}` to store the metadata of the nifti image,
                default is `meta_dict`. The metadata is a dictionary object.
                For example, load nifti file for `image`, store the metadata into `image_meta_dict`.
            overwriting: whether allow overwriting existing metadata of same key.
                default is False, which will raise exception if encountering existing key.
            image_only: if True return dictionary containing just only the image volumes, otherwise return
                dictionary containing image data array and header dict per input key.
            ensure_channel_first: if `True` and loaded both image array and metadata, automatically convert
                the image array shape to `channel first`. default to `False`.
            simple_keys: whether to remove redundant metadata keys, default to False for backward compatibility.
            prune_meta_pattern: combined with `prune_meta_sep`, a regular expression used to match and prune keys
                in the metadata (nested dictionary), default to None, no key deletion.
            prune_meta_sep: combined with `prune_meta_pattern`, used to match and prune keys
                in the metadata (nested dictionary). default is ".", see also :py:class:`monai.transforms.DeleteItemsd`.
                e.g. ``prune_meta_pattern=".*_code$", prune_meta_sep=" "`` removes meta keys that ends with ``"_code"``.
            allow_missing_keys: don't raise exception if key is missing.
            expanduser: if True cast filename to Path and call .expanduser on it, otherwise keep filename as is.
            args: additional parameters for reader if providing a reader name.
            kwargs: additional parameters for reader if providing a reader name.
        """
        super().__init__(keys, allow_missing_keys)
        self._loader = LoadImage(
            reader,
            image_only,
            dtype,
            ensure_channel_first,
            simple_keys,
            prune_meta_pattern,
            prune_meta_sep,
            expanduser,
            *args,
            **kwargs,
        )

        self.register(TiffReader(resize,ensure_normalization))
        self.register(H5Reader(ensure_normalization=ensure_normalization))

        if not isinstance(meta_key_postfix, str):
            raise TypeError(f"meta_key_postfix must be a str but is {type(meta_key_postfix).__name__}.")
        self.meta_keys = ensure_tuple_rep(None, len(self.keys)) if meta_keys is None else ensure_tuple(meta_keys)
        if len(self.keys) != len(self.meta_keys):
            raise ValueError(
                f"meta_keys should have the same length as keys, got {len(self.keys)} and {len(self.meta_keys)}."
            )
        self.meta_key_postfix = ensure_tuple_rep(meta_key_postfix, len(self.keys))
        self.overwriting = overwriting
        self.ensure_normalization = ensure_normalization

    def register(self, reader: ImageReader):
        self._loader.register(reader)

    def __call__(self, data, reader: ImageReader = None):
        """
        Raises:
            KeyError: When not ``self.overwriting`` and key already exists in ``data``.

        """

        d = dict(data)
        for key, meta_key, meta_key_postfix in self.key_iterator(d, self.meta_keys, self.meta_key_postfix):
            data = self._loader(d[key], reader)

            if self._loader.image_only:
                d[key] = data
            else:
                if not isinstance(data, (tuple, list)):
                    raise ValueError(
                        f"loader must return a tuple or list (because image_only=False was used), got {type(data)}."
                    )
                d[key] = data[0]
                if not isinstance(data[1], dict):
                    raise ValueError(f"metadata must be a dict, got {type(data[1])}.")
                meta_key = meta_key or f"{key}_{meta_key_postfix}"
                if meta_key in d and not self.overwriting:
                    raise KeyError(f"Metadata with key {meta_key} already exists and overwriting=False.")
                d[meta_key] = data[1]
        
        return d


class XRay2CTVolume(MapTransform):

    def __init__(
        self,
        keys: KeysCollection,
        allow_missing_keys: bool = False,
        size:tuple = None,
        dimension_key:str = "dim"
    ) -> None:
        super().__init__(keys, allow_missing_keys)
        self.dimension_key = dimension_key
        self.size = size

    def __call__(self, data):
        
        d = dict(data)
        for key in self.key_iterator(d):
            if self.size is not None:
                dim = self.size
            else:
                dim = data[self.dimension_key]

            #sqeeze data from [1,h,w] --> [h,w]
            tiff_file = np.squeeze(data[key]).astype(np.float32)

            #rotate image 270 degrees
            tiff_file = np.rot90(tiff_file, 3)

            #resize image
            tiff_file = resize(tiff_file, (dim[0], dim[2]), order=1, preserve_range=True, anti_aliasing=True)
            

            tiff_file = tiff_file.astype(np.float32)


            #Now expand the volume to a 3D CT Volume
            # Expand to 3D volume
            ct_vol = tiff_file[:, np.newaxis, :]  # shape (133, 1, 512)
            ct_vol = np.repeat(ct_vol, dim[1], axis=1)  # shape (133, 512, 512)

            d[key] = np.expand_dims(ct_vol, axis=0)
        return d



class ResizeCustomd(MapTransform, InvertibleTransform):
    """
    Dictionary-based wrapper of :py:class:`monai.transforms.Resize`.

    This transform is capable of lazy execution. See the :ref:`Lazy Resampling topic<lazy_resampling>`
    for more information.

    Args:
        keys: keys of the corresponding items to be transformed.
            See also: :py:class:`monai.transforms.compose.MapTransform`
        spatial_size: expected shape of spatial dimensions after resize operation.
            if some components of the `spatial_size` are non-positive values, the transform will use the
            corresponding components of img size. For example, `spatial_size=(32, -1)` will be adapted
            to `(32, 64)` if the second spatial dimension size of img is `64`.
        size_mode: should be "all" or "longest", if "all", will use `spatial_size` for all the spatial dims,
            if "longest", rescale the image so that only the longest side is equal to specified `spatial_size`,
            which must be an int number in this case, keeping the aspect ratio of the initial image, refer to:
            https://albumentations.ai/docs/api_reference/augmentations/geometric/resize/
            #albumentations.augmentations.geometric.resize.LongestMaxSize.
        mode: {``"nearest"``, ``"nearest-exact"``, ``"linear"``, ``"bilinear"``, ``"bicubic"``, ``"trilinear"``, ``"area"``}
            The interpolation mode. Defaults to ``"area"``.
            See also: https://pytorch.org/docs/stable/generated/torch.nn.functional.interpolate.html
            It also can be a sequence of string, each element corresponds to a key in ``keys``.
        align_corners: This only has an effect when mode is
            'linear', 'bilinear', 'bicubic' or 'trilinear'. Default: None.
            See also: https://pytorch.org/docs/stable/generated/torch.nn.functional.interpolate.html
            It also can be a sequence of bool or None, each element corresponds to a key in ``keys``.
        anti_aliasing: bool
            Whether to apply a Gaussian filter to smooth the image prior
            to downsampling. It is crucial to filter when downsampling
            the image to avoid aliasing artifacts. See also ``skimage.transform.resize``
        anti_aliasing_sigma: {float, tuple of floats}, optional
            Standard deviation for Gaussian filtering used when anti-aliasing.
            By default, this value is chosen as (s - 1) / 2 where s is the
            downsampling factor, where s > 1. For the up-size case, s < 1, no
            anti-aliasing is performed prior to rescaling.
        dtype: data type for resampling computation. Defaults to ``float32``.
            If None, use the data type of input data.
        allow_missing_keys: don't raise exception if key is missing.
        lazy: a flag to indicate whether this transform should execute lazily or not.
            Defaults to False
    """

    backend = Resize.backend

    def __init__(
        self,
        dimension_key:str,
        keys: KeysCollection,
        size_mode: str = "all",
        mode: SequenceStr = InterpolateMode.AREA,
        align_corners = None,
        anti_aliasing = False,
        anti_aliasing_sigma = None,
        dtype = np.float32,
        allow_missing_keys = False,
        lazy = False,
        shape:tuple = None
    ):
        MapTransform.__init__(self, keys, allow_missing_keys)
        self.mode = ensure_tuple_rep(mode, len(self.keys))
        self.align_corners = ensure_tuple_rep(align_corners, len(self.keys))
        self.dtype = ensure_tuple_rep(dtype, len(self.keys))
        self.anti_aliasing = ensure_tuple_rep(anti_aliasing, len(self.keys))
        self.anti_aliasing_sigma = ensure_tuple_rep(anti_aliasing_sigma, len(self.keys))
        self.lazy = lazy
        self.size_mode=size_mode
        self.dimension_key=dimension_key
        self.shape=shape

    def __call__(self, data = None):
        """
        Args:
            data: a dictionary containing the tensor-like data to be processed. The ``keys`` specified
                in this dictionary must be tensor like arrays that are channel first and have at most
                three spatial dimensions
            lazy: a flag to indicate whether this transform should execute lazily or not
                during this call. Setting this to False or True overrides the ``lazy`` flag set
                during initialization for this call. Defaults to None.

        Returns:
            a dictionary containing the transformed data, as well as any other data present in the dictionary
        """
        d = dict(data)
        lazy_ = self.lazy if self.lazy is None else self.lazy
        

        for key, mode, align_corners, anti_aliasing, anti_aliasing_sigma, dtype in self.key_iterator(
            d, self.mode, self.align_corners, self.anti_aliasing, self.anti_aliasing_sigma, self.dtype
        ):
            #target_shape = tuple(d[self.reference_onject_key].squeeze(0).shape)
            if self.shape != None:
                target_shape = self.shape
            else:
                target_shape = shape_tuple = (d[self.dimension_key])
            self.resizer = Resize(spatial_size=target_shape, size_mode=self.size_mode, lazy=self.lazy)
            
            d[key] = self.resizer(
                d[key],
                mode=mode,
                align_corners=align_corners,
                anti_aliasing=anti_aliasing,
                anti_aliasing_sigma=anti_aliasing_sigma,
                dtype=dtype,
                lazy=lazy_,
            )
        return d

    def inverse(self, data: Mapping[Hashable, torch.Tensor]) -> dict[Hashable, torch.Tensor]:
        d = dict(data)
        for key in self.key_iterator(d):
            d[key] = self.resizer.inverse(d[key])
        return d

class NormalizeCustomd(MapTransform, InvertibleTransform):
    
    backend = Resize.backend

    def __init__(
        self,
        keys: KeysCollection,
        allow_missing_keys = False,
        target_min=-1.0, 
        target_max=1.0
    ):
        MapTransform.__init__(self, keys, allow_missing_keys)
        self.target_min = target_min
        self.target_max = target_max

    def __call__(self, data = None):
        """
        Args:
            data: a dictionary containing the tensor-like data to be processed. The ``keys`` specified
                in this dictionary must be tensor like arrays that are channel first and have at most
                three spatial dimensions
            lazy: a flag to indicate whether this transform should execute lazily or not
                during this call. Setting this to False or True overrides the ``lazy`` flag set
                during initialization for this call. Defaults to None.

        Returns:
            a dictionary containing the transformed data, as well as any other data present in the dictionary
        """
        d = dict(data)
        

        for key in self.key_iterator(d):

            min_val = d[key].min()
            max_val = d[key].max()
            range_ = max_val - min_val

            if range_ == 0:
                d[key] = np.full_like(d[key], fill_value=(self.target_min + self.target_max) / 2)
            else:
                d[key] = (d[key] - min_val) / range_  # normalize to [0,1]
                d[key] = d[key] * (self.target_max - self.target_min) + self.target_min

        return d

    def inverse(self, data: Mapping[Hashable, torch.Tensor]) -> dict[Hashable, torch.Tensor]:
        d = dict(data)
        return d


def add_data_dir2path(list_files: list, data_dir: str, fold: int = None) -> tuple[list, list]:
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
        
        if "image" in d:
            d["image"] = os.path.join(data_dir, d["image"])

        
        if "image_original" in d:
            d["image_original"] = os.path.join(data_dir, d["image_original"])

        if "label" in d:
            d["label"] = os.path.join(data_dir, d["label"])

        if "label_side" in d:
            d["label_side"] = os.path.join(data_dir, d["label_side"])

        if "label_front" in d:
            d["label_front"] = os.path.join(data_dir, d["label_front"])

        if fold is not None:
            if d["fold"] == fold:
                new_list_files_val.append(copy.deepcopy(d))
            elif d["fold"] == 2: 
                new_list_files_test.append(copy.deepcopy(d))
            else:
                new_list_files_train.append(copy.deepcopy(d))

    if fold is not None:
        return new_list_files_train, new_list_files_val, new_list_files_test
    else:
        return new_list_files, []

def prepare_xray_ct_dataloader(
    json_data_list,
    data_base_dir,
    batch_size: int = 1,
    fold: int = 0,
    cache_rate: float = 0.0,
    rank: int = 0,
    augmentatin_factor_train: int = 1,
    augmentatin_factor_val: int = 1,
    augmentatin_factor_test: int = 1,
    world_size: int = 1,
    shuffle:bool = True,
    x_ray_size:tuple = None,
    ct_size:tuple = None,
    hu_range:tuple = (-100, 900),
    views: int = 2,
    sr_size:tuple = None,
    num_train_samples: int = None,
    num_validation_samples: int = None,
    num_test_samples: int = None,
    include_body_region:bool = False,
    train_sample:Sampler = None,
    val_sampler:Sampler = None,
    test_sampler:Sampler = None,
) -> tuple[DataLoader, DataLoader]:
    """
    Prepare dataloaders for training and validation. As condition build a CT volume from repeated X-Ray/DRR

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
    list_train = []
    list_valid = []
    list_test = [] #use later

    if isinstance(json_data_list, list):
        assert isinstance(data_base_dir, list)
        
        for data_list, data_root in zip(json_data_list, data_base_dir):
            with open(data_list, "r") as f:
                json_data = json.load(f)["training"]
            train, val = add_data_dir2path(json_data, data_root, fold)
            list_train += train
            list_valid += val
    else:
        with open(json_data_list, "r") as f:
            json_data = json.load(f)["training"]
        list_train, list_valid, list_test = add_data_dir2path(json_data, data_base_dir, fold)



    if num_train_samples is not None:
        list_train = list_train[:num_train_samples]

    if num_validation_samples:
        list_valid = list_valid[:num_validation_samples]

    if num_test_samples:
        list_test = list_test[:num_test_samples]

    if augmentatin_factor_train:
        list_train = list_train * augmentatin_factor_train
        
    if augmentatin_factor_val:
        list_valid = list_valid * augmentatin_factor_val
   
    if augmentatin_factor_test:
        list_test = list_test * augmentatin_factor_test
    
    # Conditioning views: 2 -> frontal + lateral X-ray, 1 -> frontal only
    label_keys = ["label_front", "label_side"] if views == 2 else ["label"]

    common_transform = [
        LoadTiffImaged(keys=["image_original"] + label_keys, image_only=True, ensure_channel_first=True, ensure_normalization=False),

        ThresholdIntensityd(keys=["image_original"], threshold=hu_range[0], above=True, cval=hu_range[0]),
        ThresholdIntensityd(keys=["image_original"], threshold=hu_range[1], above=False, cval=hu_range[1]),
    ]

    for key in label_keys:
        common_transform += [
            Flipd(keys=[key], spatial_axis=1),
            Rotate90d(keys=[key], k=3),
        ]

    # Optional high-resolution copy of the ground truth (used by the
    # generation pipeline to evaluate the SR stage; skipped for training).
    if sr_size is not None:
        common_transform += [
            CopyItemsd(keys=["image_original"], times=1, names=["image_original_sr"]),
        ]

    common_transform += [
        ResizeCustomd(dimension_key="dim", shape=ct_size, keys=["image_original"], mode="trilinear"),
    ]

    if sr_size is not None:
        common_transform += [
            ResizeCustomd(dimension_key="dim", shape=sr_size, keys=["image_original_sr"], mode="trilinear"),
        ]

    normalize_keys = ["image_original"] + label_keys + (["image_original_sr"] if sr_size is not None else [])
    common_transform += [
        NormalizeCustomd(keys=normalize_keys, target_min=-1, target_max=1),
        Resized(keys=label_keys,
                spatial_size=x_ray_size if x_ray_size is not None else (1024, 1024)),

        # Constant unit spacing (scaled by 1e2), as expected by the FineDiff
        # stage of the generation pipeline. Unused during CoarseDiff training.
        Lambdad(
            keys="spacing",
            func=lambda _: torch.tensor([1.0, 1.0, 1.0], dtype=torch.float32),
            allow_missing_keys=True,
        ),
        Lambdad(keys="spacing", func=lambda x: torch.FloatTensor(x), allow_missing_keys=True),
        Lambdad(keys=["spacing"], func=lambda x: x * 1e2, allow_missing_keys=True),
    ]


    xray_augmentation = [
        RandGaussianNoised(
            keys=label_keys,
            prob=0.5,
            mean=0.0,
            std=0.05  # ~5% of dynamic range in [-1, 1]
        ),
        RandShiftIntensityd(
            keys=label_keys,
            prob=0.5,
            offsets=(-0.1, 0.1)  # brightness shift within reasonable bounds
        ),
    ]

    train_transform = common_transform
    val_transform = common_transform
    test_transform = common_transform

    if augmentatin_factor_train > 1.0:
        train_transform += xray_augmentation
    if augmentatin_factor_val > 1.0:
        val_transform += xray_augmentation
    if augmentatin_factor_test > 1.0:
        test_transform += xray_augmentation
    

    train_transforms, val_transforms, test_transforms = Compose(train_transform), Compose(val_transform), Compose(test_transform)


    train_loader = None

    #Train dataset
    if use_ddp:
        list_train = partition_dataset(
            data=list_train,
            shuffle=shuffle,
            num_partitions=world_size,
            even_divisible=True,
        )[rank]

    train_ds = CacheDataset(data=list_train, transform=train_transforms, cache_rate=cache_rate, num_workers=5)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=shuffle, num_workers=5, pin_memory=True, collate_fn=pad_list_data_collate)
    
    #Val dataset
    if use_ddp:
        list_valid = partition_dataset(
            data=list_valid,
            shuffle=shuffle,
            num_partitions=world_size,
            even_divisible=False,
        )[rank]
    val_ds = CacheDataset(
        data=list_valid,
        transform=val_transforms,
        cache_rate=cache_rate,
        num_workers=2,
    )
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=shuffle, num_workers=1, pin_memory=False)

    #Test dataset
    if use_ddp:
        list_test = partition_dataset(
            data=list_test,
            shuffle=shuffle,
            num_partitions=world_size,
            even_divisible=False,
        )[rank]
    test_ds = CacheDataset(
        data=list_test,
        transform=test_transforms,
        cache_rate=cache_rate,
        num_workers=0,
    )
    #not yet 
    test_loader = DataLoader(test_ds, batch_size=1, shuffle=shuffle, num_workers=0, pin_memory=False)

    return train_loader, val_loader, test_loader