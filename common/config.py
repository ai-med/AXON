"""Loader for the repository-wide shared configuration (configs/common.yaml).

Every AXON stage reads the shared parameters (dataset location, datalists,
resolution, HU clipping range, logging settings) from a single file so they
never have to be kept in sync between the per-stage configs.
"""

import os
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]

_PATH_KEYS = ("base_dir", "datalist_two_views", "datalist_one_view")


def load_common_config(path=None):
    """Load configs/common.yaml (or a custom file) and resolve its paths.

    Args:
        path: Optional path to an alternative shared config file. Relative
            paths are interpreted with respect to the repository root.

    Returns:
        dict with the keys ``data``, ``resolution``, ``intensity``, ``wandb``.
        All path entries below ``data`` are converted to absolute paths.
    """
    if path is None:
        path = REPO_ROOT / "configs" / "common.yaml"
    path = Path(os.path.expanduser(str(path)))
    if not path.is_absolute():
        path = REPO_ROOT / path
    with open(path, "r") as f:
        cfg = yaml.safe_load(f)

    data = cfg.setdefault("data", {})
    for key in _PATH_KEYS:
        value = data.get(key)
        if value is not None:
            p = Path(os.path.expanduser(str(value)))
            if not p.is_absolute():
                p = REPO_ROOT / p
            data[key] = str(p)
    return cfg


def views(common_cfg):
    """Return the number of conditioning X-ray views (1 or 2)."""
    n = int(common_cfg.get("data", {}).get("views", 2))
    if n not in (1, 2):
        raise ValueError(f"data.views must be 1 or 2, got {n}")
    return n


def datalist_path(common_cfg):
    """Return the datalist matching the configured number of views."""
    key = "datalist_two_views" if views(common_cfg) == 2 else "datalist_one_view"
    return common_cfg["data"][key]


def hu_range(common_cfg):
    """Return the (hu_min, hu_max) clipping range as a tuple."""
    intensity = common_cfg.get("intensity", {})
    return (intensity.get("hu_min", -100), intensity.get("hu_max", 900))


def volume_size(common_cfg, key="volume"):
    """Return the cubic volume size for ``key`` ('volume' or 'volume_sr')."""
    size = common_cfg["resolution"][key]
    return (size, size, size)


def wandb_project(common_cfg, stage_suffix):
    """Return '<project>-<stage_suffix>', e.g. 'AXON-CoarseDiff'."""
    return f"{common_cfg.get('wandb', {}).get('project', 'AXON')}-{stage_suffix}"


def wandb_enabled(common_cfg):
    """Return whether Weights & Biases logging is globally enabled."""
    return bool(common_cfg.get("wandb", {}).get("enabled", True))


def tensorboard_enabled(common_cfg):
    """Return whether TensorBoard logging is globally enabled.

    Independent of :func:`wandb_enabled` - both, either or neither backend
    may be active. TensorBoard needs no network access, which makes it the
    usable option on compute nodes without outbound internet.
    """
    return bool(common_cfg.get("tensorboard", {}).get("enabled", True))
