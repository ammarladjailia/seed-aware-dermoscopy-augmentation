"""Cached loader for empirical Cutout/CutMix patch-size pools extracted from guided augmentation."""

from functools import lru_cache
from pathlib import Path
from typing import Tuple

import numpy as np


@lru_cache(maxsize=8)
def load_patch_pool(pool_path: str) -> Tuple[np.ndarray, np.ndarray]:
    """Load cached (cutout_sides, cutmix_hw) arrays from an .npz pool file."""
    p = Path(pool_path)
    with np.load(p) as data:
        cutout_sides = np.asarray(data["cutout_sides"], dtype=np.int32).copy()
        cutmix_hw = np.asarray(data["cutmix_hw"], dtype=np.int32).copy()
    cutout_sides.setflags(write=False)
    cutmix_hw.setflags(write=False)
    return cutout_sides, cutmix_hw
