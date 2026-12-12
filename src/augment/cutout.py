"""Standard Cutout (random erasing) operator applied per image."""

from typing import Any, Dict, Tuple
import numpy as np
import torch

from src.augment.patch_pool import load_patch_pool


def apply_cutout(
    images: torch.Tensor,
    aug_cfg: Dict[str, Any],
    rng: np.random.Generator,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply standard Cutout to each image independently with probability p.

    If ``cutout.patch_pool_path`` is set, square side lengths are sampled uniformly from
    the empirical accepted pool instead of ``U(scale_min, scale_max)``.
    Returns (augmented_images, cutout_mask) where cutout_mask is 1 inside erased regions.
    """
    c_cfg = aug_cfg["cutout"]
    p = float(c_cfg["p"])
    scale_min = float(c_cfg["scale_min"])
    scale_max = float(c_cfg["scale_max"])
    fill_value = float(c_cfg.get("fill_value", 0.0))
    pool_path = c_cfg.get("patch_pool_path")
    cutout_sides = load_patch_pool(str(pool_path))[0] if pool_path else None

    b, _, h, w = images.shape
    out = images.clone()
    erased_masks = torch.zeros((b, h, w), dtype=torch.float32, device=images.device)

    for i in range(b):
        if rng.random() >= p:
            continue
        if cutout_sides is not None:
            side = int(cutout_sides[int(rng.integers(0, len(cutout_sides)))])
        else:
            side = max(1, int(round(rng.uniform(scale_min, scale_max) * min(h, w))))
        side = max(1, min(side, h, w))
        y1 = int(rng.integers(0, h - side + 1))
        x1 = int(rng.integers(0, w - side + 1))
        y2 = y1 + side
        x2 = x1 + side
        out[i, :, y1:y2, x1:x2] = fill_value
        erased_masks[i, y1:y2, x1:x2] = 1.0

    return out, erased_masks
