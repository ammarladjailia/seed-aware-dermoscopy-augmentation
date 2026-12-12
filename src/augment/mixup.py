"""MixUp operator (batch-level linear interpolation and optional background-only variant)."""

from typing import Any, Dict, Tuple
import numpy as np
import torch


def apply_mixup(
    images: torch.Tensor,
    targets: torch.Tensor,
    masks: torch.Tensor,
    aug_cfg: Dict[str, Any],
    rng: np.random.Generator,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply MixUp across the batch using Beta(alpha, alpha) mixing coefficient."""
    m_cfg = aug_cfg["mixup"]
    alpha = float(m_cfg["alpha"])
    guided_bg = bool(m_cfg.get("guided_bg", False))

    b = images.shape[0]
    if b < 2:
        return images, targets

    lam = float(rng.beta(alpha, alpha)) if alpha > 0.0 else 1.0
    perm = torch.from_numpy(rng.permutation(b)).to(images.device)

    if guided_bg:
        # Mix only background regions outside lesion mask M_i; preserve lesion and target y_i
        bg_mask = (1.0 - masks.clamp(0.0, 1.0)).unsqueeze(1).to(dtype=images.dtype)
        mixed_bg = lam * images + (1.0 - lam) * images[perm]
        mixed_images = images * (1.0 - bg_mask) + mixed_bg * bg_mask
        return mixed_images, targets

    mixed_images = lam * images + (1.0 - lam) * images[perm]
    mixed_targets = lam * targets + (1.0 - lam) * targets[perm]
    return mixed_images, mixed_targets
