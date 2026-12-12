"""CutMix operator with area-adjusted lambda after boundary clipping."""

from typing import Any, Dict, Tuple
import numpy as np
import torch

from src.augment.patch_pool import load_patch_pool


def sample_cutmix_bbox(
    h: int,
    w: int,
    lam: float,
    rng: np.random.Generator,
) -> Tuple[int, int, int, int, float]:
    """Sample a CutMix bounding box and return (y1, x1, y2, x2, adjusted_lambda)."""
    cut_ratio = float(np.sqrt(max(0.0, 1.0 - lam)))
    cut_w = max(1, int(round(w * cut_ratio)))
    cut_h = max(1, int(round(h * cut_ratio)))

    cx = int(rng.integers(0, w))
    cy = int(rng.integers(0, h))

    x1 = max(0, cx - cut_w // 2)
    y1 = max(0, cy - cut_h // 2)
    x2 = min(w, cx + cut_w // 2 + (cut_w % 2))
    y2 = min(h, cy + cut_h // 2 + (cut_h % 2))

    # Ensure non-empty box
    if x2 <= x1:
        x2 = min(w, x1 + 1)
        x1 = max(0, x2 - 1)
    if y2 <= y1:
        y2 = min(h, y1 + 1)
        y1 = max(0, y2 - 1)

    box_area = float((y2 - y1) * (x2 - x1))
    lam_adj = 1.0 - (box_area / float(h * w))
    return y1, x1, y2, x2, lam_adj


def apply_cutmix(
    images: torch.Tensor,
    targets: torch.Tensor,
    aug_cfg: Dict[str, Any],
    rng: np.random.Generator,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply CutMix with area-adjusted soft labels across a batch.

    When ``cutmix.patch_pool_path`` is set, each image draws its box ``(h_box, w_box)``
    from the empirical accepted pool at a uniform spatial position with pure area weighting.
    """
    cm_cfg = aug_cfg["cutmix"]
    alpha = float(cm_cfg["alpha"])
    pool_path = cm_cfg.get("patch_pool_path")
    b, _, h, w = images.shape
    if b < 2:
        return images, targets

    if pool_path:
        cutmix_hw = load_patch_pool(str(pool_path))[1]
        perm = rng.permutation(b)
        out = images.clone()
        mixed_targets = targets.clone()
        total_area = float(h * w)
        for i in range(b):
            j = int(perm[i])
            bh, bw = cutmix_hw[int(rng.integers(0, len(cutmix_hw)))]
            bh = max(1, min(int(bh), h))
            bw = max(1, min(int(bw), w))
            y1 = int(rng.integers(0, h - bh + 1))
            x1 = int(rng.integers(0, w - bw + 1))
            out[i, :, y1 : y1 + bh, x1 : x1 + bw] = images[j, :, y1 : y1 + bh, x1 : x1 + bw]
            lam_adj = 1.0 - (float(bh * bw) / total_area)
            mixed_targets[i] = lam_adj * targets[i] + (1.0 - lam_adj) * targets[j]
        return out, mixed_targets

    lam = float(rng.beta(alpha, alpha)) if alpha > 0.0 else 1.0
    perm = torch.from_numpy(rng.permutation(b)).to(images.device)
    y1, x1, y2, x2, lam_adj = sample_cutmix_bbox(h, w, lam, rng)

    out = images.clone()
    out[:, :, y1:y2, x1:x2] = images[perm, :, y1:y2, x1:x2]
    mixed_targets = lam_adj * targets + (1.0 - lam_adj) * targets[perm]
    return out, mixed_targets
