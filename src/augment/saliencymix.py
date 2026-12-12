"""SaliencyMix operator: annotation-free saliency-guided CutMix baseline."""

from typing import Any, Dict, Tuple
import numpy as np
import torch
import torch.nn.functional as F

from src.augment.cutmix import sample_cutmix_bbox


def compute_gradient_saliency(images: torch.Tensor, smooth_k: int = 11) -> torch.Tensor:
    """Compute smoothed spatial gradient magnitude saliency maps of shape (B, H, W)."""
    dx = torch.abs(images[:, :, :, 1:] - images[:, :, :, :-1])
    dy = torch.abs(images[:, :, 1:, :] - images[:, :, :-1, :])
    dx = F.pad(dx, (0, 1, 0, 0))
    dy = F.pad(dy, (0, 0, 0, 1))
    grad = (dx + dy).mean(dim=1, keepdim=True)
    if smooth_k > 1:
        grad = F.avg_pool2d(grad, kernel_size=smooth_k, stride=1, padding=smooth_k // 2)
    return grad.squeeze(1)


def apply_saliencymix(
    images: torch.Tensor,
    targets: torch.Tensor,
    aug_cfg: Dict[str, Any],
    rng: np.random.Generator,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply SaliencyMix by pasting the most salient donor patch onto each target image."""
    sm_cfg = aug_cfg.get("saliencymix", aug_cfg.get("cutmix", {}))
    alpha = float(sm_cfg.get("alpha", 1.0))
    smooth_k = int(sm_cfg.get("smooth_k", 11))

    b, _, h, w = images.shape
    if b < 2:
        return images, targets

    lam = float(rng.beta(alpha, alpha)) if alpha > 0.0 else 1.0
    _, _, y2_tmp, x2_tmp, _ = sample_cutmix_bbox(h, w, lam, rng)
    cut_ratio = float(np.sqrt(max(0.0, 1.0 - lam)))
    cut_w = max(1, min(w, int(round(w * cut_ratio))))
    cut_h = max(1, min(h, int(round(h * cut_ratio))))

    sal_maps = compute_gradient_saliency(images, smooth_k=smooth_k)
    flat_peaks = sal_maps.view(b, -1).argmax(dim=1).cpu().numpy()
    perm = rng.permutation(b)

    out = images.clone()
    mixed_targets = targets.clone()

    for i in range(b):
        j = int(perm[i])
        peak_idx = int(flat_peaks[j])
        cy, cx = divmod(peak_idx, w)

        x1 = max(0, cx - cut_w // 2)
        y1 = max(0, cy - cut_h // 2)
        x2 = min(w, x1 + cut_w)
        y2 = min(h, y1 + cut_h)
        x1 = max(0, x2 - cut_w)
        y1 = max(0, y2 - cut_h)

        out[i, :, y1:y2, x1:x2] = images[j, :, y1:y2, x1:x2]
        lam_adj = 1.0 - float((y2 - y1) * (x2 - x1)) / float(h * w)
        mixed_targets[i] = lam_adj * targets[i] + (1.0 - lam_adj) * targets[j]

    return out, mixed_targets
