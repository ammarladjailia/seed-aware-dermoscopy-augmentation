"""Explanation robustness under small Gaussian noise and spatial translation."""

from typing import Any, Dict
import numpy as np
from scipy.stats import spearmanr
import torch
import torch.nn as nn

from src.explain.attribution import generate_attribution_maps


def compute_spearman_map_corr(map_a: np.ndarray, map_b: np.ndarray) -> float:
    """Compute Spearman rank correlation between two 2D saliency maps."""
    a = map_a.ravel()
    b = map_b.ravel()
    if np.std(a) < 1e-8 or np.std(b) < 1e-8:
        return 0.0
    corr, _ = spearmanr(a, b)
    return 0.0 if np.isnan(corr) else float(corr)


def compute_robustness_metrics(
    model: nn.Module,
    model_cfg: Dict[str, Any],
    image: torch.Tensor,
    base_saliency: np.ndarray,
    target_class: int,
    method: str,
    device: torch.device,
    noise_sigma: float = 0.01,
    shift_px: int = 8,
    image_size: int = 224,
    seed: int = 0,
) -> Dict[str, float]:
    """Measure saliency Spearman stability under Gaussian noise and ±shift_px translation."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    noise = torch.randn(image.shape, generator=gen) * noise_sigma
    noisy_img = (image + noise).unsqueeze(0).to(device)
    noisy_sal = generate_attribution_maps(
        model, model_cfg, noisy_img, [target_class], method=method, image_size=image_size
    )[0]
    corr_noise = compute_spearman_map_corr(base_saliency, noisy_sal)

    # Spatial shift (+shift_px, +shift_px) and align map back for valid interior comparison
    shifted_img = torch.roll(image, shifts=(shift_px, shift_px), dims=(1, 2)).unsqueeze(0).to(device)
    shifted_sal = generate_attribution_maps(
        model, model_cfg, shifted_img, [target_class], method=method, image_size=image_size
    )[0]
    unshifted_sal = np.roll(shifted_sal, shift=(-shift_px, -shift_px), axis=(0, 1))
    corr_shift = compute_spearman_map_corr(base_saliency, unshifted_sal)

    return {
        "spearman_noise": corr_noise,
        "spearman_shift": corr_shift,
    }
