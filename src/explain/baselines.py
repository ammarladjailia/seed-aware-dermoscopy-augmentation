"""Reference XAI baselines (random smoothed, central Gaussian prior, Sobel edges) and area lift."""

from typing import Dict, Iterable, Tuple
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter

from src.explain.attribution import normalize_saliency_map


def fit_central_prior_sigmas(
    masks: Iterable[np.ndarray],
    image_size: int = 224,
) -> Tuple[float, float]:
    """Fit isotropic/anisotropic Gaussian sigmas (sigma_y, sigma_x) from training lesion masks."""
    cy = (image_size - 1) / 2.0
    cx = (image_size - 1) / 2.0
    yy, xx = np.mgrid[0:image_size, 0:image_size]
    dy2 = (yy - cy) ** 2
    dx2 = (xx - cx) ** 2

    sum_w = 0.0
    sum_dy2 = 0.0
    sum_dx2 = 0.0
    for m in masks:
        mf = (m > 0.5).astype(np.float64)
        w = float(mf.sum())
        if w <= 0.0:
            continue
        sum_w += w
        sum_dy2 += float((mf * dy2).sum())
        sum_dx2 += float((mf * dx2).sum())

    if sum_w <= 0.0:
        return image_size / 4.0, image_size / 4.0
    sigma_y = float(np.sqrt(sum_dy2 / sum_w))
    sigma_x = float(np.sqrt(sum_dx2 / sum_w))
    return max(sigma_y, 1.0), max(sigma_x, 1.0)


def make_central_prior_map(
    image_size: int = 224,
    sigma_y: float = 56.0,
    sigma_x: float = 56.0,
) -> np.ndarray:
    """Generate a normalized [0, 1] 2D Gaussian map centered on the image."""
    cy = (image_size - 1) / 2.0
    cx = (image_size - 1) / 2.0
    yy, xx = np.mgrid[0:image_size, 0:image_size]
    g = np.exp(-0.5 * (((yy - cy) / sigma_y) ** 2 + ((xx - cx) / sigma_x) ** 2))
    return normalize_saliency_map(g.astype(np.float32), image_size=image_size)


def make_random_smoothed_map(
    image_size: int = 224,
    sigma: float = 10.0,
    seed: int = 0,
) -> np.ndarray:
    """Generate a normalized [0, 1] Gaussian-smoothed uniform random saliency map."""
    rng = np.random.default_rng(seed)
    noise = rng.random((image_size, image_size), dtype=np.float32)
    smoothed = gaussian_filter(noise, sigma=sigma)
    return normalize_saliency_map(smoothed, image_size=image_size)


def make_sobel_edge_map(rgb_uint8: np.ndarray, image_size: int = 224) -> np.ndarray:
    """Generate a normalized [0, 1] Sobel gradient magnitude saliency map."""
    gray = cv2.cvtColor(rgb_uint8, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    return normalize_saliency_map(mag, image_size=image_size)


def compute_energy_lift(energy_in_mask: float, mask: np.ndarray) -> float:
    """Normalize energy_in_mask by lesion area fraction (1.0 = uniform map baseline)."""
    m = mask > 0.5
    area_ratio = float(m.mean())
    if area_ratio <= 1e-8:
        return float("nan")
    return float(energy_in_mask / area_ratio)


def compute_baseline_alignment_summary(
    mask: np.ndarray,
    central_prior: np.ndarray,
    random_map: np.ndarray,
    sobel_map: np.ndarray,
) -> Dict[str, float]:
    """Helper returning mask area ratio for diagnostics."""
    return {"mask_area_ratio": float((mask > 0.5).mean())}
