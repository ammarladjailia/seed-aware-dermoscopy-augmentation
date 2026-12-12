"""Alignment metrics between attribution maps and lesion segmentation masks."""

from typing import Dict
import numpy as np
from scipy.ndimage import binary_dilation


def compute_energy_in_mask(saliency: np.ndarray, mask: np.ndarray) -> float:
    """Fraction of total saliency mass falling inside the binary lesion mask."""
    sal = np.maximum(saliency.astype(np.float64), 0.0)
    m = (mask > 0.5).astype(np.float64)
    total = float(sal.sum())
    if total <= 1e-12:
        return 0.0
    return float((sal * m).sum() / total)


def compute_iou(pred_binary: np.ndarray, mask: np.ndarray) -> float:
    """Compute Intersection-over-Union between two binary masks."""
    p = pred_binary.astype(bool)
    m = mask > 0.5
    inter = float(np.logical_and(p, m).sum())
    union = float(np.logical_or(p, m).sum())
    if union <= 0.0:
        return 0.0
    return inter / union


def compute_topk_iou(saliency: np.ndarray, mask: np.ndarray) -> float:
    """Binarize top-k saliency pixels where k = area(mask), then compute IoU."""
    m = mask > 0.5
    k = int(m.sum())
    if k <= 0:
        return 0.0
    flat = saliency.ravel()
    if k >= flat.size:
        pred_bin = np.ones_like(m, dtype=bool)
    else:
        thresh = np.partition(flat, -k)[-k]
        pred_bin = saliency >= thresh
    return compute_iou(pred_bin, m)


def compute_pointing_game(
    saliency: np.ndarray,
    mask: np.ndarray,
    margin_px: int = 3,
) -> float:
    """Return 1.0 if maximum saliency pixel lies within margin_px of mask, else 0.0."""
    m = mask > 0.5
    if not m.any():
        return 0.0
    if margin_px > 0:
        y_grid, x_grid = np.ogrid[-margin_px : margin_px + 1, -margin_px : margin_px + 1]
        struct = (x_grid**2 + y_grid**2) <= margin_px**2
        m_dilated = binary_dilation(m, structure=struct)
    else:
        m_dilated = m
    max_idx = int(np.argmax(saliency))
    y_max, x_max = np.unravel_index(max_idx, saliency.shape)
    return 1.0 if bool(m_dilated[y_max, x_max]) else 0.0


def compute_alignment_metrics(
    saliency: np.ndarray,
    mask: np.ndarray,
    iou_threshold: float = 0.5,
    pointing_margin_px: int = 3,
) -> Dict[str, float]:
    """Compute all alignment metrics for one (saliency, mask) pair."""
    return {
        "energy_in_mask": compute_energy_in_mask(saliency, mask),
        "iou_thresh": compute_iou(saliency >= iou_threshold, mask),
        "iou_topk": compute_topk_iou(saliency, mask),
        "pointing_game": compute_pointing_game(saliency, mask, margin_px=pointing_margin_px),
    }
