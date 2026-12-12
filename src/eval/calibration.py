"""Calibration metrics (ECE, Brier score) and post-hoc Temperature Scaling."""

from typing import Any, Dict, List
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, softmax


def compute_ece(
    probs: np.ndarray,
    labels: np.ndarray,
    n_bins: int = 15,
) -> Dict[str, Any]:
    """Compute top-label ECE and reliability diagram bin statistics."""
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    accuracies = (predictions == labels).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_acc: List[float] = []
    bin_conf: List[float] = []
    bin_counts: List[int] = []

    ece = 0.0
    n = len(labels)
    for i in range(n_bins):
        low, high = bin_edges[i], bin_edges[i + 1]
        if i == 0:
            mask = (confidences >= low) & (confidences <= high)
        else:
            mask = (confidences > low) & (confidences <= high)
        count = int(mask.sum())
        bin_counts.append(count)
        if count > 0:
            acc_i = float(accuracies[mask].mean())
            conf_i = float(confidences[mask].mean())
            ece += (count / n) * abs(acc_i - conf_i)
        else:
            acc_i = 0.0
            conf_i = 0.0
        bin_acc.append(acc_i)
        bin_conf.append(conf_i)

    return {
        "ece": float(ece),
        "n_bins": int(n_bins),
        "bin_edges": bin_edges.tolist(),
        "bin_acc": bin_acc,
        "bin_conf": bin_conf,
        "bin_counts": bin_counts,
    }


def compute_brier_score(
    probs: np.ndarray,
    labels: np.ndarray,
    num_classes: int,
) -> float:
    """Compute multi-class Brier score."""
    one_hot = np.zeros((len(labels), num_classes), dtype=np.float64)
    one_hot[np.arange(len(labels)), labels] = 1.0
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    """Fit a scalar temperature T > 0 on validation logits by minimizing NLL."""
    logits_f64 = logits.astype(np.float64, copy=False)
    idx = np.arange(len(labels))

    def _nll(log_t: float) -> float:
        temp = float(np.exp(log_t))
        scaled = logits_f64 / temp
        log_p = log_softmax(scaled, axis=-1)
        return float(-np.mean(log_p[idx, labels]))

    res = minimize_scalar(_nll, bounds=(np.log(0.05), np.log(20.0)), method="bounded")
    return float(np.exp(res.x))


def apply_temperature_scaling(logits: np.ndarray, temperature: float) -> np.ndarray:
    """Return calibrated probabilities softmax(logits / T)."""
    temp = max(float(temperature), 1e-6)
    return softmax(logits.astype(np.float64) / temp, axis=-1)
