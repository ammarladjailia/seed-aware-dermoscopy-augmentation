"""Milestone 2 tests: loss, sampler, metrics, calibration, and reproducibility."""

import numpy as np
import pytest
import torch

from tests.conftest import requires_ham
from src.eval.calibration import apply_temperature_scaling, compute_brier_score, compute_ece, fit_temperature
from src.eval.metrics import compute_classification_metrics
from src.train.losses import SoftTargetCrossEntropy
from src.train.sampler import build_weighted_sampler
from src.train.trainer import run_training
from src.utils.config import load_run_configs


def test_soft_target_cross_entropy_and_sampler() -> None:
    """Verify soft cross-entropy loss and inverse-frequency sampler behavior."""
    logits = torch.tensor([[2.0, 0.5, -1.0], [0.1, 1.5, 0.2]])
    targets = torch.tensor([[0.7, 0.3, 0.0], [0.0, 1.0, 0.0]])
    loss_fn = SoftTargetCrossEntropy()
    loss = loss_fn(logits, targets)
    assert torch.isfinite(loss) and loss.item() > 0.0

    labels = np.array([0] * 100 + [1] * 10 + [2] * 10)
    sampler = build_weighted_sampler(labels, num_classes=3, seed=0)
    drawn = np.array([labels[i] for i in list(sampler)])
    # Minority classes should be oversampled roughly comparably to class 0
    assert (drawn == 1).sum() > 20
    assert (drawn == 2).sum() > 20


def test_metrics_and_calibration_bounds() -> None:
    """Verify classification and calibration metrics return valid bounded values."""
    probs = np.array([[0.9, 0.05, 0.05], [0.1, 0.8, 0.1], [0.2, 0.2, 0.6]])
    labels = np.array([0, 1, 2])
    m = compute_classification_metrics(probs, labels, ["a", "b", "c"], ece_bins=15)
    assert m["accuracy"] == pytest.approx(1.0)
    assert m["macro_f1"] == pytest.approx(1.0)
    assert 0.0 <= m["ece"] <= 1.0
    brier = compute_brier_score(probs, labels, 3)
    assert 0.0 <= brier <= 2.0

    logits = np.array([[4.0, 1.0, 0.0], [0.0, 4.0, 1.0], [1.0, 0.0, 4.0]])
    t_opt = fit_temperature(logits, labels)
    assert 0.05 <= t_opt <= 20.0
    cal_probs = apply_temperature_scaling(logits, t_opt)
    assert np.allclose(cal_probs.sum(axis=1), 1.0, atol=1e-6)


@requires_ham
def test_debug_training_reproducibility(tmp_path) -> None:
    """Verify two debug runs with the same seed produce identical validation metrics."""
    cfg1 = load_run_configs("resnet50", "none")
    cfg2 = load_run_configs("resnet50", "none")
    cfg1["train"]["paths"]["runs_dir"] = str(tmp_path / "r1")
    cfg2["train"]["paths"]["runs_dir"] = str(tmp_path / "r2")

    d1 = run_training(cfg1, seed=0, debug=True, resume=False)
    d2 = run_training(cfg2, seed=0, debug=True, resume=False)

    import json
    with open(d1 / "metrics.json", "r", encoding="utf-8") as f1, open(
        d2 / "metrics.json", "r", encoding="utf-8"
    ) as f2:
        m1 = json.load(f1)["val"]
        m2 = json.load(f2)["val"]

    assert m1["macro_f1"] == pytest.approx(m2["macro_f1"], abs=1e-4)
    assert m1["balanced_accuracy"] == pytest.approx(m2["balanced_accuracy"], abs=1e-4)
