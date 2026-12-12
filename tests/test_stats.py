"""Tests for statistical tests, aggregation tables, and ISIC 2019 deduplication."""

import numpy as np
import pandas as pd
import pytest

from tests.conftest import requires_isic
from src.eval.external import load_isic2019_dataframe
from src.eval.metrics import compute_classification_metrics
from src.stats.cluster_bootstrap import (
    compute_bootstrap_metrics_for_run,
    generate_cluster_weights,
    summarize_paired_bootstrap,
    summarize_paired_bootstrap_across_seeds,
)
from src.stats.tests import bootstrap_mean_diff_ci, cohens_d_paired, paired_comparison
from src.utils.config import load_yaml


def test_paired_comparison_and_effect_size() -> None:
    """Verify paired statistical comparison and bootstrap CI output structure."""
    a = np.array([0.80, 0.82, 0.81, 0.84, 0.79])
    b = np.array([0.72, 0.75, 0.73, 0.74, 0.71])
    res = paired_comparison(a, b)
    assert res["mean_diff"] == pytest.approx(0.082, abs=1e-6)
    assert res["ci95_low"] > 0.0
    assert res["cohens_d"] > 1.0
    assert 0.0 <= res["p_value"] <= 1.0

    m, lo, hi = bootstrap_mean_diff_ci(a, b)
    assert lo <= m <= hi


@requires_isic
def test_isic2019_loader_and_deduplication() -> None:
    """Verify ISIC 2019 maps 7 classes, excludes SCC/UNK, and removes HAM10000 duplicates."""
    data_cfg = load_yaml("configs/data.yaml")
    df, stats = load_isic2019_dataframe(data_cfg, data_cfg["ham10000"]["metadata_csv"])
    assert stats["excluded_scc_unk"] > 0
    assert stats["ham_duplicates_removed"] > 0
    assert set(df["dx"].unique()).issubset(set(data_cfg["ham10000"]["classes"]))

    ham_ids = set(pd.read_csv(data_cfg["ham10000"]["metadata_csv"])["image_id"])
    assert len(set(df["image_id"]) & ham_ids) == 0


def test_cluster_bootstrap_exact_match_and_paired_summary() -> None:
    """Verify vectorized cluster bootstrap matches compute_classification_metrics and weighted AUC."""
    from sklearn.metrics import f1_score, roc_auc_score

    rng = np.random.default_rng(42)
    n, c = 120, 7
    classes = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
    logits = rng.normal(size=(n, c))
    probs = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    # Introduce ties to test tie handling
    probs[:4, :] = probs[0, :]
    labels = rng.integers(0, c, size=n)
    clusters = np.array([f"L{i // 2}" for i in range(n)])

    W, img_c, n_cl = generate_cluster_weights(clusters, n_boot=50, seed=7)
    assert n_cl == 60
    assert W.shape == (50, 60)

    point, boot = compute_bootstrap_metrics_for_run(probs, labels, img_c, W, classes, ece_bins=15, include_auc=True)
    ref = compute_classification_metrics(probs, labels, classes, ece_bins=15)

    for k in ("accuracy", "balanced_accuracy", "macro_f1", "mel_recall", "ece", "brier", "macro_auc"):
        assert point[k] == pytest.approx(ref[k], abs=1e-6), f"Mismatch on {k}"

    # Check bootstrap draw b=0 against sample_weight sklearn metrics
    w0 = W[0, img_c]
    preds = probs.argmax(axis=1)
    assert boot["macro_f1"][0] == pytest.approx(f1_score(labels, preds, average="macro", sample_weight=w0), abs=1e-6)
    mel_auc0 = roc_auc_score((labels == 4).astype(int), probs[:, 4], sample_weight=w0)
    assert boot["mel_auc"][0] == pytest.approx(mel_auc0, abs=1e-6)

    # Paired summary
    s = summarize_paired_bootstrap(point["macro_f1"], point["macro_f1"] - 0.05, boot["macro_f1"], boot["macro_f1"] - 0.05)
    assert s["delta"] == pytest.approx(0.05, abs=1e-6)
    assert s["IC95_low"] == pytest.approx(0.05, abs=1e-6)
    assert s["p_brut"] < 0.05

    # Across-seeds paired summary
    s_seeds = summarize_paired_bootstrap_across_seeds(
        [point, point],
        [boot, boot],
        [{"macro_f1": point["macro_f1"] - 0.05}] * 2,
        [{"macro_f1": boot["macro_f1"] - 0.05}] * 2,
        "macro_f1",
    )
    assert s_seeds["delta"] == pytest.approx(0.05, abs=1e-6)
    assert s_seeds["IC95_low"] == pytest.approx(0.05, abs=1e-6)
    assert s_seeds["p_brut"] < 0.05


def test_hierarchical_bootstrap_includes_seed_variance() -> None:
    """Seed-level noise must widen the CI relative to lesion-only resampling."""
    from src.stats.cluster_bootstrap import generate_seed_indices, summarize_hierarchical_bootstrap

    rng = np.random.default_rng(0)
    n_boot, n_seeds = 4000, 5
    seed_effects = np.array([0.10, -0.08, 0.06, -0.05, 0.02])  # large between-seed spread, mean 0.01
    bt_a = [{"m": 0.5 + e + rng.normal(0, 0.002, n_boot)} for e in seed_effects]
    bt_b = [{"m": 0.5 + rng.normal(0, 0.002, n_boot)} for _ in range(n_seeds)]
    pt_a = [{"m": 0.5 + e} for e in seed_effects]
    pt_b = [{"m": 0.5} for _ in range(n_seeds)]

    lesion_only = summarize_paired_bootstrap_across_seeds(pt_a, bt_a, pt_b, bt_b, "m")
    idx = generate_seed_indices(n_seeds, n_boot, seed=1)
    hier = summarize_hierarchical_bootstrap(pt_a, bt_a, pt_b, bt_b, "m", idx)

    assert hier["delta"] == pytest.approx(lesion_only["delta"])
    assert lesion_only["p_brut"] < 0.01  # spuriously "significant" without seed variance
    assert hier["p_brut"] > 0.3
    assert (hier["IC95_high"] - hier["IC95_low"]) > 5 * (lesion_only["IC95_high"] - lesion_only["IC95_low"])


def test_hierarchical_bootstrap_identity_seed_indices_matches_lesion_only() -> None:
    """With every replicate using all seeds once, the hierarchical result equals the lesion-only one."""
    from src.stats.cluster_bootstrap import summarize_hierarchical_bootstrap

    rng = np.random.default_rng(1)
    n_boot, n_seeds = 500, 3
    bt_a = [{"m": rng.normal(0.6, 0.01, n_boot)} for _ in range(n_seeds)]
    bt_b = [{"m": rng.normal(0.58, 0.01, n_boot)} for _ in range(n_seeds)]
    pt_a = [{"m": 0.6}] * n_seeds
    pt_b = [{"m": 0.58}] * n_seeds
    idx = np.tile(np.arange(n_seeds), (n_boot, 1))
    hier = summarize_hierarchical_bootstrap(pt_a, bt_a, pt_b, bt_b, "m", idx)
    ref = summarize_paired_bootstrap_across_seeds(pt_a, bt_a, pt_b, bt_b, "m")
    assert hier["IC95_low"] == pytest.approx(ref["IC95_low"])
    assert hier["p_brut"] == pytest.approx(ref["p_brut"])


def test_exploratory_compare_resamples_three_seeds_uniformly(monkeypatch) -> None:
    """With fewer seeds than the shared seed-index matrix, every seed must be drawn equally often."""
    import scripts.run_hierarchical_exploratory as rhe

    captured = {}
    real = rhe.summarize_hierarchical_bootstrap

    def spy(*args, **kwargs):
        captured["idx"] = args[5]
        return real(*args, **kwargs)

    monkeypatch.setattr(rhe, "summarize_hierarchical_bootstrap", spy)
    rng = np.random.default_rng(0)
    pts = [{"m": float(v)} for v in rng.normal(size=3)]
    bts = [{"m": rng.normal(size=4000)} for _ in range(3)]
    rhe._compare(pts, bts, pts, bts, "m", rhe.generate_seed_indices(5, 4000, seed=1))
    idx = captured["idx"]
    assert idx.shape == (4000, 3)
    freqs = np.bincount(idx.ravel(), minlength=3) / idx.size
    assert np.allclose(freqs, 1 / 3, atol=0.02)
