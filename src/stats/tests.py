"""Paired statistical tests, multiple-comparison correction, effect sizes, and correlations."""

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import shapiro, spearmanr, ttest_rel, wilcoxon
from statsmodels.stats.multitest import multipletests


def bootstrap_mean_diff_ci(
    a: np.ndarray,
    b: np.ndarray,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> Tuple[float, float, float]:
    """Compute mean difference (a - b) and 95% bootstrap confidence interval."""
    diff = a - b
    mean_diff = float(np.mean(diff))
    if len(diff) < 2:
        return mean_diff, mean_diff, mean_diff
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=np.float64)
    n = len(diff)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boots[i] = np.mean(diff[idx])
    low = float(np.quantile(boots, alpha / 2.0))
    high = float(np.quantile(boots, 1.0 - alpha / 2.0))
    return mean_diff, low, high


def cohens_d_paired(a: np.ndarray, b: np.ndarray) -> float:
    """Compute paired Cohen's d effect size."""
    diff = a - b
    if len(diff) < 2:
        return 0.0
    sd = float(np.std(diff, ddof=1))
    if sd < 1e-12:
        return 0.0
    return float(np.mean(diff) / sd)


def paired_comparison(
    a: np.ndarray,
    b: np.ndarray,
) -> Dict[str, Any]:
    """Run paired Wilcoxon signed-rank test (or t-test if Shapiro-Wilk normality holds)."""
    diff = a - b
    n = len(diff)
    mean_diff, ci_low, ci_high = bootstrap_mean_diff_ci(a, b)
    d = cohens_d_paired(a, b)

    if n < 3 or np.allclose(diff, 0.0):
        return {
            "test_used": "none",
            "p_value": 1.0,
            "mean_diff": mean_diff,
            "ci95_low": ci_low,
            "ci95_high": ci_high,
            "cohens_d": d,
        }

    # Check normality when n >= 3
    _, p_norm = shapiro(diff)
    if p_norm > 0.05 and n >= 5:
        _, p_val = ttest_rel(a, b)
        test_name = "paired_ttest"
    else:
        try:
            _, p_val = wilcoxon(a, b, zero_method="wilcox")
            test_name = "wilcoxon"
        except ValueError:
            _, p_val = ttest_rel(a, b)
            test_name = "paired_ttest"

    return {
        "test_used": test_name,
        "p_value": float(p_val) if not np.isnan(p_val) else 1.0,
        "mean_diff": mean_diff,
        "ci95_low": ci_low,
        "ci95_high": ci_high,
        "cohens_d": d,
    }


def run_statistical_suite(
    perf_csv: str | Path = "results/performance.csv",
    explain_csv: str | Path = "results/explainability.csv",
    baseline_aug: str = "classic",
    correction_method: str = "holm",
    out_csv: str | Path = "results/stats_tests.csv",
    corr_json: str | Path = "results/correlations.json",
) -> None:
    """Compare each augmentation against baseline across seeds with multiple-testing correction."""
    rows: List[Dict[str, Any]] = []

    if Path(perf_csv).exists():
        pdf = pd.read_csv(perf_csv)
        test_df = pdf[pdf["split"] == "test"]
        for model, m_grp in test_df.groupby("model"):
            base_grp = m_grp[m_grp["aug"] == baseline_aug].set_index("seed")
            if base_grp.empty:
                continue
            for aug, a_grp in m_grp.groupby("aug"):
                if aug == baseline_aug:
                    continue
                a_idx = a_grp.set_index("seed")
                common_seeds = sorted(set(base_grp.index) & set(a_idx.index))
                if not common_seeds:
                    continue
                for metric in ("balanced_accuracy", "macro_f1", "mel_recall", "ece"):
                    vals_a = a_idx.loc[common_seeds, metric].to_numpy(dtype=float)
                    vals_b = base_grp.loc[common_seeds, metric].to_numpy(dtype=float)
                    res = paired_comparison(vals_a, vals_b)
                    rows.append(
                        {
                            "domain": "performance",
                            "model": model,
                            "aug": aug,
                            "baseline": baseline_aug,
                            "metric": metric,
                            "n_seeds": len(common_seeds),
                            **res,
                        }
                    )

    if Path(explain_csv).exists():
        edf = pd.read_csv(explain_csv)
        pred_df = edf[edf["target_type"] == "predicted"]
        run_means = pred_df.groupby(["model", "aug", "seed", "method"], as_index=False)[
            ["energy_in_mask", "iou_topk", "deletion_auc", "insertion_auc"]
        ].mean()
        for (model, method), m_grp in run_means.groupby(["model", "method"]):
            base_grp = m_grp[m_grp["aug"] == baseline_aug].set_index("seed")
            if base_grp.empty:
                continue
            for aug, a_grp in m_grp.groupby("aug"):
                if aug == baseline_aug:
                    continue
                a_idx = a_grp.set_index("seed")
                common_seeds = sorted(set(base_grp.index) & set(a_idx.index))
                if not common_seeds:
                    continue
                for metric in ("energy_in_mask", "iou_topk", "deletion_auc", "insertion_auc"):
                    vals_a = a_idx.loc[common_seeds, metric].to_numpy(dtype=float)
                    vals_b = base_grp.loc[common_seeds, metric].to_numpy(dtype=float)
                    res = paired_comparison(vals_a, vals_b)
                    rows.append(
                        {
                            "domain": f"explain_{method}",
                            "model": model,
                            "aug": aug,
                            "baseline": baseline_aug,
                            "metric": metric,
                            "n_seeds": len(common_seeds),
                            **res,
                        }
                    )

    out_df = pd.DataFrame(rows)
    if not out_df.empty:
        # Apply Holm / BH correction per (domain, model, metric) family
        out_df["p_adjusted"] = 1.0
        out_df["significant_05"] = False
        for (_, _, _), idx in out_df.groupby(["domain", "model", "metric"]).groups.items():
            pvals = out_df.loc[idx, "p_value"].to_numpy(dtype=float)
            reject, p_adj, _, _ = multipletests(pvals, alpha=0.05, method=correction_method)
            out_df.loc[idx, "p_adjusted"] = p_adj
            out_df.loc[idx, "significant_05"] = reject
        Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
        out_df.to_csv(out_csv, index=False)

    # Spearman correlations between alignment and performance / calibration across runs
    corrs: Dict[str, Any] = {}
    if Path(perf_csv).exists() and Path(explain_csv).exists():
        pdf = pd.read_csv(perf_csv)
        test_df = pdf[pdf["split"] == "test"]
        edf = pd.read_csv(explain_csv)
        pred_df = edf[edf["target_type"] == "predicted"]
        e_run = pred_df.groupby(["run_name"], as_index=False)[["energy_in_mask", "iou_topk"]].mean()
        merged = test_df.merge(e_run, on="run_name", how="inner")
        if len(merged) >= 3:
            for align_m in ("energy_in_mask", "iou_topk"):
                for perf_m in ("macro_f1", "balanced_accuracy", "ece"):
                    rho, pval = spearmanr(merged[align_m], merged[perf_m], nan_policy="omit")
                    corrs[f"{align_m}_vs_{perf_m}"] = {
                        "spearman_rho": None if np.isnan(rho) else float(rho),
                        "p_value": None if np.isnan(pval) else float(pval),
                        "n_runs": int(len(merged)),
                    }
    Path(corr_json).parent.mkdir(parents=True, exist_ok=True)
    with open(corr_json, "w", encoding="utf-8") as f:
        json.dump(corrs, f, indent=2)
