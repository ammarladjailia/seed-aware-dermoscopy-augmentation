"""Classification metrics computation and CSV aggregation."""

from pathlib import Path
from typing import Any, Dict, List
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)

from src.eval.calibration import compute_brier_score, compute_ece


def compute_classification_metrics(
    probs: np.ndarray,
    labels: np.ndarray,
    class_names: List[str],
    ece_bins: int = 15,
) -> Dict[str, Any]:
    """Compute full suite of classification and calibration metrics."""
    num_classes = len(class_names)
    preds = probs.argmax(axis=1)

    acc = float(accuracy_score(labels, preds))
    bal_acc = float(balanced_accuracy_score(labels, preds))
    macro_f1 = float(f1_score(labels, preds, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(labels, preds, average="weighted", zero_division=0))

    prec, rec, f1_per, support = precision_recall_fscore_support(
        labels, preds, labels=list(range(num_classes)), zero_division=0
    )

    per_class: Dict[str, Dict[str, float]] = {}
    auc_values: List[float] = []
    for idx, cname in enumerate(class_names):
        y_bin = (labels == idx).astype(int)
        if y_bin.sum() > 0 and y_bin.sum() < len(y_bin):
            auc_val = float(roc_auc_score(y_bin, probs[:, idx]))
            auc_values.append(auc_val)
        else:
            auc_val = float("nan")
        per_class[cname] = {
            "precision": float(prec[idx]),
            "recall": float(rec[idx]),
            "f1": float(f1_per[idx]),
            "auc_ovr": auc_val,
            "support": int(support[idx]),
        }

    macro_auc = float(np.nanmean(auc_values)) if auc_values else float("nan")
    cm = confusion_matrix(labels, preds, labels=list(range(num_classes))).tolist()
    cal = compute_ece(probs, labels, n_bins=ece_bins)
    brier = compute_brier_score(probs, labels, num_classes)

    return {
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "macro_auc": macro_auc,
        "ece": cal["ece"],
        "brier": brier,
        "calibration": cal,
        "per_class": per_class,
        "confusion_matrix": cm,
        "mel_recall": per_class.get("mel", {}).get("recall", float("nan")),
        "mel_precision": per_class.get("mel", {}).get("precision", float("nan")),
        "mel_auc": per_class.get("mel", {}).get("auc_ovr", float("nan")),
    }


def flatten_metrics_row(
    run_name: str,
    model_name: str,
    aug_name: str,
    seed: int,
    dataset_split: str,
    metrics: Dict[str, Any],
) -> Dict[str, Any]:
    """Flatten nested metrics dictionary into a single tabular row."""
    row: Dict[str, Any] = {
        "run_name": run_name,
        "model": model_name,
        "aug": aug_name,
        "seed": int(seed),
        "split": dataset_split,
        "accuracy": metrics["accuracy"],
        "balanced_accuracy": metrics["balanced_accuracy"],
        "macro_f1": metrics["macro_f1"],
        "weighted_f1": metrics["weighted_f1"],
        "macro_auc": metrics["macro_auc"],
        "ece": metrics["ece"],
        "brier": metrics["brier"],
        "mel_recall": metrics["mel_recall"],
        "mel_precision": metrics["mel_precision"],
        "mel_auc": metrics["mel_auc"],
    }
    for cname, cvals in metrics["per_class"].items():
        row[f"{cname}_recall"] = cvals["recall"]
        row[f"{cname}_precision"] = cvals["precision"]
        row[f"{cname}_f1"] = cvals["f1"]
        row[f"{cname}_auc"] = cvals["auc_ovr"]
    return row


def upsert_performance_csv(
    row: Dict[str, Any],
    perf_csv: str | Path = "results/performance.csv",
    summary_csv: str | Path = "results/performance_summary.csv",
) -> None:
    """Append or update a run row in performance.csv and regenerate summary CSV."""
    perf_path = Path(perf_csv)
    perf_path.parent.mkdir(parents=True, exist_ok=True)
    new_df = pd.DataFrame([row])
    if perf_path.exists():
        old_df = pd.read_csv(perf_path)
        mask = (old_df["run_name"] == row["run_name"]) & (old_df["split"] == row["split"])
        old_df = old_df[~mask]
        df = pd.concat([old_df, new_df], ignore_index=True)
    else:
        df = new_df
    df.to_csv(perf_path, index=False)

    numeric_cols = [
        c
        for c in df.columns
        if c not in {"run_name", "model", "aug", "seed", "split"}
        and pd.api.types.is_numeric_dtype(df[c])
    ]
    grouped = df.groupby(["model", "aug", "split"], as_index=False)
    agg_rows: List[Dict[str, Any]] = []
    for (m, a, s), grp in grouped:
        out_r: Dict[str, Any] = {"model": m, "aug": a, "split": s, "n_seeds": len(grp)}
        for col in numeric_cols:
            out_r[f"{col}_mean"] = float(grp[col].mean())
            out_r[f"{col}_std"] = float(grp[col].std(ddof=1)) if len(grp) > 1 else 0.0
        agg_rows.append(out_r)
    pd.DataFrame(agg_rows).to_csv(summary_csv, index=False)
