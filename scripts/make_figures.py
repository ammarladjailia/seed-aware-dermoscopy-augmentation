"""Generate all publication figures (PDF & PNG 300 dpi) and summary tables."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.stats.aggregate import generate_summary_tables
from src.stats.tests import run_statistical_suite


def _save_fig(fig: plt.Figure, out_dir: Path, name: str) -> None:
    fig.tight_layout()
    fig.savefig(out_dir / f"{name}.png", dpi=300)
    fig.savefig(out_dir / f"{name}.pdf", dpi=300)
    plt.close(fig)


def plot_alignment_boxplots(explain_csv: Path, fig_dir: Path) -> None:
    """Plot energy_in_mask and iou_topk boxplots across augmentation configurations."""
    if not explain_csv.exists():
        return
    df = pd.read_csv(explain_csv)
    df = df[(df["target_type"] == "predicted") & (df["has_mask"] == True)]
    if df.empty:
        return

    for metric, ylabel in (("energy_in_mask", "Energy in Lesion Mask"), ("iou_topk", "Top-k IoU")):
        fig, ax = plt.subplots(figsize=(10, 4.5))
        augs = sorted(df["aug"].unique())
        data = [df[df["aug"] == a][metric].dropna().to_numpy() for a in augs]
        ax.boxplot(data, tick_labels=augs, patch_artist=True)
        ax.set_ylabel(ylabel)
        ax.set_title(f"{ylabel} across Augmentations")
        ax.tick_params(axis="x", rotation=35)
        ax.grid(axis="y", alpha=0.3)
        _save_fig(fig, fig_dir, f"fig_alignment_{metric}")


def plot_shortcuts_bar(shortcuts_csv: Path, fig_dir: Path) -> None:
    """Plot performance under original vs lesion_masked vs background_only interventions."""
    if not shortcuts_csv.exists():
        return
    df = pd.read_csv(shortcuts_csv)
    if df.empty:
        return
    agg = df.groupby(["aug", "mode"], as_index=False)["macro_f1"].mean()
    pivot = agg.pivot(index="aug", columns="mode", values="macro_f1")
    fig, ax = plt.subplots(figsize=(10, 4.5))
    pivot.plot(kind="bar", ax=ax)
    ax.set_ylabel("Macro-F1")
    ax.set_title("Shortcut Test: Original vs Lesion Masked vs Background Only")
    ax.tick_params(axis="x", rotation=35)
    ax.grid(axis="y", alpha=0.3)
    _save_fig(fig, fig_dir, "fig_shortcuts_macro_f1")


def plot_performance_bar(perf_csv: Path, fig_dir: Path) -> None:
    """Plot test Macro-F1 and ECE across augmentations."""
    if not perf_csv.exists():
        return
    df = pd.read_csv(perf_csv)
    test_df = df[df["split"] == "test"]
    if test_df.empty:
        return
    for metric, title in (("macro_f1", "Test Macro-F1"), ("ece", "Test ECE (15 bins)")):
        agg = test_df.groupby(["aug", "model"])[metric].agg(["mean", "std"]).unstack("model")
        fig, ax = plt.subplots(figsize=(10, 4.5))
        agg["mean"].plot(kind="bar", yerr=agg["std"].fillna(0.0), capsize=3, ax=ax)
        ax.set_ylabel(metric)
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=35)
        ax.grid(axis="y", alpha=0.3)
        _save_fig(fig, fig_dir, f"fig_perf_{metric}")


def plot_reliability_diagrams(runs_dir: Path, fig_dir: Path, max_runs: int = 6) -> None:
    """Plot calibration reliability diagrams from saved test calibration bins."""
    metric_files = sorted(runs_dir.glob("*__seed0/metrics.json"))
    if not metric_files:
        return
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], "k--", label="Perfect calibration")
    plotted = 0
    for mf in metric_files:
        with open(mf, "r", encoding="utf-8") as f:
            data = json.load(f)
        if "test" not in data or "calibration" not in data["test"]:
            continue
        cal = data["test"]["calibration"]
        counts = np.array(cal["bin_counts"])
        valid = counts > 0
        confs = np.array(cal["bin_conf"])[valid]
        accs = np.array(cal["bin_acc"])[valid]
        label = f"{data.get('aug', mf.parent.name)} (ECE={data['test']['ece']:.3f})"
        ax.plot(confs, accs, marker="o", label=label)
        plotted += 1
        if plotted >= max_runs:
            break
    if plotted == 0:
        plt.close(fig)
        return
    ax.set_xlabel("Mean Predicted Confidence")
    ax.set_ylabel("Empirical Accuracy")
    ax.set_title("Reliability Diagram (Test Split, Seed 0)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    _save_fig(fig, fig_dir, "fig_reliability_diagrams")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate statistics, tables, and 300dpi figures")
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument("--figures-dir", type=str, default="figures")
    parser.add_argument("--baseline-aug", type=str, default="classic")
    args = parser.parse_args()

    res_dir = Path(args.results_dir)
    fig_dir = Path(args.figures_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    perf_csv = res_dir / "performance.csv"
    explain_csv = res_dir / "explainability.csv"
    shortcuts_csv = res_dir / "shortcuts.csv"

    generate_summary_tables(perf_csv, explain_csv, out_dir=res_dir / "tables")
    run_statistical_suite(
        perf_csv=perf_csv,
        explain_csv=explain_csv,
        baseline_aug=args.baseline_aug,
        out_csv=res_dir / "stats_tests.csv",
        corr_json=res_dir / "correlations.json",
    )

    plot_performance_bar(perf_csv, fig_dir)
    plot_alignment_boxplots(explain_csv, fig_dir)
    plot_shortcuts_bar(shortcuts_csv, fig_dir)
    plot_reliability_diagrams(Path("runs"), fig_dir)
    print(f"Tables and figures generated in {res_dir / 'tables'} and {fig_dir}")


if __name__ == "__main__":
    main()
