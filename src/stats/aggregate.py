"""Aggregate performance and explainability results into publication-ready tables."""

from pathlib import Path
from typing import List
import pandas as pd


def format_mean_std(mean: float, std: float, decimals: int = 4) -> str:
    """Format mean +/- std string."""
    if pd.isna(mean):
        return "N/A"
    if pd.isna(std):
        return f"{mean:.{decimals}f}"
    return f"{mean:.{decimals}f} ± {std:.{decimals}f}"


def generate_summary_tables(
    perf_csv: str | Path = "results/performance.csv",
    explain_csv: str | Path = "results/explainability.csv",
    out_dir: str | Path = "results/tables",
) -> List[Path]:
    """Generate main performance, ablation, and ISIC 2019 tables in CSV and Markdown."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    generated: List[Path] = []

    if Path(perf_csv).exists():
        df = pd.read_csv(perf_csv)
        for split_name, fname in (("test", "table_main_test"), ("isic2019", "table_external_isic2019")):
            sub = df[df["split"] == split_name]
            if sub.empty:
                continue
            rows = []
            for (model, aug), grp in sub.groupby(["model", "aug"]):
                rows.append(
                    {
                        "model": model,
                        "aug": aug,
                        "n_seeds": len(grp),
                        "balanced_accuracy": format_mean_std(
                            grp["balanced_accuracy"].mean(), grp["balanced_accuracy"].std(ddof=1)
                        ),
                        "macro_f1": format_mean_std(
                            grp["macro_f1"].mean(), grp["macro_f1"].std(ddof=1)
                        ),
                        "mel_recall": format_mean_std(
                            grp["mel_recall"].mean(), grp["mel_recall"].std(ddof=1)
                        ),
                        "ece": format_mean_std(grp["ece"].mean(), grp["ece"].std(ddof=1)),
                        "macro_auc": format_mean_std(
                            grp["macro_auc"].mean(), grp["macro_auc"].std(ddof=1)
                        ),
                    }
                )
            t_df = pd.DataFrame(rows)
            csv_p = out / f"{fname}.csv"
            md_p = out / f"{fname}.md"
            t_df.to_csv(csv_p, index=False)
            t_df.to_markdown(md_p, index=False)
            generated.extend([csv_p, md_p])

    if Path(explain_csv).exists():
        edf = pd.read_csv(explain_csv)
        run_agg = edf.groupby(["model", "aug", "seed", "method", "target_type"], as_index=False)[
            ["energy_in_mask", "iou_thresh", "iou_topk", "pointing_game", "deletion_auc", "insertion_auc", "spearman_noise", "spearman_shift"]
        ].mean()
        rows = []
        for (model, aug, method, ttype), grp in run_agg.groupby(["model", "aug", "method", "target_type"]):
            rows.append(
                {
                    "model": model,
                    "aug": aug,
                    "method": method,
                    "target_type": ttype,
                    "n_seeds": len(grp),
                    "energy_in_mask": format_mean_std(grp["energy_in_mask"].mean(), grp["energy_in_mask"].std(ddof=1)),
                    "iou_topk": format_mean_std(grp["iou_topk"].mean(), grp["iou_topk"].std(ddof=1)),
                    "pointing_game": format_mean_std(grp["pointing_game"].mean(), grp["pointing_game"].std(ddof=1)),
                    "deletion_auc": format_mean_std(grp["deletion_auc"].mean(), grp["deletion_auc"].std(ddof=1)),
                    "insertion_auc": format_mean_std(grp["insertion_auc"].mean(), grp["insertion_auc"].std(ddof=1)),
                }
            )
        e_df = pd.DataFrame(rows)
        csv_p = out / "table_explainability.csv"
        md_p = out / "table_explainability.md"
        e_df.to_csv(csv_p, index=False)
        e_df.to_markdown(md_p, index=False)
        generated.extend([csv_p, md_p])

    return generated
