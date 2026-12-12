"""LaTeX table for revision blocks 2-3 (run after scripts/run_revision_stats.py).

Writes Article_journal/tables/tab_revision_controls.tex: ISIC 2019 Dedup paired differences (5 seeds) for the
patch-size-matched control and guided_lesionpaste, per backbone, with the number of positive seeds.
Markers: dagger = significant under the seed x lesion bootstrap (BH); double dagger = also under seed-level t-tests (BH).
"""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODELS = ("resnet50", "efficientnet_b0", "deit_small")
METRIC = {"macro_f1": "Macro-F1", "balanced_accuracy": "Bal.\\ Acc.", "mel_recall": "Mel.\\ Recall", "ece": "ECE"}
SHORT = {"guided": "\\texttt{guided}", "classic": "\\texttt{classic}", "cutout_cutmix": "\\texttt{cutout\\_cutmix}",
         "cutout_cutmix_patch_matched": "\\texttt{patch\\_matched}", "guided_lesionpaste": "\\texttt{lesionpaste}"}
ROWS = (
    ("guided", "classic", ("macro_f1",)),
    ("cutout_cutmix_patch_matched", "classic", ("macro_f1",)),
    ("cutout_cutmix_patch_matched", "guided", ("macro_f1", "balanced_accuracy", "mel_recall")),
    ("guided_lesionpaste", "classic", ("macro_f1",)),
    ("guided_lesionpaste", "guided", ("macro_f1", "balanced_accuracy", "ece")),
    ("guided_lesionpaste", "cutout_cutmix", ("macro_f1", "balanced_accuracy", "ece")),
)


def cell(r: pd.Series) -> str:
    mark = "^{\\ddagger}" if r["seed_ttest_p_adj"] < 0.05 else ("^{\\dagger}" if r["hier_paired_p_adj"] < 0.05 else "")
    v = f"{r['delta']:+.3f}" if abs(r["delta"]) >= 5e-4 else "0.000"
    return f"${v}{mark}$ ({int(r['seeds_positive'])}/5)"


def main() -> None:
    p5 = pd.read_csv(ROOT / "results_v2/phase4/patch_control_stats_hierarchical_5seeds.csv")
    lp = pd.read_csv(ROOT / "results_v2/phase4/lesionpaste_stats_hierarchical.csv")
    d = pd.concat([p5, lp], ignore_index=True)
    d = d[d["domain"] == "isic2019_dedup"].drop_duplicates(["model", "aug", "comparator", "metric"])
    lines = ["\\begin{tabular}{llccc}", "\\toprule",
             "\\textbf{Comparison} & \\textbf{Metric} & \\textbf{ResNet-50} & \\textbf{EfficientNet-B0} & \\textbf{DeiT-Small} \\\\",
             "\\midrule"]
    for i, (a, b, metrics) in enumerate(ROWS):
        if i in (3,):
            lines.append("\\midrule")
        for j, m in enumerate(metrics):
            label = f"{SHORT[a]} $-$ {SHORT[b]}" if j == 0 else ""
            cells = []
            for mod in MODELS:
                r = d[(d.model == mod) & (d.aug == a) & (d.comparator == b) & (d.metric == m)]
                cells.append(cell(r.iloc[0]) if len(r) else "--")
            lines.append(f"{label} & {METRIC[m]} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    out = ROOT / "Article_journal/tables/tab_revision_controls.tex"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(out.read_text())


if __name__ == "__main__":
    main()
