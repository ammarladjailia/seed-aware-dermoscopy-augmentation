"""Build LaTeX tables for the manuscripts from the seed x lesion hierarchical analyses.

Inputs : results_v2/stats_tests_primary_n5_hierarchical.csv (run_hierarchical_stats.py)
         results_v2/phase4/ablation_stats_hierarchical.csv   (run_hierarchical_exploratory.py)
Outputs: <out_dir>/tab_primary_n5_hierarchical.tex
         <out_dir>/tab_phase4_ablations.tex
"""

import argparse
from pathlib import Path

import pandas as pd

DOM = {"ham10000_test": "HAM10000 Test", "isic2019_dedup": "ISIC 2019 Dedup"}
DOM_SHORT = {"ham10000_test": "HAM", "isic2019_dedup": "ISIC"}
MOD = {"resnet50": "ResNet-50", "efficientnet_b0": "EfficientNet-B0", "deit_small": "DeiT-Small"}
MET = {"macro_f1": "Macro-F1", "mel_recall": "Mel. Rec."}


def tt(s: str) -> str:
    return r"\texttt{" + s.replace("_", r"\_") + "}"


def primary_table(df: pd.DataFrame) -> str:
    out = [
        r"\begin{tabular}{lllccccc}", r"\toprule",
        r"\textbf{Domain} & \textbf{Model} & \textbf{Comparison} & \textbf{Metric} & $\Delta$ & "
        r"\textbf{Seeds $\Delta{>}0$} & \textbf{95\% CI (seed$\times$lesion)} & $p_{\text{Holm}}$ \\",
        r"\midrule",
    ]
    prev = None
    for _, r in df.iterrows():
        if prev is not None and r["domain"] != prev:
            out.append(r"\midrule")
        prev = r["domain"]
        comp = tt("guided") + " vs " + tt(r["comparison"].replace("guided_vs_", ""))
        sig = bool(r["hier_paired_sig"])
        d = f"{r['delta']:+.4f}"
        p = f"{r['hier_paired_p_holm']:.3f}"
        if sig:
            d, p = rf"\mathbf{{{d}}}", rf"\mathbf{{{p}}}"
        out.append(
            f"{DOM[r['domain']]} & {MOD[r['model']]} & {comp} & {MET[r['metric']]} & ${d}$ & "
            f"{int(r['seeds_positive'])}/{int(r['n_seeds'])} & "
            f"$[{r['hier_paired_ci_low']:+.4f}, {r['hier_paired_ci_high']:+.4f}]$ & ${p}$ \\\\"
        )
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out) + "\n"


STAGE_LABEL = {
    "t42": r"$\tau$ sweep", "t43": "Mechanism ctrl.", "t44": "Combined",
    "t45": "Mask quality", "t46": "SaliencyMix", "t48": "No early stop", "t49": "Weighted loss",
}


ABL_MET = {"macro_f1": "Macro-F1", "mel_recall": "MelRec", "balanced_accuracy": "Bal. Acc.", "ece": "ECE"}


def ablation_table(df: pd.DataFrame, stages=None, metrics=("macro_f1", "mel_recall", "ece")) -> str:
    if stages is not None:
        df = df[df["stage"].isin(stages)]
    out = [
        r"\begin{tabular}{lllll" + "c" * len(metrics) + "}", r"\toprule",
        r"\textbf{Ablation} & \textbf{Domain} & \textbf{Model} & \textbf{Variant} & \textbf{Comp.} & "
        + " & ".join(rf"\textbf{{{ABL_MET[m]} ($\Delta$)}}" for m in metrics) + r" \\",
        r"\midrule",
    ]
    keys = ["stage", "domain", "model", "aug", "comparator"]
    prev = None
    for k, g in df.groupby(keys, sort=True):
        stage, dom, model, aug, comp = k
        if prev is not None and stage != prev:
            out.append(r"\midrule")
        prev = stage
        cells = []
        for m in metrics:
            r = g[g["metric"] == m].iloc[0]
            mark = r"$^{\dagger}$" if bool(r["hier_paired_sig"]) else ""
            cells.append(f"{r['value']:.3f} ({r['delta']:+.3f}){mark}")
        out.append(f"{STAGE_LABEL.get(stage, stage)} & {DOM_SHORT[dom]} & {MOD[model]} & {tt(aug)} & {tt(comp)} & " + " & ".join(cells) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out) + "\n"


GROUP_TITLE = {
    "t42": r"(a) Occlusion Threshold Sensitivity ($\tau$ Sweep)",
    "t43": r"(b) Mechanism Controls (Factorial, Probability-Matched, and Patch-Size-Matched)",
    "t44": r"(c) Combined Policy (\texttt{guided\_mixup\_bg})",
    "t45": r"(d) Mask Quality Sensitivity",
    "t46": r"(e) Saliency-Guided Baseline (\texttt{SaliencyMix})",
    "t48": r"(f) Training Protocol Sensitivity: No Early Stopping (Full 50 Epochs)",
    "t49": r"(g) Training Protocol Sensitivity: Class-Weighted Loss (\texttt{weighted\_loss})",
}


def ablation_table_grouped(df: pd.DataFrame, stages, metrics) -> str:
    """Ablation table with one titled block per ablation stage (manuscript style)."""
    df = df[df["stage"].isin(stages)]
    ncol = 4 + len(metrics)
    out = [
        r"\begin{tabular}{lllr" + "c" * len(metrics) + "}", r"\toprule",
        r"\textbf{Domain} & \textbf{Model} & \textbf{Variant} & \textbf{Comp.} & "
        + " & ".join(rf"\textbf{{{ABL_MET[m]} ($\Delta$)}}" for m in metrics) + r" \\",
    ]
    for stage in stages:
        g_stage = df[df["stage"] == stage]
        out += [r"\midrule", rf"\multicolumn{{{ncol}}}{{l}}{{\textbf{{{GROUP_TITLE[stage]}}}}} \\", r"\addlinespace[1.5pt]"]
        for (dom, model, aug, comp), g in g_stage.groupby(["domain", "model", "aug", "comparator"], sort=True):
            cells = []
            for m in metrics:
                r = g[g["metric"] == m].iloc[0]
                mark = r"$^{\dagger}$" if bool(r["hier_paired_sig"]) else ""
                cells.append(f"${r['value']:.3f}$ (${r['delta']:+.3f}$){mark}")
            out.append(f"{DOM_SHORT[dom]} & {MOD[model]} & {tt(aug)} & {tt(comp)} & " + " & ".join(cells) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    root = Path(__file__).resolve().parents[1]
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    prim = pd.read_csv(root / "results_v2" / "stats_tests_primary_n5_hierarchical.csv")
    abl = pd.read_csv(root / "results_v2" / "phase4" / "ablation_stats_hierarchical.csv")
    (out / "tab_primary_n5_hierarchical.tex").write_text(primary_table(prim), encoding="utf-8")
    (out / "tab_phase4_ablations.tex").write_text(ablation_table(abl), encoding="utf-8")
    # Split version with balanced accuracy, so that every BH-significant test carries its dagger.
    four = ("macro_f1", "mel_recall", "balanced_accuracy", "ece")
    (out / "tab_phase4_ablations_mech.tex").write_text(
        ablation_table_grouped(abl, ("t42", "t43"), four), encoding="utf-8")
    (out / "tab_phase4_ablations_other.tex").write_text(
        ablation_table_grouped(abl, ("t44", "t45", "t46", "t48", "t49"), four), encoding="utf-8")
    print(f"Wrote tables to {out}")


if __name__ == "__main__":
    main()
