"""Figures and condensed tables for the Computers in Biology and Medicine version (Article_CBM).

Inputs : results_v2/stats_tests_primary_n5_hierarchical.csv
         Article_journal/tables/*.tex (already-generated manuscript tables, filtered here)
Outputs: Article_CBM/figures/fig_forest_primary.pdf
         Article_CBM/tables/tab_cbm_primary.tex, tab_cbm_multisplit_isic.tex,
         tab_cbm_mechanism.tex, tab_cbm_shortcuts_policy.tex
         fig_temperature_scaling.pdf + tab_supp_brier.tex from the 5-seed calibration CSV
           (results_v2/phase6/temperature_scaling_all_seeds.csv, scripts/run_calibration_seeds34.py)
         tab_cbm_auroc.tex, tab_cbm_auroc_primary.tex (results_v2/auroc/, scripts/run_auroc_stats.py)

Usage: python scripts/make_cbm_assets.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC_TAB = ROOT / "Article_journal" / "tables"
OUT = ROOT / "Article_CBM"

DOM = {"ham10000_test": "HAM10000 Test", "isic2019_dedup": "ISIC 2019 Dedup"}
MOD = {"resnet50": "ResNet-50", "efficientnet_b0": "EfficientNet-B0", "deit_small": "DeiT-Small"}
MET = {"macro_f1": "Macro-F1", "mel_recall": "Mel. Rec."}
CMP = {"guided_vs_classic": "vs \\texttt{classic}", "guided_vs_cutout_cutmix": "vs \\texttt{cutout\\_cutmix}"}
CMP_PLAIN = {"guided_vs_classic": "vs classic", "guided_vs_cutout_cutmix": "vs cutout_cutmix"}

AUGS = ("none", "classic", "randaug", "trivialaug", "cutout", "cutmix", "mixup", "cutout_cutmix",
        "cutout_mixup", "cutmix_mixup", "triple", "guided")
MODELS = ("resnet50", "efficientnet_b0", "deit_small")


def tt(a: str) -> str:
    return "\\texttt{" + a.replace("_", "\\_") + "}"


def auroc_table(runs: pd.DataFrame) -> str:
    g = runs.groupby(["domain", "model", "aug"])[["mel_auc", "macro_auc"]].agg(["mean", "std"])
    out = [r"\begin{tabular}{l" + "c" * 6 + "}", r"\toprule",
           r" & \multicolumn{3}{c}{\textbf{HAM10000 Test}} & \multicolumn{3}{c}{\textbf{ISIC 2019 Dedup}} \\",
           r"\cmidrule(lr){2-4} \cmidrule(lr){5-7}",
           " & ".join([r"\textbf{Policy}"] + [MOD[m] for m in MODELS] * 2) + r" \\"]
    for met, title in (("mel_auc", "(a) Melanoma AUROC (one-vs-rest)"), ("macro_auc", "(b) Macro AUROC (one-vs-rest, 7 classes)")):
        out += [r"\midrule", r"\multicolumn{7}{l}{\textbf{" + title + r"}} \\"]
        for aug in AUGS:
            cells = [tt(aug)]
            for dom in ("ham_test", "isic2019_dedup"):
                for m in MODELS:
                    r = g.loc[(dom, m, aug)]
                    cells.append(f"${r[(met, 'mean')]:.3f} \\pm {r[(met, 'std')]:.3f}$")
            out.append(" & ".join(cells) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out) + "\n"


def auroc_primary_table(df: pd.DataFrame) -> str:
    dom = {"ham_test": "HAM", "isic2019_dedup": "ISIC"}
    met = {"mel_auc": "Mel. AUROC", "macro_auc": "Macro AUROC"}
    out = [r"\begin{tabular}{lllcccc}", r"\toprule",
           r"\textbf{Domain} & \textbf{Model} & \textbf{Comparison} & \textbf{Metric} & $\boldsymbol{\Delta}$ (seeds $>0$) & \textbf{95\% CI} & $\boldsymbol{p_{\text{Holm}}}$ \\",
           r"\midrule"]
    for _, r in df.iterrows():
        sig = "*" if r["sig"] else ""
        out.append(f"{dom[r['domain']]} & {MOD[r['model']]} & {CMP[r['comparison']]} & {met[r['metric']]} & "
                   f"${r['delta']:+.3f}$ ({int(r['seeds_positive'])}/5) & $[{r['ci_low']:+.3f}, {r['ci_high']:+.3f}]$ & "
                   f"${r['p_holm']:.3f}${sig} \\\\")
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out) + "\n"


def calibration_5seeds() -> None:
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    from make_revision_figures import fig_temperature_scaling
    from make_revision_tables import supp_brier
    csv = ROOT / "results_v2" / "phase6" / "temperature_scaling_all_seeds.csv"
    ts = pd.read_csv(csv)
    assert (ts.groupby("model")["seed"].nunique() == 5).all(), "calibration CSV must cover 5 seeds per backbone"
    fig_temperature_scaling(ROOT, csv_path=csv, out_pdf=OUT / "figures" / "fig_temperature_scaling.pdf")
    (OUT / "tables" / "tab_supp_brier.tex").write_text(supp_brier(ROOT, csv_path=csv))
    from make_revision_tables import label_shift
    ls_csv = ROOT / "results_v2" / "label_shift_5seeds" / "label_shift_runs.csv"
    ls = pd.read_csv(ls_csv)
    assert (ls.groupby("model")["seed"].nunique() == 5).all()
    (OUT / "tables" / "tab_label_shift.tex").write_text(label_shift(ROOT, csv_path=ls_csv))


def forest(prim: pd.DataFrame, path: Path) -> None:
    """Lesion-only vs seed x lesion 95% CIs for the 24 primary comparisons."""
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 6.4), sharey=True)
    for ax, metric in zip(axes, ["macro_f1", "mel_recall"]):
        d = prim[prim.metric == metric].reset_index(drop=True)
        labels = []
        for k, r in d.iterrows():
            y = len(d) - 1 - k
            labels.append(f"{DOM[r.domain].replace(' Dedup', '')} | {MOD[r.model]} | {CMP_PLAIN[r.comparison]}")
            ax.plot([r.lesion_only_ci_low, r.lesion_only_ci_high], [y + 0.17] * 2, color="#9aa5b1", lw=2.2,
                    solid_capstyle="butt", label="Lesion-only bootstrap" if k == 0 else None)
            col = "#c0392b" if r.hier_paired_sig else "#1f4e79"
            ax.plot([r.hier_paired_ci_low, r.hier_paired_ci_high], [y - 0.17] * 2, color=col, lw=2.2,
                    solid_capstyle="butt", label="Seed$\\times$lesion bootstrap" if k == 0 else None)
            ax.plot(r.delta, y - 0.17, "o", color=col, ms=3.5)
            if r.lesion_only_sig:
                ax.plot(r.lesion_only_ci_high + 0.006, y + 0.17, marker="|", color="#9aa5b1", ms=6)
        ax.axvline(0, color="black", lw=0.8)
        ax.set_title(MET[metric])
        ax.set_xlabel("Paired difference ($\\Delta$)")
        ax.grid(axis="x", color="#e5e5e5", lw=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_yticks(range(len(labels)))
    axes[0].set_yticklabels(labels[::-1], fontsize=7)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color="#9aa5b1", lw=2.2, label="Lesion-only bootstrap (| = Holm-significant)"),
               Line2D([], [], color="#1f4e79", lw=2.2, label="Seed$\\times$lesion bootstrap"),
               Line2D([], [], color="#c0392b", lw=2.2, label="Seed$\\times$lesion, Holm-significant")]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=7, frameon=False, bbox_to_anchor=(0.5, -0.005))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def primary_table(prim: pd.DataFrame) -> str:
    out = [r"\begin{tabular}{lllcccccc}", r"\toprule",
           r"\textbf{Domain} & \textbf{Model} & \textbf{Comparison} & \textbf{Metric} & $\Delta$ & "
           r"\textbf{Seeds $\Delta{>}0$} & \textbf{95\% CI (seed$\times$lesion)} & $p_{\text{Holm}}$ & "
           r"$p_{\text{Holm}}^{\text{lesion-only}}$ \\", r"\midrule"]
    prev = None
    for _, r in prim.iterrows():
        if prev is not None and r.domain != prev:
            out.append(r"\midrule")
        prev = r.domain
        d, p = f"{r.delta:+.4f}", f"{r.hier_paired_p_holm:.3f}"
        if r.hier_paired_sig:
            d, p = rf"\mathbf{{{d}}}", rf"\mathbf{{{p}}}"
        pl = f"{r.lesion_only_p_holm:.3f}" + (r"^{*}" if r.lesion_only_sig else "")
        out.append(f"{DOM[r.domain]} & {MOD[r.model]} & \\texttt{{guided}} {CMP[r.comparison]} & {MET[r.metric]} & "
                   f"${d}$ & {int(r.seeds_positive)}/{int(r.n_seeds)} & "
                   f"$[{r.hier_paired_ci_low:+.4f}, {r.hier_paired_ci_high:+.4f}]$ & ${p}$ & ${pl}$ \\\\")
    out += [r"\bottomrule", r"\end{tabular}", ""]
    return "\n".join(out)


def rows(tex: str):
    return [l for l in tex.splitlines() if l.rstrip().endswith(r"\\") and "&" in l]


def multisplit_isic() -> str:
    src = (SRC_TAB / "tab_multisplit_t33.tex").read_text()
    out = [r"\begin{tabular}{llcccc}", r"\toprule",
           r"\textbf{Model} & \textbf{Policy} & \textbf{Macro-F1} & \textbf{Mel. Recall} & \textbf{Bal. Acc.} & \textbf{ECE} \\",
           r"\midrule"]
    prev = None
    for l in rows(src):
        c = [x.strip() for x in l.rstrip()[:-2].split("&")]
        if not c[0].startswith("ISIC"):
            continue
        if prev is not None and c[1] != prev:
            out.append(r"\midrule")
        prev = c[1]
        out.append(" & ".join(c[1:]) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}", ""]
    return "\n".join(out)


def mechanism() -> str:
    acc = (SRC_TAB / "tab_phase4_acceptance.tex").read_text()
    ctl = (SRC_TAB / "tab_revision_controls.tex").read_text()
    out = [r"\begin{tabular}{llccc}", r"\toprule",
           r"\multicolumn{5}{l}{\textbf{(a) Operator statistics} ($\tau{=}0.2$, runtime logs)} \\",
           r"\midrule",
           r"\textbf{Policy} & \textbf{CutMix accept.} & \textbf{Mean CutMix area} & $\overline{\lambda}_{\text{lesion}}$ & $\lambda_{\text{lesion}}{=}1$ \\",
           r"\midrule",
           r"\texttt{cutout\_cutmix} (unguided) & 100\% & 32.0\% & -- ($\overline{\lambda}_{\text{area}}$ only) & -- \\"]
    for l in rows(acc):
        c = [x.strip() for x in l.rstrip()[:-2].split("&")]
        name = c[0]
        if "guided\\_tau0.2" in name:
            out.append(rf"\texttt{{guided}} & {c[4]} & 13.5\% & {c[6]} & {c[7]} \\")
        elif "lesionpaste" in name:
            out.append(rf"\texttt{{guided\_lesionpaste}} & {c[4]} & n/r & {c[6]} & {c[7]} \\")
    out += [r"\midrule",
            r"\multicolumn{5}{l}{\textbf{(b) Paired $\Delta$ on ISIC 2019 Dedup, 5 seeds} (seeds with $\Delta{>}0$)} \\",
            r"\midrule"]
    for l in rows(ctl):
        if r"\textbf{" in l:
            out.append(l.strip())
            out.append(r"\midrule")
        else:
            out.append(l.strip())
    out += [r"\bottomrule", r"\end{tabular}", ""]
    return "\n".join(out)


def shortcuts_policy(keep=("none", "classic", "cutout", "mixup", "cutout_cutmix", "guided")) -> str:
    src = (SRC_TAB / "tab_shortcuts_by_policy.tex").read_text().splitlines()
    out = []
    keep_tt = {rf"\texttt{{{k.replace('_', chr(92) + '_')}}}" for k in keep}
    body_started = False
    for l in src:
        s = l.strip()
        if s.startswith(r"\texttt{"):
            body_started = True
            if s.split("&")[0].strip() in keep_tt:
                out.append(l)
            continue
        if body_started and s == r"\midrule":
            continue
        out.append(l)
    return "\n".join(out) + "\n"


def main() -> None:
    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    (OUT / "tables").mkdir(parents=True, exist_ok=True)
    prim = pd.read_csv(ROOT / "results_v2" / "stats_tests_primary_n5_hierarchical.csv")
    assert len(prim) == 24
    print("lesion-only significant:", int(prim.lesion_only_sig.sum()), "| seed x lesion:", int(prim.hier_paired_sig.sum()))
    forest(prim, OUT / "figures" / "fig_forest_primary.pdf")
    (OUT / "tables" / "tab_cbm_primary.tex").write_text(primary_table(prim))
    (OUT / "tables" / "tab_cbm_multisplit_isic.tex").write_text(multisplit_isic())
    (OUT / "tables" / "tab_cbm_mechanism.tex").write_text(mechanism())
    (OUT / "tables" / "tab_cbm_shortcuts_policy.tex").write_text(shortcuts_policy())
    calibration_5seeds()
    adir = ROOT / "results_v2" / "auroc"
    if (adir / "auroc_primary_hier.csv").exists():
        (OUT / "tables" / "tab_cbm_auroc.tex").write_text(auroc_table(pd.read_csv(adir / "auroc_all_runs.csv")))
        (OUT / "tables" / "tab_cbm_auroc_primary.tex").write_text(auroc_primary_table(pd.read_csv(adir / "auroc_primary_hier.csv")))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
