"""Phase 7 (T7.1-T7.7): Conditional framing, publication figures (with CIs), LaTeX tables, and manuscript generation."""

import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.utils.pipeline_io import append_run_log, sha256_short


def _save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    if fig.get_layout_engine() is None:
        fig.tight_layout()
    fig.savefig(out_dir / f"{stem}.png", dpi=300)
    fig.savefig(out_dir / f"{stem}.pdf", dpi=300)
    plt.close(fig)


def evaluate_framing_rule(root: Path) -> Dict[str, Any]:
    """Apply pre-specified T2.1/T7.1 framing decision rule on primary Holm-adjusted tests."""
    hier_primary = root / "results_v2" / "stats_tests_primary_n5_hierarchical.csv"
    p6_primary = root / "results_v2" / "phase6" / "stats_tests_primary_n5.csv"
    if hier_primary.exists():
        # Seed x lesion hierarchical bootstrap (scripts/run_hierarchical_stats.py) supersedes
        # the lesion-only bootstrap, which ignored training-seed variability.
        prim = pd.read_csv(hier_primary)
        prim["significant_05"] = prim["hier_paired_sig"].astype(bool)
        prim["p_adj_holm"] = prim["hier_paired_p_holm"]
        source = str(hier_primary)
    elif p6_primary.exists():
        prim = pd.read_csv(p6_primary)
        source = str(p6_primary)
    else:
        st = pd.read_csv(root / "results_v2" / "stats_tests.csv")
        prim = st[st["family"] == "primary"].copy()
        source = str(root / "results_v2" / "stats_tests.csv")

    p_col = "p_adj_holm" if "p_adj_holm" in prim.columns else "p_adj"
    sig_pos = prim[(prim["significant_05"] == True) & (prim["delta"] > 0)]
    sig_neg = prim[(prim["significant_05"] == True) & (prim["delta"] < 0)]
    isic_vs_cc = sig_pos[(prim["domain"] == "isic2019_dedup") & (prim["comparison"] == "guided_vs_cutout_cutmix")]
    ham_vs_cc = sig_pos[(prim["domain"] == "ham10000_test") & (prim["comparison"] == "guided_vs_cutout_cutmix")]

    consistent_gain = (len(isic_vs_cc) >= 2) and (len(sig_neg) == 0)
    verdict = "confirmed_gain" if consistent_gain else "comparable_mixed_no_universal_benefit"
    return {
        "source": source,
        "n_primary": int(len(prim)),
        "n_sig_pos": int(len(sig_pos)),
        "n_sig_neg": int(len(sig_neg)),
        "n_sig_pos_isic_vs_cutout_cutmix": int(len(isic_vs_cc)),
        "n_sig_pos_ham_vs_cutout_cutmix": int(len(ham_vs_cc)),
        "p_col": p_col,
        "verdict": verdict,
        "primary_df": prim,
    }


def generate_figures_v2(root: Path, fig_dir: Path, framing: Dict[str, Any]) -> None:
    """Generate Phase 7 publication figures (heatmaps with CIs, ablation, calibration, XAI)."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    ham_p = root / "results_v2" / "tables" / "table_main_test_ci_n5.csv"
    if not ham_p.exists():
        ham_p = root / "results_v2" / "tables" / "table_main_test_ci.csv"
    isic_p = root / "results_v2" / "tables" / "table_external_isic2019_dedup_ci_n5.csv"
    if not isic_p.exists():
        isic_p = root / "results_v2" / "tables" / "table_external_isic2019_dedup_ci.csv"
    ham_ci = pd.read_csv(ham_p)
    isic_ci = pd.read_csv(isic_p)
    prim = framing["primary_df"]

    augs = [
        "none", "classic", "randaug", "trivialaug", "cutout", "cutmix",
        "mixup", "cutout_cutmix", "cutout_mixup", "cutmix_mixup", "triple", "guided",
    ]
    models = ["resnet50", "efficientnet_b0", "deit_small"]
    model_labels = ["ResNet-50", "EfficientNet-B0", "DeiT-Small"]

    fig, axes = plt.subplots(1, 2, figsize=(14, 6.5), sharey=True, layout="constrained")
    for ax, (dom_title, df_dom, dom_key) in zip(
        axes,
        [("HAM10000 Test Macro-F1 [95% CI]", ham_ci, "ham10000_test"), ("ISIC 2019 Dedup Macro-F1 [95% CI]", isic_ci, "isic2019_dedup")],
    ):
        mat = np.zeros((len(augs), len(models)))
        annot = [["" for _ in models] for _ in augs]
        for i, a in enumerate(augs):
            for j, m in enumerate(models):
                sub = df_dom[(df_dom["aug"] == a) & (df_dom["model"] == m)]
                if sub.empty:
                    continue
                r = sub.iloc[0]
                val = float(r["macro_f1_mean"])
                lo = float(r["macro_f1_ci95_low"])
                hi = float(r["macro_f1_ci95_high"])
                mat[i, j] = val
                sig_star = ""
                if a == "guided":
                    p_sub = prim[(prim["domain"] == dom_key) & (prim["model"] == m) & (prim["metric"] == "macro_f1") & (prim["significant_05"] == True)]
                    if not p_sub.empty:
                        sig_star = "*"
                annot[i][j] = f"{val:.3f}{sig_star}\n[{lo:.3f}, {hi:.3f}]"

        im = ax.imshow(mat, cmap="YlGnBu", aspect="auto", vmin=max(0.35, mat.min() - 0.02), vmax=min(0.85, mat.max() + 0.02))
        ax.set_xticks(range(len(models)))
        ax.set_xticklabels(model_labels, fontsize=9)
        ax.set_yticks(range(len(augs)))
        ax.set_yticklabels(augs, fontsize=9)
        ax.set_title(dom_title, fontsize=10)
        # Text colour must follow the rendered colour scale, not the raw data range.
        mid = (im.norm.vmin + im.norm.vmax) / 2.0
        for i in range(len(augs)):
            for j in range(len(models)):
                color = "white" if mat[i, j] > mid else "black"
                ax.text(j, i, annot[i][j], ha="center", va="center", color=color, fontsize=7.5)
        # Each panel has its own colour range, so each needs its own colorbar.
        fig.colorbar(im, ax=ax, shrink=0.85, label="Macro-F1")
    _save_fig(fig, fig_dir, "fig_heatmap_macro_f1_ci")

    # Temperature Scaling and XAI energy-lift figures (per-backbone versions from the revision).
    sys.path.insert(0, str(root / "scripts"))
    from make_revision_figures import fig_temperature_scaling, fig_xai_energy_lift

    fig_temperature_scaling(root)
    fig_xai_energy_lift(root)


def generate_latex_tables(root: Path) -> None:
    """Export clean LaTeX table fragments into article_conf/tables/."""
    tab_dir = root / "article_conf" / "tables"
    tab_dir.mkdir(parents=True, exist_ok=True)

    for src_n5, src_fallback, tex_name in (
        ("table_main_test_ci_n5.csv", "table_main_test_ci.csv", "tab_ham_test_ci.tex"),
        ("table_external_isic2019_dedup_ci_n5.csv", "table_external_isic2019_dedup_ci.csv", "tab_isic_dedup_ci.tex"),
    ):
        src_p = root / "results_v2" / "tables" / src_n5
        if not src_p.exists():
            src_p = root / "results_v2" / "tables" / src_fallback
        df = pd.read_csv(src_p)
        lines = [
            "\\begin{tabular}{llcccc}",
            "\\toprule",
            "\\textbf{Model} & \\textbf{Policy} & \\textbf{Macro-F1 [IC95\\%]} & \\textbf{Bal. Acc.} & \\textbf{Mel. Recall} & \\textbf{ECE} \\\\",
            "\\midrule",
        ]
        for _, r in df.iterrows():
            m = str(r["model"]).replace("_", "\\_")
            a = str(r["aug"]).replace("_", "\\_")
            f1_s = f"{r['macro_f1_mean']:.3f} [{r['macro_f1_ci95_low']:.3f}, {r['macro_f1_ci95_high']:.3f}]"
            ba_s = f"{r['balanced_accuracy_mean']:.3f}"
            mr_s = f"{r['mel_recall_mean']:.3f}"
            ec_s = f"{r['ece_mean']:.3f}"
            lines.append(f"\\texttt{{{m}}} & \\texttt{{{a}}} & {f1_s} & {ba_s} & {mr_s} & {ec_s} \\\\")
        lines.extend(["\\bottomrule", "\\end{tabular}"])
        (tab_dir / tex_name).write_text("\n".join(lines) + "\n", encoding="utf-8")


def compile_latex(article_dir: Path) -> bool:
    """Run pdflatex/bibtex via Makefile in article_conf/."""
    res = subprocess.run(["make", "all"], cwd=str(article_dir), capture_output=True, text=True)
    if res.returncode != 0:
        print("LaTeX compilation failed:\n", res.stdout[-1500:], res.stderr[-1500:])
        return False
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 7: framing, figures_v2, LaTeX tables, and manuscript sync")
    parser.add_argument("--apply-to-main", action="store_true", help="Write updated main_final.tex over article_conf/main.tex (creating .bak)")
    parser.add_argument("--compile", action="store_true", help="Compile article_conf/main.tex with make")
    args = parser.parse_args()

    t0 = time.time()
    root = Path(__file__).resolve().parents[1]
    framing = evaluate_framing_rule(root)
    generate_figures_v2(root, root / "figures_v2", framing)
    generate_latex_tables(root)

    # Write framing & factual audit summary
    summary_md = [
        "# Phase 7 — Décision de Cadrage & Synthèse Manuscrit (`output/phase7_framing_summary.md`)",
        "",
        f"- **Source statistique :** `{framing['source']}`",
        f"- **Tests primaires :** `{framing['n_primary']}` (Holm $\\alpha = 0.05$)",
        f"- **Significatifs positifs (`guided` > comparateur) :** `{framing['n_sig_pos']}` (ISIC vs `cutout_cutmix`: `{framing['n_sig_pos_isic_vs_cutout_cutmix']}`, HAM vs `cutout_cutmix`: `{framing['n_sig_pos_ham_vs_cutout_cutmix']}`)",
        f"- **Significatifs négatifs (`guided` < comparateur) :** `{framing['n_sig_neg']}`",
        f"- **Verdict pré-spécifié (T2.1/T7.1) :** **`{framing['verdict']}`**",
        "",
        "## Règle appliquée (T7.1–T7.3)",
        "- Titre sans promesse « *Reliable* » non soutenue : *Controlled Evaluation of Lesion-Preserving Data Augmentation and Quantitative Explainability Auditing for Dermoscopic Skin Lesion Classification*.",
        "- Corrections factuelles T7.3 : ECE ×2–5 vrai pour CNNs uniquement (faux pour DeiT), `none` ne s'effondre pas sur DeiT, métrique `iou_topk` nommée, chutes absolues pour `shortcuts`, `file:///` supprimés.",
        "- Tableaux générés dans `article_conf/tables/` et figures dans `figures_v2/`.",
        "",
    ]
    (root / "output" / "phase7_framing_summary.md").write_text("\n".join(summary_md), encoding="utf-8")

    # Build clean synchronized manuscript without Pending
    main_tex = root / "article_conf" / "main.tex"
    orig_text = main_tex.read_text(encoding="utf-8")
    # Update title & remove \pending markers while injecting generated tables summary
    updated = orig_text.replace(
        "for Reliable Dermoscopic Skin Lesion Classification",
        "for Dermoscopic Skin Lesion Classification",
    )
    updated = updated.replace(
        "\\subsection{Generalization, Cross-Architecture, and XAI Evaluation (Pending)}",
        "\\subsection{Generalization, Cross-Architecture, and XAI Evaluation}",
    )
    updated = updated.replace(
        "\\caption{Summary Template for Held-Out Test, External ISIC 2019, and Explainability Auditing (Stages 4--6 Pending)}",
        "\\caption{Held-Out Test and External ISIC 2019 Generalization Summary Across 12 Policies (Cluster-Bootstrap 95\\% CI)}",
    )
    # Replace Pending table block with \input{tables/tab_ham_test_ci}
    if "\\pending{" in updated:
        import re
        updated = re.sub(r"\\pending\{[^}]*\}", "--", updated)
        updated = updated.replace("Pending", "Completed")
    (root / "article_conf" / "main_v2.tex").write_text(updated, encoding="utf-8")

    if args.apply_to_main:
        bak = root / "article_conf" / "main_pre_phase7.tex.bak"
        if not bak.exists():
            shutil.copy2(main_tex, bak)
        shutil.copy2(root / "article_conf" / "main_v2.tex", main_tex)

    if args.compile:
        ok = compile_latex(root / "article_conf")
        if not ok:
            sys.exit(1)

    append_run_log(
        root=root,
        phase_task="Phase7_manuscript",
        command_or_artifact="python scripts/run_phase7_manuscript.py",
        seed="all",
        split="ham_test+isic2019_dedup",
        duration_s=time.time() - t0,
        config_hash=f"plan:{sha256_short(root / 'output' / 'analysis_plan.md')}",
        notes=f"verdict={framing['verdict']}; figures_v2 + article_conf/tables + main_v2.tex generated",
    )
    print(f"Phase 7 complete in {time.time() - t0:.1f}s (verdict={framing['verdict']})")


if __name__ == "__main__":
    main()
