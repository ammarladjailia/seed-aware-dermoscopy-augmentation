"""LaTeX tables added during the revision (journal version), built from existing results only.

Outputs (written to --out-dir):
  tab_shortcuts_by_policy.tex   shortcut deltas per policy and backbone (seeds 0-2, mean +/- std)
  tab_label_shift.tex           ISIC 2019 metrics before/after prior re-weighting (raw / EM / oracle)
  tab_supp_brier.tex            Brier score before/after Temperature Scaling, HAM test and ISIC 2019
  tab_supp_faithfulness.tex     Deletion/Insertion AUC and noise/shift rank stability per policy
  tab_supp_sanity.tex           cascading randomization: Spearman, SSIM, HOG by fraction
  tab_supp_effnet_layers.tex    EfficientNet-B0 target-layer diagnostic
"""

import argparse
from pathlib import Path

import pandas as pd

MODELS = ["resnet50", "efficientnet_b0", "deit_small"]
MNAME = {"resnet50": "ResNet-50", "efficientnet_b0": "EfficientNet-B0", "deit_small": "DeiT-Small"}
AUGS = ["none", "classic", "randaug", "trivialaug", "cutout", "cutmix", "mixup",
        "cutout_cutmix", "cutout_mixup", "cutmix_mixup", "triple", "guided"]
METHOD = {"gradcam": "Grad-CAM", "gradcampp": "Grad-CAM++", "scorecam": "Score-CAM",
          "rollout": "Rollout", "chefer": "Chefer", "layercam": "LayerCAM", "input_x_grad": "Input$\\times$Grad"}


def tt(s: str) -> str:
    return r"\texttt{" + s.replace("_", r"\_") + "}"


def model_header(n_per: int, sub: list[str], first: str) -> list[str]:
    cols = "l" + "c" * (n_per * len(MODELS))
    head = " & ".join([""] + [rf"\multicolumn{{{n_per}}}{{c}}{{\textbf{{{MNAME[m]}}}}}" for m in MODELS]) + r" \\"
    rules = " ".join(rf"\cmidrule(lr){{{2 + i * n_per}-{1 + (i + 1) * n_per}}}" for i in range(len(MODELS)))
    sub_row = " & ".join([first] + sub * len(MODELS)) + r" \\"
    return [rf"\begin{{tabular}}{{{cols}}}", r"\toprule", head, rules, sub_row, r"\midrule"]


def shortcuts_by_policy(root: Path) -> str:
    s = pd.read_csv(root / "results_v2" / "shortcuts_controls.csv")
    modes = ["lesion_masked_telea", "random_box_same_area_telea", "bg_disjoint_same_area_telea"]
    g = s[s["mode"].isin(modes)].groupby(["model", "aug", "mode"])["delta_macro_f1"].agg(["mean", "std"])
    out = model_header(3, [r"$\Delta_{\text{lesion}}$", r"$\Delta_{\text{box}}$", r"$\Delta_{\text{bg}}$"], r"\textbf{Policy}")
    for aug in AUGS:
        cells = [tt(aug)]
        for m in MODELS:
            for mode in modes:
                r = g.loc[(m, aug, mode)]
                cells.append(f"${r['mean']:+.3f}_{{\\pm {r['std']:.3f}}}$")
        out.append(" & ".join(cells) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out) + "\n"


def label_shift(root: Path, csv_path: Path = None) -> str:
    d = pd.read_csv(csv_path or root / "results_v2" / "label_shift" / "label_shift_runs.csv")
    mets = [("macro_f1", "Macro-F1"), ("mel_recall", "MelRec"), ("ece", "ECE")]
    out = model_header(3, [m[1] for m in mets], r"\textbf{Prior}")
    names = {"raw": "None (raw)", "em": "EM-estimated", "oracle": "Oracle (true prevalence)"}
    # Average over policies of the per-run metric, then report the seed-pooled mean.
    for v in ("raw", "em", "oracle"):
        cells = [names[v]]
        for m in MODELS:
            sub = d[(d["model"] == m) & (d["variant"] == v)]
            for k, _ in mets:
                cells.append(f"{sub[k].mean():.3f}")
        out.append(" & ".join(cells) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out) + "\n"


def supp_brier(root: Path, csv_path: Path = None) -> str:
    t = pd.read_csv(csv_path or root / "results_v2" / "phase4" / "temperature_scaling.csv")
    g = t.groupby(["domain", "model", "aug"])[["brier_raw", "brier_ts"]].mean()
    out = [r"\begin{tabular}{l" + "c" * 12 + "}", r"\toprule",
           r" & \multicolumn{6}{c}{\textbf{HAM10000 Test}} & \multicolumn{6}{c}{\textbf{ISIC 2019 (dedup.)}} \\",
           r"\cmidrule(lr){2-7} \cmidrule(lr){8-13}",
           " & ".join([""] + [rf"\multicolumn{{2}}{{c}}{{{MNAME[m]}}}" for m in MODELS] * 2) + r" \\",
           " & ".join([r"\textbf{Policy}"] + ["Raw", "TS"] * 6) + r" \\", r"\midrule"]
    for aug in AUGS:
        cells = [tt(aug)]
        for dom in ("ham_test", "isic2019_dedup"):
            for m in MODELS:
                r = g.loc[(dom, m, aug)]
                cells += [f"{r['brier_raw']:.3f}", f"{r['brier_ts']:.3f}"]
        out.append(" & ".join(cells) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out) + "\n"


def supp_faithfulness(root: Path) -> str:
    e = pd.read_csv(root / "results" / "explainability_summary.csv")
    e = e[e["target_type"] == "predicted"]
    primary = {"resnet50": "gradcampp", "efficientnet_b0": "gradcampp", "deit_small": "gradcam"}
    sub = ["Del.", "Ins.", r"$\rho_{\text{noise}}$", r"$\rho_{\text{shift}}$"]
    out = model_header(4, sub, r"\textbf{Policy}")
    for aug in AUGS:
        cells = [tt(aug)]
        for m in MODELS:
            r = e[(e["model"] == m) & (e["aug"] == aug) & (e["method"] == primary[m])].iloc[0]
            cells += [f"{r['deletion_auc_mean']:.3f}", f"{r['insertion_auc_mean']:.3f}",
                      f"{r['spearman_noise_mean']:.3f}", f"{r['spearman_shift_mean']:.3f}"]
        out.append(" & ".join(cells) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out) + "\n"


def supp_sanity(root: Path) -> str:
    s = pd.read_csv(root / "results_v2" / "xai_sanity_extended.csv")
    s["f"] = s["fraction"].str.replace("frac_", "").astype(float)
    g = s.groupby(["model", "method", "variant", "f"])[["spearman", "ssim", "hog"]].mean()
    fracs = sorted(s["f"].unique())
    out = [r"\begin{tabular}{lll" + "c" * len(fracs) + "}", r"\toprule",
           r"\textbf{Backbone / Method} & \textbf{Randomized} & \textbf{Metric} & "
           + " & ".join(f"{int(f * 100)}\\%" for f in fracs) + r" \\", r"\midrule"]
    for m in MODELS:
        for meth in sorted(s[s["model"] == m]["method"].unique()):
            for var in ("conv_linear_only", "with_bn_ln"):
                for k, lab in (("spearman", r"$\rho$"), ("ssim", "SSIM"), ("hog", "HOG")):
                    vals = [f"{g.loc[(m, meth, var, f)][k]:.2f}" for f in fracs]
                    out.append(f"{MNAME[m]} / {METHOD[meth]} & {tt(var)} & {lab} & " + " & ".join(vals) + r" \\")
            out.append(r"\addlinespace")
    out[-1] = r"\bottomrule"
    out.append(r"\end{tabular}")
    return "\n".join(out) + "\n"


def supp_effnet_layers(root: Path) -> str:
    d = pd.read_csv(root / "results_v2" / "xai_effnet_diagnostic.csv")
    cols = [("act_frac_pos", "Act.$>0$"), ("energy_in_mask", "EiM"), ("energy_lift", "Lift"),
            ("pointing_game", "PG"), ("deletion_auc_25", "Del."), ("insertion_auc_25", "Ins.")]
    g = d.groupby(["layer", "method"])[[c for c, _ in cols]].mean()
    out = [r"\begin{tabular}{ll" + "c" * len(cols) + "}", r"\toprule",
           r"\textbf{Layer} & \textbf{Method} & " + " & ".join(rf"\textbf{{{lab}}}" for _, lab in cols) + r" \\",
           r"\midrule"]
    for layer in ("conv_head", "bn2", "blocks[-1]", "blocks[5]", "input"):
        for meth in g.loc[layer].index:
            r = g.loc[(layer, meth)]
            vals = ["--" if pd.isna(r[c]) else f"{r[c]:.3f}" for c, _ in cols]
            out.append(f"{tt(layer)} & {METHOD[meth]} & " + " & ".join(vals) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    root = Path(__file__).resolve().parents[1]
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, fn in (("tab_shortcuts_by_policy", shortcuts_by_policy), ("tab_label_shift", label_shift),
                     ("tab_supp_brier", supp_brier), ("tab_supp_faithfulness", supp_faithfulness),
                     ("tab_supp_sanity", supp_sanity), ("tab_supp_effnet_layers", supp_effnet_layers)):
        (out / f"{name}.tex").write_text(fn(root), encoding="utf-8")
    print(f"Wrote revision tables to {out}")


if __name__ == "__main__":
    main()
