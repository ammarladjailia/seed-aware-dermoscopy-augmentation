"""Re-run the 24-test primary family with a two-level (seed x lesion) bootstrap.

The original analysis (scripts/run_phase6_seeds.py, T6.3) resampled only test lesion
clusters on the seed-averaged metric, so training (seed) variability was ignored.
This script keeps that estimate for reference and adds:
  * hierarchical bootstrap, paired by seed index (primary),
  * hierarchical bootstrap, unpaired seeds (sensitivity),
  * seed-level paired t-test on the per-seed point estimates (sensitivity).
Holm correction is applied separately within each method over the 24 tests.

Outputs (never overwrites the original n=5 file):
  results_v2/stats_tests_primary_n5_hierarchical.csv
  results_v2/tables/table_primary_tests_n5_hierarchical.md
  results_v2/tables/tab_primary_n5_hierarchical.tex
"""

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

from src.stats.cluster_bootstrap import (
    compute_bootstrap_metrics_for_run,
    generate_cluster_weights,
    generate_seed_indices,
    summarize_hierarchical_bootstrap,
    summarize_paired_bootstrap_across_seeds,
)
from src.utils.config import load_yaml

MODELS = ("resnet50", "efficientnet_b0", "deit_small")
COMPARATORS = ("classic", "cutout_cutmix")
METRICS = ("macro_f1", "mel_recall")
SEEDS = range(5)
METHODS = ("lesion_only", "hier_paired", "hier_unpaired", "seed_ttest")


def _pred_path(root: Path, subdir: str, rname: str) -> Path:
    p6 = root / "results_v2" / "phase6" / "predictions" / subdir / rname
    return p6 if p6.exists() else root / "results_v2" / "predictions" / subdir / rname


def run(root: Path, n_boot: int, boot_seed: int) -> pd.DataFrame:
    data_cfg = load_yaml(str(root / "configs" / "data.yaml"))
    classes = list(data_cfg["ham10000"]["classes"])
    domains = {"ham10000_test": "ham_test", "isic2019_dedup": "isic2019_dedup"}
    n_seeds = len(SEEDS)
    idx_paired = generate_seed_indices(n_seeds, n_boot, seed=boot_seed + 1)
    idx_unpaired_b = generate_seed_indices(n_seeds, n_boot, seed=boot_seed + 2)

    rows: List[Dict[str, Any]] = []
    for dom_name, subdir in domains.items():
        manifest = pd.read_csv(root / "results_v2" / "predictions" / f"{subdir}_manifest.csv")
        labels = manifest["label"].to_numpy(dtype=np.int64)
        w, inv, n_cl = generate_cluster_weights(manifest["cluster_id"].to_numpy(), n_boot=n_boot, seed=boot_seed)
        print(f"[{dom_name}] n_img={len(labels)} n_clusters={n_cl} n_boot={n_boot}", flush=True)
        for model in MODELS:
            cache: Dict[str, Any] = {}
            for aug in ("guided",) + COMPARATORS:
                pts, bts = [], []
                for s in SEEDS:
                    path = _pred_path(root, subdir, f"{model}__{aug}__seed{s}.npy")
                    if not path.exists():
                        raise FileNotFoundError(path)
                    pt, bt = compute_bootstrap_metrics_for_run(np.load(path), labels, inv, w, classes, include_auc=False)
                    pts.append(pt)
                    bts.append(bt)
                cache[aug] = (pts, bts)
            pt_g, bt_g = cache["guided"]
            for comp in COMPARATORS:
                pt_c, bt_c = cache[comp]
                for metric in METRICS:
                    base = {"domain": dom_name, "model": model, "comparison": f"guided_vs_{comp}",
                            "metric": metric, "n_seeds": n_seeds}
                    les = summarize_paired_bootstrap_across_seeds(pt_g, bt_g, pt_c, bt_c, metric)
                    hp = summarize_hierarchical_bootstrap(pt_g, bt_g, pt_c, bt_c, metric, idx_paired)
                    hu = summarize_hierarchical_bootstrap(pt_g, bt_g, pt_c, bt_c, metric, idx_paired, idx_unpaired_b)
                    a = np.array([p[metric] for p in pt_g])
                    b = np.array([p[metric] for p in pt_c])
                    d = a - b
                    tt = stats.ttest_rel(a, b)
                    rows.append({
                        **base,
                        "delta": les["delta"],
                        "seed_sd_delta": float(d.std(ddof=1)),
                        "seeds_positive": int((d > 0).sum()),
                        "lesion_only_ci_low": les["IC95_low"], "lesion_only_ci_high": les["IC95_high"], "lesion_only_p": les["p_brut"],
                        "hier_paired_ci_low": hp["IC95_low"], "hier_paired_ci_high": hp["IC95_high"], "hier_paired_p": hp["p_brut"],
                        "hier_unpaired_ci_low": hu["IC95_low"], "hier_unpaired_ci_high": hu["IC95_high"], "hier_unpaired_p": hu["p_brut"],
                        "seed_ttest_p": float(tt.pvalue),
                    })
                print(f"  {model}: guided vs {comp} done", flush=True)

    df = pd.DataFrame(rows)
    for m in METHODS:
        df[f"{m}_p_holm"] = multipletests(df[f"{m}_p"].to_numpy(), alpha=0.05, method="holm")[1]
        df[f"{m}_sig"] = df[f"{m}_p_holm"] < 0.05
    return df


def _fmt_ci(lo: float, hi: float) -> str:
    return f"$[{lo:+.4f}, {hi:+.4f}]$"


def write_latex(df: pd.DataFrame, path: Path) -> None:
    dom_lbl = {"ham10000_test": "HAM10000 Test", "isic2019_dedup": "ISIC 2019 Dedup"}
    mod_lbl = {"resnet50": "ResNet-50", "efficientnet_b0": "EfficientNet-B0", "deit_small": "DeiT-Small"}
    met_lbl = {"macro_f1": "Macro-F1", "mel_recall": "Mel. Rec."}
    lines = [
        r"\begin{tabular}{lllcccccc}", r"\toprule",
        r"\textbf{Domain} & \textbf{Model} & \textbf{Comparison} & \textbf{Metric} & $\Delta$ & \textbf{Seeds $>0$} & "
        r"\textbf{95\% CI (lesion only)} & \textbf{95\% CI (seed$\times$lesion)} & $p_{\text{Holm}}$ (seed$\times$lesion) \\",
        r"\midrule",
    ]
    prev = None
    for _, r in df.iterrows():
        if prev is not None and r["domain"] != prev:
            lines.append(r"\midrule")
        prev = r["domain"]
        sig = r"$^{*}$" if r["hier_paired_sig"] else ""
        lines.append(
            f"{dom_lbl[r['domain']]} & {mod_lbl[r['model']]} & \\texttt{{{r['comparison'].replace('_', chr(92) + '_')}}} & "
            f"{met_lbl[r['metric']]} & ${r['delta']:+.4f}$ & {r['seeds_positive']}/{r['n_seeds']} & "
            f"{_fmt_ci(r['lesion_only_ci_low'], r['lesion_only_ci_high'])} & "
            f"{_fmt_ci(r['hier_paired_ci_low'], r['hier_paired_ci_high'])} & ${r['hier_paired_p_holm']:.3f}${sig} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--boot-seed", type=int, default=0)
    args = ap.parse_args()
    root = Path(__file__).resolve().parents[1]
    df = run(root, args.n_boot, args.boot_seed)
    out_csv = root / "results_v2" / "stats_tests_primary_n5_hierarchical.csv"
    df.to_csv(out_csv, index=False)
    tables = root / "results_v2" / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    (tables / "table_primary_tests_n5_hierarchical.md").write_text(df.round(4).to_markdown(index=False) + "\n", encoding="utf-8")
    write_latex(df, tables / "tab_primary_n5_hierarchical.tex")
    print(f"\nWrote {out_csv}")
    print("Significant after Holm (of 24):", {m: int(df[f'{m}_sig'].sum()) for m in METHODS})


if __name__ == "__main__":
    main()
