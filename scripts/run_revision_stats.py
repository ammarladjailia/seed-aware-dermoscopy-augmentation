"""Statistics for revision blocks 2 and 3 (run after scripts/run_revision_blocks23.sh).

Families (seed x lesion two-level bootstrap, BH-FDR within each family and method):
  patch5      : patch-size-matched control with 5 seeds (seeds 3-4 added) vs classic, cutout_cutmix and
                guided, plus guided vs classic as reference.
  lesionpaste : guided_lesionpaste (partner-lesion CutMix) vs guided, classic and cutout_cutmix, 5 seeds.
  splits_patch: ResNet-50 patch-matched control on the five lesion-grouped splits (split-level paired
                t-tests on seed-averaged metrics, BH within family).
Also summarizes the acceptance / lambda statistics logged while training guided_lesionpaste.

Outputs
  results_v2/phase4/patch_control_stats_hierarchical_5seeds.csv
  results_v2/phase4/lesionpaste_stats_hierarchical.csv
  results_v2/phase4/lesionpaste_aug_stats.csv
  results_v2/splits/multisplit_patch_stats.csv
  results_v2/tables/table_revision_blocks23.md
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

from scripts.run_hierarchical_exploratory import (
    ABL_METRICS, DOMAINS, MODELS, _adjust, _cache_runs, _compare, _count,
)
from src.stats.cluster_bootstrap import generate_cluster_weights, generate_seed_indices
from src.utils.config import load_yaml

SEEDS = (0, 1, 2, 3, 4)
PATCH5 = (("guided", "classic"), ("cutout_cutmix_patch_matched", "classic"),
          ("cutout_cutmix_patch_matched", "cutout_cutmix"), ("cutout_cutmix_patch_matched", "guided"))
LESIONPASTE = (("guided_lesionpaste", "guided"), ("guided_lesionpaste", "classic"),
               ("guided_lesionpaste", "cutout_cutmix"))


def hier_family(root: Path, name: str, comparisons, classes, n_boot: int, n_jobs: int, seed_idx) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for dom, subdir in DOMAINS.items():
        man = pd.read_csv(root / "results_v2" / "predictions" / f"{subdir}_manifest.csv")
        labels = man["label"].to_numpy(dtype=np.int64)
        w, inv, _ = generate_cluster_weights(man["cluster_id"].to_numpy(), n_boot=n_boot, seed=0)
        augs = sorted({a for pair in comparisons for a in pair})
        names = [f"{m}__{a}__seed{s}.npy" for m in MODELS for a in augs for s in SEEDS]
        print(f"[{name}/{dom}] bootstrapping {len(names)} runs ...", flush=True)
        res = _cache_runs(root, subdir, names, labels, inv, w, classes, False, n_jobs)
        for m in MODELS:
            for a, c in comparisons:
                pa, ba = zip(*[res[f"{m}__{a}__seed{s}.npy"] for s in SEEDS])
                pb, bb = zip(*[res[f"{m}__{c}__seed{s}.npy"] for s in SEEDS])
                for metric in ABL_METRICS:
                    rows.append({"family": name, "domain": dom, "model": m, "aug": a, "comparator": c,
                                 "metric": metric, "value": float(np.mean([p[metric] for p in pa])),
                                 **_compare(list(pa), list(ba), list(pb), list(bb), metric, seed_idx)})
    return _adjust(pd.DataFrame(rows))


def splits_patch(root: Path) -> pd.DataFrame:
    """Split-level paired t-tests for ResNet-50 on split_v1 (seeds 0-1) + rot1..rot4 (seeds 0-1)."""
    mets = ["macro_f1", "mel_recall", "balanced_accuracy", "ece"]
    augs = ["classic", "cutout_cutmix", "guided", "cutout_cutmix_patch_matched"]
    frames = []
    rot = pd.read_csv(root / "results_v2" / "splits" / "performance.csv")
    rot["split_id"] = rot["run_name"].str.extract(r"__(rot\d)__")
    rot["domain"] = rot["split"].map({"test": "ham10000_test", "isic2019_dedup": "isic2019_dedup"})
    frames.append(rot)
    ham = pd.read_csv(root / "results" / "performance.csv")
    ham = ham[ham["split"] == "test"].assign(split_id="v1", domain="ham10000_test")
    isic = pd.read_csv(root / "results_v2" / "isic2019_dedup_performance.csv").assign(split_id="v1", domain="isic2019_dedup")
    p4 = pd.read_csv(root / "results_v2" / "phase4" / "performance.csv")
    p4 = p4[p4["split"].isin(["test", "isic2019_dedup"])].copy()
    p4["split_id"] = "v1"
    p4["domain"] = p4["split"].map({"test": "ham10000_test", "isic2019_dedup": "isic2019_dedup"})
    frames += [ham, isic, p4]
    d = pd.concat(frames, ignore_index=True)
    d = d[(d["model"] == "resnet50") & d["aug"].isin(augs) & d["seed"].isin([0, 1]) & d["domain"].notna()]
    d = d.drop_duplicates(["domain", "aug", "split_id", "seed"])
    sm = d.groupby(["domain", "aug", "split_id"])[mets].mean()
    rows = []
    for dom in ("ham10000_test", "isic2019_dedup"):
        for a, c in (("cutout_cutmix_patch_matched", "classic"), ("cutout_cutmix_patch_matched", "guided"),
                     ("cutout_cutmix_patch_matched", "cutout_cutmix")):
            A, B = sm.loc[(dom, a)], sm.loc[(dom, c)]
            common = sorted(set(A.index) & set(B.index))
            for m in mets:
                x, y = A.loc[common, m].to_numpy(), B.loc[common, m].to_numpy()
                rows.append({"domain": dom, "aug": a, "comparator": c, "metric": m, "n_splits": len(common),
                             "mean_a": x.mean(), "mean_b": y.mean(), "mean_delta": (x - y).mean(),
                             "splits_positive": int(((x - y) > 0).sum()),
                             "p_ttest_rel": stats.ttest_rel(x, y).pvalue})
    out = pd.DataFrame(rows)
    out["p_bh"] = multipletests(out["p_ttest_rel"].to_numpy(), method="fdr_bh")[1]
    out["sig_bh"] = out["p_bh"] < 0.05
    return out


def lesionpaste_aug_stats(root: Path) -> pd.DataFrame:
    rows = []
    for m in MODELS:
        for s in SEEDS:
            f = root / "runs_v2" / "phase4" / f"{m}__guided_lesionpaste__seed{s}" / "aug_stats_per_epoch.csv"
            if f.exists():
                d = pd.read_csv(f)
                rows.append({"model": m, "seed": s, **d.drop(columns="epoch").mean().to_dict()})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--n-jobs", type=int, default=24)
    args = ap.parse_args()
    root = Path(__file__).resolve().parents[1]
    classes = list(load_yaml(str(root / "configs" / "data.yaml"))["ham10000"]["classes"])
    seed_idx = generate_seed_indices(5, args.n_boot, seed=1)
    cols = ["domain", "model", "aug", "comparator", "metric", "value", "delta", "seeds_positive",
            "hier_paired_ci_low", "hier_paired_ci_high", "hier_paired_p_adj", "seed_ttest_p_adj"]
    md = ["# Revision blocks 2-3", "", f"n_boot = {args.n_boot}; BH within each family and method.", ""]

    p5 = hier_family(root, "patch5", PATCH5, classes, args.n_boot, args.n_jobs, seed_idx)
    p5.to_csv(root / "results_v2" / "phase4" / "patch_control_stats_hierarchical_5seeds.csv", index=False)
    md += ["## Patch-size-matched control, 5 seeds", "",
           f"Significant (BH): hier_paired {_count(p5, 'hier_paired_sig')}, seed_ttest {_count(p5, 'seed_ttest_sig')}", "",
           p5[cols].round(4).to_markdown(index=False), ""]

    lp = hier_family(root, "lesionpaste", LESIONPASTE, classes, args.n_boot, args.n_jobs, seed_idx)
    lp.to_csv(root / "results_v2" / "phase4" / "lesionpaste_stats_hierarchical.csv", index=False)
    md += ["## Lesion-paste guided CutMix, 5 seeds", "",
           f"Significant (BH): hier_paired {_count(lp, 'hier_paired_sig')}, seed_ttest {_count(lp, 'seed_ttest_sig')}", "",
           lp[cols].round(4).to_markdown(index=False), ""]

    st = lesionpaste_aug_stats(root)
    st.to_csv(root / "results_v2" / "phase4" / "lesionpaste_aug_stats.csv", index=False)
    md += ["## Lesion-paste acceptance and lambda statistics (mean over epochs)", "",
           st.groupby("model").mean(numeric_only=True).drop(columns="seed").round(4).to_markdown(), ""]

    sp = splits_patch(root)
    sp.to_csv(root / "results_v2" / "splits" / "multisplit_patch_stats.csv", index=False)
    md += ["## Patch-matched control on five splits (ResNet-50, split-level paired t-test)", "",
           f"Significant after BH: {int(sp['sig_bh'].sum())}/{len(sp)}", "", sp.round(4).to_markdown(index=False), ""]

    out = root / "results_v2" / "tables" / "table_revision_blocks23.md"
    out.write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(l for l in md if l.startswith("##") or l.startswith("Significant")))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
