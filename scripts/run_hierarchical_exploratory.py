"""Re-run exploratory comparisons with the two-level (seed x lesion) bootstrap.

Families (each corrected separately with Benjamini-Hochberg, per method):
  A. core   : 12-policy study, 5 seeds/model (replaces lesion-only rows of results_v2/stats_tests.csv,
              exploratory family: every policy vs classic on all metrics + guided vs
              cutout_cutmix / classic on secondary metrics; the 24 primary tests are excluded).
  B. ablate : Phase 4 ablations (t42-t49), 3 seeds, vs their pre-declared comparator
              (replaces results_v2/tables/table_guided_ablation.csv, which had no multiplicity control).
  D. patch  : patch-size-matched unguided control (cutout_cutmix_patch_matched, seeds 0-2) vs classic and
              cutout_cutmix, with guided vs classic on the same seeds as reference (post-hoc, exploratory).
  C. splits : 5-split replication (split-level paired t-test, already includes training variance);
              only adds BH/Holm adjustment to results_v2/splits/multisplit_stats.csv.

Methods for A/B: lesion_only (original, reference), hier_paired (primary), seed_ttest (sensitivity).
With 3 seeds the seed level of the bootstrap has only 10 distinct resamples, so B is
reported as descriptive; see the `n_seeds` column.

Outputs:
  results_v2/stats_tests_exploratory_hierarchical.csv
  results_v2/phase4/ablation_stats_hierarchical.csv
  results_v2/splits/multisplit_stats_adjusted.csv
  results_v2/phase4/patch_control_stats_hierarchical.csv (+ tables/table_patch_control_hierarchical.md)
  results_v2/tables/table_exploratory_hierarchical_summary.md
"""

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from statsmodels.stats.multitest import multipletests

from scripts.run_phase4_ablation import _build_jobs
from src.stats.cluster_bootstrap import (
    compute_bootstrap_metrics_for_run,
    generate_cluster_weights,
    generate_seed_indices,
    summarize_hierarchical_bootstrap,
    summarize_paired_bootstrap_across_seeds,
)
from src.utils.config import load_yaml

MODELS = ("resnet50", "efficientnet_b0", "deit_small")
CORE_AUGS = ("none", "classic", "randaug", "trivialaug", "cutout", "cutmix", "mixup",
             "cutout_cutmix", "cutout_mixup", "cutmix_mixup", "triple", "guided")
ALL_METRICS = ("accuracy", "balanced_accuracy", "macro_f1", "mel_recall", "ece", "brier", "macro_auc")
PRIMARY_METRICS = ("macro_f1", "mel_recall")
ABL_METRICS = ("macro_f1", "mel_recall", "balanced_accuracy", "ece")
DOMAINS = {"ham10000_test": "ham_test", "isic2019_dedup": "isic2019_dedup"}
METHODS = ("lesion_only", "hier_paired", "seed_ttest")


def _find_pred(root: Path, subdir: str, rname: str) -> Path:
    for base in ("phase6/predictions", "phase4/predictions", "predictions"):
        p = root / "results_v2" / base / subdir / rname
        if p.exists():
            return p
    raise FileNotFoundError(f"{subdir}/{rname}")


def _boot_run(path: Path, labels, inv, w, classes, include_auc):
    return compute_bootstrap_metrics_for_run(np.load(path), labels, inv, w, classes, include_auc=include_auc)


def _compare(pt_a, bt_a, pt_b, bt_b, metric, seed_idx) -> Dict[str, Any]:
    n = min(len(pt_a), len(pt_b))
    pt_a, bt_a, pt_b, bt_b = pt_a[:n], bt_a[:n], pt_b[:n], bt_b[:n]
    les = summarize_paired_bootstrap_across_seeds(pt_a, bt_a, pt_b, bt_b, metric)
    if seed_idx.shape[1] != n:
        # Draw seed indices uniformly over the n available seeds (do not fold a 5-seed draw with % n,
        # which would over-weight the lowest seed indices).
        seed_idx = generate_seed_indices(n, seed_idx.shape[0], seed=1)
    hp = summarize_hierarchical_bootstrap(pt_a, bt_a, pt_b, bt_b, metric, seed_idx)
    a = np.array([p[metric] for p in pt_a])
    b = np.array([p[metric] for p in pt_b])
    d = a - b
    p_t = float(stats.ttest_rel(a, b).pvalue) if n > 1 and d.std() > 0 else 1.0
    return {
        "n_seeds": n, "delta": les["delta"],
        "seed_sd_delta": float(d.std(ddof=1)) if n > 1 else np.nan,
        "seeds_positive": int((d > 0).sum()),
        "lesion_only_ci_low": les["IC95_low"], "lesion_only_ci_high": les["IC95_high"], "lesion_only_p": les["p_brut"],
        "hier_paired_ci_low": hp["IC95_low"], "hier_paired_ci_high": hp["IC95_high"], "hier_paired_p": hp["p_brut"],
        "seed_ttest_p": p_t,
    }


def _adjust(df: pd.DataFrame, method: str = "fdr_bh") -> pd.DataFrame:
    for m in METHODS:
        p = df[f"{m}_p"].fillna(1.0).to_numpy()
        df[f"{m}_p_adj"] = multipletests(p, alpha=0.05, method=method)[1]
        df[f"{m}_sig"] = df[f"{m}_p_adj"] < 0.05
    return df


def _cache_runs(root, subdir, run_names, labels, inv, w, classes, include_auc, n_jobs):
    paths = [_find_pred(root, subdir, r) for r in run_names]
    out = Parallel(n_jobs=n_jobs)(delayed(_boot_run)(p, labels, inv, w, classes, include_auc) for p in paths)
    return dict(zip(run_names, out))


def family_core(root: Path, classes: List[str], n_boot: int, n_jobs: int, seed_idx: np.ndarray) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for dom, subdir in DOMAINS.items():
        man = pd.read_csv(root / "results_v2" / "predictions" / f"{subdir}_manifest.csv")
        labels = man["label"].to_numpy(dtype=np.int64)
        w, inv, _ = generate_cluster_weights(man["cluster_id"].to_numpy(), n_boot=n_boot, seed=0)
        names = [f"{m}__{a}__seed{s}.npy" for m in MODELS for a in CORE_AUGS for s in range(5)]
        print(f"[core/{dom}] bootstrapping {len(names)} runs ...", flush=True)
        res = _cache_runs(root, subdir, names, labels, inv, w, classes, True, n_jobs)
        for m in MODELS:
            def get(a):
                pts, bts = zip(*[res[f"{m}__{a}__seed{s}.npy"] for s in range(5)])
                return list(pts), list(bts)
            for a in CORE_AUGS:
                comps = ["classic"] if a != "guided" else ["classic", "cutout_cutmix"]
                for c in comps:
                    if a == c:
                        continue
                    ga, gb = get(a), get(c)
                    for metric in ALL_METRICS:
                        if a == "guided" and metric in PRIMARY_METRICS:
                            continue  # primary family handled by run_hierarchical_stats.py
                        rows.append({"family": "core", "domain": dom, "model": m, "aug": a, "comparator": c,
                                     "metric": metric, **_compare(*ga, *gb, metric, seed_idx)})
    return _adjust(pd.DataFrame(rows))


def family_ablation(root: Path, classes: List[str], n_boot: int, n_jobs: int, seed_idx: np.ndarray) -> pd.DataFrame:
    jobs = _build_jobs(["t42", "t43", "t44", "t45", "t46", "t48", "t49"], 0.5, 0.5)
    groups: Dict[Tuple[str, str, str, str], List[int]] = {}
    for j in jobs:
        groups.setdefault((j.stage, j.model, j.aug_label, j.comparator_aug), []).append(j.seed)
    rows: List[Dict[str, Any]] = []
    for dom, subdir in DOMAINS.items():
        man = pd.read_csv(root / "results_v2" / "predictions" / f"{subdir}_manifest.csv")
        labels = man["label"].to_numpy(dtype=np.int64)
        w, inv, _ = generate_cluster_weights(man["cluster_id"].to_numpy(), n_boot=n_boot, seed=0)
        needed = set()
        for (_, m, a, c), seeds in groups.items():
            for s in seeds:
                needed.add(f"{m}__{a}__seed{s}.npy")
                needed.add(f"{m}__{c}__seed{s}.npy")
        names = sorted(needed)
        print(f"[ablation/{dom}] bootstrapping {len(names)} runs ...", flush=True)
        res = _cache_runs(root, subdir, names, labels, inv, w, classes, False, n_jobs)
        for (stage, m, a, c), seeds in sorted(groups.items()):
            seeds = sorted(seeds)
            pa, ba = zip(*[res[f"{m}__{a}__seed{s}.npy"] for s in seeds])
            pb, bb = zip(*[res[f"{m}__{c}__seed{s}.npy"] for s in seeds])
            for metric in ABL_METRICS:
                rows.append({"family": "ablation", "stage": stage, "domain": dom, "model": m, "aug": a,
                             "comparator": c, "metric": metric,
                             "value": float(np.mean([p[metric] for p in pa])),
                             **_compare(list(pa), list(ba), list(pb), list(bb), metric, seed_idx)})
    return _adjust(pd.DataFrame(rows))


PATCH_COMPARISONS = (("guided", "classic"), ("cutout_cutmix_patch_matched", "classic"),
                     ("cutout_cutmix_patch_matched", "cutout_cutmix"))


def family_patch_control(root: Path, classes: List[str], n_boot: int, n_jobs: int, seed_idx: np.ndarray) -> pd.DataFrame:
    seeds = (0, 1, 2)
    rows: List[Dict[str, Any]] = []
    for dom, subdir in DOMAINS.items():
        man = pd.read_csv(root / "results_v2" / "predictions" / f"{subdir}_manifest.csv")
        labels = man["label"].to_numpy(dtype=np.int64)
        w, inv, _ = generate_cluster_weights(man["cluster_id"].to_numpy(), n_boot=n_boot, seed=0)
        augs = sorted({a for pair in PATCH_COMPARISONS for a in pair})
        names = [f"{m}__{a}__seed{s}.npy" for m in MODELS for a in augs for s in seeds]
        print(f"[patch/{dom}] bootstrapping {len(names)} runs ...", flush=True)
        res = _cache_runs(root, subdir, names, labels, inv, w, classes, False, n_jobs)
        for m in MODELS:
            for a, c in PATCH_COMPARISONS:
                pa, ba = zip(*[res[f"{m}__{a}__seed{s}.npy"] for s in seeds])
                pb, bb = zip(*[res[f"{m}__{c}__seed{s}.npy"] for s in seeds])
                for metric in ABL_METRICS:
                    rows.append({"family": "patch_control", "domain": dom, "model": m, "aug": a, "comparator": c,
                                 "metric": metric, "value": float(np.mean([p[metric] for p in pa])),
                                 **_compare(list(pa), list(ba), list(pb), list(bb), metric, seed_idx)})
    return _adjust(pd.DataFrame(rows))


def family_splits(root: Path) -> pd.DataFrame:
    df = pd.read_csv(root / "results_v2" / "splits" / "multisplit_stats.csv")
    df["p_bh"] = multipletests(df["p_ttest_rel"].to_numpy(), method="fdr_bh")[1]
    df["p_holm"] = multipletests(df["p_ttest_rel"].to_numpy(), method="holm")[1]
    df["sig_bh"] = df["p_bh"] < 0.05
    return df


def _count(df: pd.DataFrame, col: str) -> str:
    return f"{int(df[col].sum())}/{len(df)}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--n-jobs", type=int, default=24)
    ap.add_argument("--families", nargs="+", default=["core", "ablation", "patch", "splits"])
    args = ap.parse_args()
    root = Path(__file__).resolve().parents[1]
    classes = list(load_yaml(str(root / "configs" / "data.yaml"))["ham10000"]["classes"])
    seed_idx = generate_seed_indices(5, args.n_boot, seed=1)

    md = ["# Exploratory analyses — seed x lesion hierarchical bootstrap", "",
          f"n_boot = {args.n_boot}; BH-FDR within each family and method.", ""]
    if "core" in args.families:
        core = family_core(root, classes, args.n_boot, args.n_jobs, seed_idx)
        core.to_csv(root / "results_v2" / "stats_tests_exploratory_hierarchical.csv", index=False)
        md += ["## A. Core 12-policy exploratory family (5 seeds)", "",
               f"Significant (BH): lesion_only {_count(core, 'lesion_only_sig')}, "
               f"hier_paired {_count(core, 'hier_paired_sig')}, seed_ttest {_count(core, 'seed_ttest_sig')}", "",
               core[core.hier_paired_sig | core.lesion_only_sig][
                   ["domain", "model", "aug", "comparator", "metric", "delta", "seeds_positive",
                    "hier_paired_ci_low", "hier_paired_ci_high", "lesion_only_p_adj", "hier_paired_p_adj", "seed_ttest_p_adj"]
               ].round(4).to_markdown(index=False), ""]
    if "ablation" in args.families:
        abl = family_ablation(root, classes, args.n_boot, args.n_jobs, seed_idx)
        abl.to_csv(root / "results_v2" / "phase4" / "ablation_stats_hierarchical.csv", index=False)
        md += ["## B. Phase 4 ablations (3 seeds — descriptive)", "",
               f"Significant (BH): lesion_only {_count(abl, 'lesion_only_sig')}, "
               f"hier_paired {_count(abl, 'hier_paired_sig')}, seed_ttest {_count(abl, 'seed_ttest_sig')}", "",
               abl[["stage", "domain", "model", "aug", "comparator", "metric", "delta", "seeds_positive",
                    "hier_paired_ci_low", "hier_paired_ci_high", "lesion_only_p_adj", "hier_paired_p_adj", "seed_ttest_p_adj"]
                   ].round(4).to_markdown(index=False), ""]
    if "patch" in args.families:
        pc = family_patch_control(root, classes, args.n_boot, args.n_jobs, seed_idx)
        pc.to_csv(root / "results_v2" / "phase4" / "patch_control_stats_hierarchical.csv", index=False)
        pc_md = ["# Patch-size-matched control vs classic / cutout_cutmix (3 seeds, post-hoc, BH within family)", "",
                 f"Significant (BH): hier_paired {_count(pc, 'hier_paired_sig')}, seed_ttest {_count(pc, 'seed_ttest_sig')}", "",
                 pc[["domain", "model", "aug", "comparator", "metric", "value", "delta", "seeds_positive",
                     "hier_paired_ci_low", "hier_paired_ci_high", "hier_paired_p_adj", "seed_ttest_p_adj"]
                    ].round(4).to_markdown(index=False), ""]
        (root / "results_v2" / "tables" / "table_patch_control_hierarchical.md").write_text("\n".join(pc_md) + "\n", encoding="utf-8")
        print(pc_md[2])
    if "splits" in args.families:
        spl = family_splits(root)
        spl.to_csv(root / "results_v2" / "splits" / "multisplit_stats_adjusted.csv", index=False)
        md += ["## C. 5-split replication (split-level paired t-test)", "",
               f"Significant raw: {int((spl.p_ttest_rel < 0.05).sum())}/{len(spl)}; after BH: {_count(spl, 'sig_bh')}", "",
               spl.round(4).to_markdown(index=False), ""]
    out_md = root / "results_v2" / "tables" / "table_exploratory_hierarchical_summary.md"
    out_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(l for l in md if l.startswith("Significant") or l.startswith("##")))
    print(f"Wrote {out_md}")


if __name__ == "__main__":
    main()
