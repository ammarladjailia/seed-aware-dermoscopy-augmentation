"""Threshold-free metrics (melanoma one-vs-rest AUROC and macro AUROC) for all 36 configurations x 5 seeds.

Outputs (results_v2/auroc/):
  auroc_all_runs.csv            point estimates per run and domain
  auroc_primary_hier.csv        guided vs classic / cutout_cutmix, paired seed x lesion bootstrap,
                                Holm-corrected within this secondary 24-comparison family
Uses the cached test probabilities and the same bootstrap code as run_hierarchical_stats.py.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from src.stats.cluster_bootstrap import (
    compute_bootstrap_metrics_for_run,
    generate_cluster_weights,
    generate_seed_indices,
    summarize_hierarchical_bootstrap,
)
from src.utils.config import load_yaml

MODELS = ("resnet50", "efficientnet_b0", "deit_small")
AUGS = ("none", "classic", "randaug", "trivialaug", "cutout", "cutmix", "mixup", "cutout_cutmix",
        "cutout_mixup", "cutmix_mixup", "triple", "guided")
COMPARATORS = ("classic", "cutout_cutmix")
METRICS = ("mel_auc", "macro_auc")
SEEDS = range(5)


def pred_path(root: Path, subdir: str, rname: str) -> Path:
    p6 = root / "results_v2" / "phase6" / "predictions" / subdir / rname
    return p6 if p6.exists() else root / "results_v2" / "predictions" / subdir / rname


def main(n_boot: int = 10000, boot_seed: int = 0) -> None:
    root = Path(__file__).resolve().parents[1]
    classes = list(load_yaml(str(root / "configs" / "data.yaml"))["ham10000"]["classes"])
    out = root / "results_v2" / "auroc"
    out.mkdir(parents=True, exist_ok=True)
    idx_paired = generate_seed_indices(len(SEEDS), n_boot, seed=boot_seed + 1)

    point_rows, rows = [], []
    for dom in ("ham_test", "isic2019_dedup"):
        man = pd.read_csv(root / "results_v2" / "predictions" / f"{dom}_manifest.csv")
        labels = man["label"].to_numpy(dtype=np.int64)
        w1, inv, _ = generate_cluster_weights(man["cluster_id"].to_numpy(), n_boot=1, seed=boot_seed)
        w, inv, n_cl = generate_cluster_weights(man["cluster_id"].to_numpy(), n_boot=n_boot, seed=boot_seed)
        print(f"[{dom}] n={len(labels)} clusters={n_cl}", flush=True)
        for model in MODELS:
            cache = {}
            for aug in AUGS:
                pts, bts = [], []
                for s in SEEDS:
                    probs = np.load(pred_path(root, dom, f"{model}__{aug}__seed{s}.npy"))
                    need_boot = aug in ("guided",) + COMPARATORS
                    pt, bt = compute_bootstrap_metrics_for_run(probs, labels, inv, w if need_boot else w1,
                                                               classes, include_auc=True)
                    point_rows.append({"domain": dom, "model": model, "aug": aug, "seed": s,
                                       "mel_auc": pt["mel_auc"], "macro_auc": pt["macro_auc"]})
                    pts.append(pt)
                    bts.append(bt)
                cache[aug] = (pts, bts)
            pt_g, bt_g = cache["guided"]
            for comp in COMPARATORS:
                pt_c, bt_c = cache[comp]
                for metric in METRICS:
                    hp = summarize_hierarchical_bootstrap(pt_g, bt_g, pt_c, bt_c, metric, idx_paired)
                    d = np.array([p[metric] for p in pt_g]) - np.array([p[metric] for p in pt_c])
                    rows.append({"domain": dom, "model": model, "comparison": f"guided_vs_{comp}", "metric": metric,
                                 "delta": hp["delta"], "seeds_positive": int((d > 0).sum()),
                                 "ci_low": hp["IC95_low"], "ci_high": hp["IC95_high"], "p": hp["p_brut"]})
            print(f"  {model} done", flush=True)

    pd.DataFrame(point_rows).to_csv(out / "auroc_all_runs.csv", index=False)
    df = pd.DataFrame(rows)
    df["p_holm"] = multipletests(df["p"].to_numpy(), method="holm")[1]
    df["sig"] = df["p_holm"] < 0.05
    df.to_csv(out / "auroc_primary_hier.csv", index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
