"""Phase 3 (T3.3): five-split replication (split_v1 + 4 rotated lesion-grouped splits).

The 10 lesion-grouped folds of configs/data.yaml are rotated so that the five test sets
(v1: folds 8-9, rot1: 2-3, rot2: 4-5, rot3: 6-7, rot4: 0-1) are disjoint and together cover
all 10,015 HAM10000 images. This script trains only the 4 rotations (default: 2 models x
5 policies x seeds {0,1} = 80 runs); split_v1 reuses the matching core-benchmark runs.
Comparisons are split-level paired t-tests on seed-averaged metrics (n = 5 splits).
"""

import argparse
import copy
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import torch
from scipy import stats as scipy_stats

from src.augment.compose import apply_batch_augmentations
from src.data.splits import create_stratified_group_splits
from src.train.trainer import run_training
from src.utils.config import load_run_configs, load_yaml
from src.utils.pipeline_io import (
    append_run_log,
    evaluate_run_and_cache,
    load_isic_dedup_df,
    sha256_short,
)


ROTATIONS = {
    "rot1": {"val_folds": [1], "test_folds": [2, 3]},
    "rot2": {"val_folds": [3], "test_folds": [4, 5]},
    "rot3": {"val_folds": [5], "test_folds": [6, 7]},
    "rot4": {"val_folds": [9], "test_folds": [0, 1]},
}


def _load_cfgs(root: Path, model: str, aug: str) -> Dict[str, Any]:
    """Load run configs; 'cutout_cutmix_patch_matched' is cutout_cutmix with guided's acceptance rates
    and accepted patch sizes (same overrides as run_phase4_ablation.py, pool from split_v1 training)."""
    if aug != "cutout_cutmix_patch_matched":
        return load_run_configs(model, aug, str(root / "configs"))
    cfgs = load_run_configs(model, "cutout_cutmix", str(root / "configs"))
    p4 = root / "results_v2" / "phase4"
    acc = pd.read_csv(p4 / "guided_acceptance.csv")
    row = acc[acc["config"] == "guided_tau0.2"].iloc[0]
    pool = str(p4 / "guided_patch_pool.npz")
    aug_cfg = cfgs["aug"]
    aug_cfg["name"] = aug
    aug_cfg["cutout"]["p"] = float(row["cutout_effective_p"])
    aug_cfg["p_mix"] = float(row["cutmix_effective_p"])
    aug_cfg["cutout"]["patch_pool_path"] = pool
    aug_cfg["cutmix"]["patch_pool_path"] = pool
    return cfgs


def generate_rotated_splits(root: Path, data_cfg: Dict[str, Any]) -> Dict[str, Path]:
    """Create and validate 4 rotated splits without lesion_id leakage."""
    out_paths: Dict[str, Path] = {}
    meta_csv = root / data_cfg["ham10000"]["metadata_csv"]
    for rot_name, cfg_ov in ROTATIONS.items():
        split_csv = root / "data" / "splits" / f"split_{rot_name}.csv"
        out_paths[rot_name] = split_csv
        if split_csv.exists():
            continue
        scfg = copy.deepcopy(data_cfg["split"])
        val_f = set(cfg_ov["val_folds"])
        test_f = set(cfg_ov["test_folds"])
        scfg["val_folds"] = sorted(val_f)
        scfg["test_folds"] = sorted(test_f)
        scfg["train_folds"] = [f for f in range(int(scfg["n_folds"])) if f not in val_f and f not in test_f]
        df = create_stratified_group_splits(meta_csv, scfg)
        split_csv.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(split_csv, index=False)
        print(f"Generated {split_csv} (n={len(df)})")
    return out_paths


def summarize_multisplit(root: Path, out_dir: Path, models: List[str], augs: List[str], seeds: List[int]) -> None:
    """Aggregate 5-split (split_v1 + rot1..rot4) means, inter-split stds, and paired split comparisons."""
    perf_rot = pd.read_csv(out_dir / "performance.csv")
    perf_rot["split_id"] = perf_rot["run_name"].str.extract(r"__(rot\d)__")
    perf_rot["domain"] = perf_rot["split"].map({"test": "ham10000_test", "isic2019_dedup": "isic2019_dedup", "val": "val"})

    # Include split_v1 from archived HAM test + Phase 1 dedup ISIC + Phase 4 guided_mixup_bg
    frames = [perf_rot]
    ham_v1 = pd.read_csv(root / "results" / "performance.csv")
    ham_v1 = ham_v1[(ham_v1["split"] == "test") & (ham_v1["model"].isin(models)) & (ham_v1["aug"].isin(augs)) & (ham_v1["seed"].isin(seeds))].copy()
    ham_v1["split_id"] = "v1"
    ham_v1["domain"] = "ham10000_test"
    frames.append(ham_v1)

    isic_v1_path = root / "results_v2" / "isic2019_dedup_performance.csv"
    if isic_v1_path.exists():
        isic_v1 = pd.read_csv(isic_v1_path)
        isic_v1 = isic_v1[(isic_v1["model"].isin(models)) & (isic_v1["aug"].isin(augs)) & (isic_v1["seed"].isin(seeds))].copy()
        isic_v1["split_id"] = "v1"
        isic_v1["domain"] = "isic2019_dedup"
        frames.append(isic_v1)

    p4_path = root / "results_v2" / "phase4" / "performance.csv"
    if p4_path.exists():
        p4 = pd.read_csv(p4_path)
        p4 = p4[(p4["split"].isin(["test", "isic2019_dedup"])) & (p4["model"].isin(models)) & (p4["aug"].isin(augs)) & (p4["seed"].isin(seeds))].copy()
        p4["split_id"] = "v1"
        p4["domain"] = p4["split"].map({"test": "ham10000_test", "isic2019_dedup": "isic2019_dedup"})
        frames.append(p4)

    all_df = pd.concat(frames, ignore_index=True)
    all_df = all_df[all_df["domain"].isin(["ham10000_test", "isic2019_dedup"])]

    split_means = all_df.groupby(["domain", "model", "aug", "split_id"], as_index=False)[
        ["macro_f1", "mel_recall", "balanced_accuracy", "ece"]
    ].mean()

    summary_rows: List[Dict[str, Any]] = []
    for (dom, model, aug), grp in split_means.groupby(["domain", "model", "aug"]):
        row: Dict[str, Any] = {"domain": dom, "model": model, "aug": aug, "n_splits": len(grp)}
        for m in ("macro_f1", "mel_recall", "balanced_accuracy", "ece"):
            row[f"{m}_mean"] = float(grp[m].mean())
            row[f"{m}_split_std"] = float(grp[m].std(ddof=1)) if len(grp) > 1 else 0.0
        summary_rows.append(row)
    sum_df = pd.DataFrame(summary_rows)

    # Paired split-level comparisons for guided vs classic & guided vs cutout_cutmix
    pair_rows: List[Dict[str, Any]] = []
    for dom in ("ham10000_test", "isic2019_dedup"):
        for model in models:
            for comp in ("classic", "cutout_cutmix"):
                sub_a = split_means[(split_means["domain"] == dom) & (split_means["model"] == model) & (split_means["aug"] == "guided")].set_index("split_id")
                sub_b = split_means[(split_means["domain"] == dom) & (split_means["model"] == model) & (split_means["aug"] == comp)].set_index("split_id")
                common = sorted(set(sub_a.index) & set(sub_b.index))
                if len(common) < 2:
                    continue
                for m in ("macro_f1", "mel_recall", "balanced_accuracy", "ece"):
                    diff = sub_a.loc[common, m].to_numpy() - sub_b.loc[common, m].to_numpy()
                    t_stat, p_t = scipy_stats.ttest_rel(sub_a.loc[common, m].to_numpy(), sub_b.loc[common, m].to_numpy())
                    pair_rows.append({
                        "domain": dom, "model": model, "comparison": f"guided_vs_{comp}", "metric": m,
                        "n_splits": len(common), "mean_delta": float(diff.mean()),
                        "std_delta": float(diff.std(ddof=1)), "t_stat": float(t_stat), "p_ttest_rel": float(p_t),
                    })
    pair_df = pd.DataFrame(pair_rows)
    pair_df.to_csv(out_dir / "multisplit_stats.csv", index=False)
    sum_df.to_csv(out_dir / "multisplit_summary.csv", index=False)

    tables_dir = root / "results_v2" / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    md = [
        "# Phase 3 (T3.3) — Réplication Multi-Splits (5 splits)",
        "",
        "## Moyennes et écarts-types inter-splits",
        sum_df.round(4).to_markdown(index=False),
        "",
        "## Comparaisons appariées sur splits",
        (pair_df.round(4).to_markdown(index=False) if not pair_df.empty else "_Aucune paire disponible._"),
        "",
    ]
    (tables_dir / "table_multisplit.md").write_text("\n".join(md), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 3 T3.3 multi-split replication")
    parser.add_argument("--models", nargs="+", default=["resnet50", "deit_small"])
    parser.add_argument("--augs", nargs="+", default=["classic", "cutout_cutmix", "mixup", "guided", "guided_mixup_bg"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--max-runs", type=int, default=0)
    parser.add_argument("--skip-summary", action="store_true",
                        help="Train/evaluate only; do not overwrite multisplit_summary/stats (used for added controls)")
    args = parser.parse_args()

    t0 = time.time()
    root = Path(__file__).resolve().parents[1]
    out_dir = root / "results_v2" / "splits"
    runs_dir = root / "runs_v2" / "splits"
    out_dir.mkdir(parents=True, exist_ok=True)
    runs_dir.mkdir(parents=True, exist_ok=True)

    data_cfg = load_yaml(root / "configs" / "data.yaml")
    split_paths = generate_rotated_splits(root, data_cfg)

    jobs = []
    for rot_name, split_csv in split_paths.items():
        for model in args.models:
            for aug in args.augs:
                for seed in args.seeds:
                    rname = f"{model}__{aug}__{rot_name}__seed{seed}"
                    jobs.append((rot_name, split_csv, model, aug, seed, rname))

    if args.dry_run:
        print(f"Planned T3.3 multi-split jobs: {len(jobs)}")
        for idx, (rot_name, _, model, aug, seed, rname) in enumerate(jobs, 1):
            done = (runs_dir / rname / "best.pt").exists() and (runs_dir / rname / "metrics.json").exists()
            print(f"  [{idx:02d}/{len(jobs)}] {rname} | done={done}")
        return

    isic_df = load_isic_dedup_df(root, data_cfg)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    executed = 0

    for idx, (rot_name, split_csv, model, aug, seed, rname) in enumerate(jobs, 1):
        run_dir = runs_dir / rname
        metrics_path = run_dir / "metrics.json"
        already_eval = False
        if (run_dir / "best.pt").exists() and metrics_path.exists():
            with open(metrics_path, "r", encoding="utf-8") as f:
                m_json = json.load(f)
            already_eval = ("test" in m_json) and ("isic2019_dedup" in m_json)

        if already_eval:
            print(f"[SKIP {idx}/{len(jobs)}] {rname}")
            continue
        if args.max_runs > 0 and executed >= args.max_runs:
            print(f"Reached --max-runs={args.max_runs}, stopping.")
            break

        cfgs = _load_cfgs(root, model, aug)
        if not (run_dir / "best.pt").exists():
            print(f"[TRAIN {idx}/{len(jobs)}] {rname}")
            run_training(
                configs=cfgs,
                seed=seed,
                resume=True,
                batch_augment_fn=apply_batch_augmentations,
                split_csv_override=split_csv,
                runs_dir_override=runs_dir,
                results_dir_override=out_dir,
                run_name_override=rname,
            )

        split_df = pd.read_csv(split_csv)
        ham_test_df = split_df[split_df["split"] == "test"].reset_index(drop=True)
        evaluate_run_and_cache(
            run_dir=run_dir,
            model_name=model,
            aug_label=aug,
            seed=seed,
            ham_test_df=ham_test_df,
            isic_df=isic_df,
            data_cfg=cfgs["data"],
            train_cfg=cfgs["train"],
            model_cfg=cfgs["model"],
            aug_cfg=cfgs["aug"],
            perf_csv=out_dir / "performance.csv",
            summary_csv=out_dir / "performance_summary.csv",
            pred_out_dir=out_dir / "predictions",
            device=device,
        )
        executed += 1

    if (out_dir / "performance.csv").exists() and not args.skip_summary:
        summarize_multisplit(root, out_dir, args.models, args.augs, args.seeds)

    append_run_log(
        root=root,
        phase_task="Phase3_T3.3_multisplit",
        command_or_artifact=f"python scripts/run_phase3_multisplit.py --models {' '.join(args.models)}",
        seed=",".join(map(str, args.seeds)),
        split="rot1..rot4+v1",
        duration_s=time.time() - t0,
        config_hash=f"data:{sha256_short(root / 'configs' / 'data.yaml')}",
        notes=f"Executed {executed} new T3.3 multi-split runs",
    )
    print(f"T3.3 complete in {time.time() - t0:.1f}s (new runs={executed})")


if __name__ == "__main__":
    main()
