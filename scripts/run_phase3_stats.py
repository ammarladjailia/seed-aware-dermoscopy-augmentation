"""Phase 3 (T3.1-T3.6): Hierarchical paired cluster bootstrap by lesion_id with Holm/BH corrections."""

import argparse
import csv
import hashlib
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from src.stats.cluster_bootstrap import (
    compute_bootstrap_metrics_for_run,
    generate_cluster_weights,
    summarize_paired_bootstrap,
)
from src.stats.tests import paired_comparison
from src.utils.config import load_yaml


PRIMARY_METRICS = ("macro_f1", "mel_recall")
SECONDARY_METRICS = ("balanced_accuracy", "ece", "macro_auc", "brier", "accuracy")
ALL_PERF_METRICS = PRIMARY_METRICS + SECONDARY_METRICS


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred-dir", type=str, default="results_v2/predictions")
    parser.add_argument("--out-dir", type=str, default="results_v2")
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    t0 = time.time()
    root = Path(__file__).resolve().parents[1]
    pred_dir = root / args.pred_dir
    out_dir = root / args.out_dir
    tables_dir = out_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    data_cfg = load_yaml(root / "configs" / "data.yaml")
    classes = list(data_cfg["ham10000"]["classes"])

    domains = [
        ("ham10000_test", pred_dir / "ham_test_manifest.csv", pred_dir / "ham_test"),
        ("isic2019_dedup", pred_dir / "isic2019_dedup_manifest.csv", pred_dir / "isic2019_dedup"),
    ]

    all_stat_rows: List[Dict[str, Any]] = []
    seed_desc_rows: List[Dict[str, Any]] = []
    per_class_ci_rows: List[Dict[str, Any]] = []

    for dom_name, manifest_path, probs_dir in domains:
        t_dom = time.time()
        manifest = pd.read_csv(manifest_path)
        labels = manifest["label"].to_numpy(dtype=np.int64)
        clusters = manifest["cluster_id"].to_numpy(dtype=str)
        W, img_cluster_idx, n_clusters = generate_cluster_weights(clusters, n_boot=args.n_boot, seed=args.seed)
        print(f"[{dom_name}] N={len(manifest)}, clusters={n_clusters}, n_boot={args.n_boot}")

        # Group available run prediction files by (model, aug)
        npy_files = sorted(probs_dir.glob("*.npy"))
        grouped_runs: Dict[tuple, List[tuple]] = {}
        for f in npy_files:
            rname = f.stem
            parts = rname.split("__")
            model_name, aug_name, seed = parts[0], parts[1], int(parts[2].replace("seed", ""))
            grouped_runs.setdefault((model_name, aug_name), []).append((seed, rname, f))

        # Compute point + bootstrap distributions per run, then average over seeds per (model, aug)
        policy_point: Dict[tuple, Dict[str, float]] = {}
        policy_boot: Dict[tuple, Dict[str, np.ndarray]] = {}
        policy_seed_pts: Dict[tuple, Dict[int, Dict[str, float]]] = {}

        # Metrics to compute bootstrap distributions for (deduplicated: mel_recall is also in {c}_recall)
        metrics_to_track = list(
            dict.fromkeys(list(ALL_PERF_METRICS) + [f"{c}_f1" for c in classes] + [f"{c}_recall" for c in classes])
        )

        for (model_name, aug_name), run_list in sorted(grouped_runs.items()):
            run_list = sorted(run_list, key=lambda x: x[0])
            pts_by_seed: Dict[int, Dict[str, float]] = {}
            boots_sum = {m: np.zeros(args.n_boot, dtype=np.float64) for m in metrics_to_track}

            for seed, rname, fpath in run_list:
                probs = np.load(fpath)
                pt, bt = compute_bootstrap_metrics_for_run(
                    probs, labels, img_cluster_idx, W, classes, ece_bins=15, include_auc=True
                )
                pts_by_seed[seed] = pt
                for m in metrics_to_track:
                    boots_sum[m] += bt[m]

            n_seeds = len(run_list)
            policy_seed_pts[(model_name, aug_name)] = pts_by_seed
            policy_point[(model_name, aug_name)] = {
                m: float(np.mean([pts_by_seed[s][m] for s in pts_by_seed])) for m in metrics_to_track
            }
            policy_boot[(model_name, aug_name)] = {m: boots_sum[m] / float(n_seeds) for m in metrics_to_track}

        # Single-policy summary tables with 95% cluster bootstrap CIs (T3.5)
        ci_table_rows = []
        for (model_name, aug_name), pts_by_seed in sorted(policy_seed_pts.items()):
            n_seeds = len(pts_by_seed)
            row_ci: Dict[str, Any] = {"model": model_name, "aug": aug_name, "n_seeds": n_seeds}
            for m in ALL_PERF_METRICS:
                vals = [pts_by_seed[s][m] for s in sorted(pts_by_seed)]
                mean_v = float(np.mean(vals))
                std_v = float(np.std(vals, ddof=1)) if n_seeds > 1 else 0.0
                b_arr = policy_boot[(model_name, aug_name)][m]
                lo, hi = np.quantile(b_arr, [0.025, 0.975])
                row_ci[m] = f"{mean_v:.4f} ± {std_v:.4f} [{lo:.4f}, {hi:.4f}]"
                row_ci[f"{m}_mean"] = mean_v
                row_ci[f"{m}_std"] = std_v
                row_ci[f"{m}_ci95_low"] = float(lo)
                row_ci[f"{m}_ci95_high"] = float(hi)
            ci_table_rows.append(row_ci)

            # Per-class CI rows
            for cname in classes:
                r_pc: Dict[str, Any] = {"domain": dom_name, "model": model_name, "aug": aug_name, "class": cname, "n_seeds": n_seeds}
                for stat_k in ("f1", "recall"):
                    col = f"{cname}_{stat_k}"
                    vals = [pts_by_seed[s][col] for s in sorted(pts_by_seed)]
                    b_arr = policy_boot[(model_name, aug_name)][col]
                    lo, hi = np.quantile(b_arr, [0.025, 0.975])
                    r_pc[f"{stat_k}_mean"] = float(np.mean(vals))
                    r_pc[f"{stat_k}_std"] = float(np.std(vals, ddof=1)) if n_seeds > 1 else 0.0
                    r_pc[f"{stat_k}_ci95_low"] = float(lo)
                    r_pc[f"{stat_k}_ci95_high"] = float(hi)
                per_class_ci_rows.append(r_pc)

        ci_df = pd.DataFrame(ci_table_rows)
        prefix = "table_main_test_ci" if dom_name == "ham10000_test" else "table_external_isic2019_dedup_ci"
        ci_df.to_csv(tables_dir / f"{prefix}.csv", index=False)
        disp_cols = ["model", "aug", "n_seeds", "macro_f1", "mel_recall", "balanced_accuracy", "ece", "macro_auc"]
        ci_df[disp_cols].to_markdown(tables_dir / f"{prefix}.md", index=False)

        # Paired comparisons:
        # 1) Primary family: guided vs cutout_cutmix and guided vs classic, on PRIMARY_METRICS
        # 2) Exploratory family:
        #    - guided vs cutout_cutmix and guided vs classic on SECONDARY_METRICS
        #    - every other aug vs classic on ALL_PERF_METRICS
        models = sorted({m for (m, _) in policy_point.keys()})
        for model_name in models:
            augs = sorted({a for (m, a) in policy_point.keys() if m == model_name})
            for aug_a in augs:
                comparators = ["classic"]
                if aug_a == "guided" and "cutout_cutmix" in augs:
                    comparators = ["cutout_cutmix", "classic"]
                for comp_b in comparators:
                    if aug_a == comp_b or (model_name, comp_b) not in policy_point:
                        continue
                    comp_label = f"{aug_a}_vs_{comp_b}"

                    # Compute paired bootstrap using common seeds (all seeds match per model, 5 for resnet50, 3 for others)
                    seeds_a = sorted(policy_seed_pts[(model_name, aug_a)].keys())
                    seeds_b = sorted(policy_seed_pts[(model_name, comp_b)].keys())
                    common_seeds = sorted(set(seeds_a) & set(seeds_b))

                    for metric in ALL_PERF_METRICS:
                        is_primary = (aug_a == "guided") and (comp_b in ("cutout_cutmix", "classic")) and (metric in PRIMARY_METRICS)
                        family = "primary" if is_primary else "exploratory"

                        pt_a = policy_point[(model_name, aug_a)][metric]
                        pt_b = policy_point[(model_name, comp_b)][metric]
                        b_a = policy_boot[(model_name, aug_a)][metric]
                        b_b = policy_boot[(model_name, comp_b)][metric]
                        res = summarize_paired_bootstrap(pt_a, pt_b, b_a, b_b)

                        all_stat_rows.append(
                            {
                                "domain": dom_name,
                                "model": model_name,
                                "comparison": comp_label,
                                "aug": aug_a,
                                "comparator": comp_b,
                                "metric": metric,
                                "n_seeds": len(common_seeds),
                                "delta": res["delta"],
                                "IC95_low": res["IC95_low"],
                                "IC95_high": res["IC95_high"],
                                "p_brut": res["p_brut"],
                                "p_adj": 1.0,
                                "significant_05": False,
                                "family": family,
                                "method": "cluster_bootstrap_lesion_id",
                            }
                        )

                        # Descriptive seed-level stats (T3.2)
                        vals_a = np.array([policy_seed_pts[(model_name, aug_a)][s][metric] for s in common_seeds], dtype=float)
                        vals_b = np.array([policy_seed_pts[(model_name, comp_b)][s][metric] for s in common_seeds], dtype=float)
                        seed_res = paired_comparison(vals_a, vals_b)
                        seed_desc_rows.append(
                            {
                                "domain": dom_name,
                                "model": model_name,
                                "comparison": comp_label,
                                "metric": metric,
                                "n_seeds": len(common_seeds),
                                "mean_a": float(np.mean(vals_a)),
                                "std_a": float(np.std(vals_a, ddof=1)) if len(vals_a) > 1 else 0.0,
                                "mean_b": float(np.mean(vals_b)),
                                "std_b": float(np.std(vals_b, ddof=1)) if len(vals_b) > 1 else 0.0,
                                "seed_mean_diff": seed_res["mean_diff"],
                                "seed_deltas": ";".join(f"{d:+.4f}" for d in (vals_a - vals_b)),
                                "cohens_d": seed_res["cohens_d"],
                                "wilcoxon_or_ttest": seed_res["test_used"],
                                "seed_p_descriptive_only": seed_res["p_value"],
                            }
                        )

        print(f"[{dom_name}] bootstrap finished in {time.time() - t_dom:.1f}s")

    stats_df = pd.DataFrame(all_stat_rows)
    # Apply Holm on the 24-test primary family; BH/FDR on exploratory family
    prim_mask = stats_df["family"] == "primary"
    expl_mask = stats_df["family"] == "exploratory"

    if prim_mask.any():
        rej_p, padj_p, _, _ = multipletests(stats_df.loc[prim_mask, "p_brut"].to_numpy(), alpha=0.05, method="holm")
        stats_df.loc[prim_mask, "p_adj"] = padj_p
        stats_df.loc[prim_mask, "significant_05"] = rej_p

    if expl_mask.any():
        rej_e, padj_e, _, _ = multipletests(stats_df.loc[expl_mask, "p_brut"].to_numpy(), alpha=0.05, method="fdr_bh")
        stats_df.loc[expl_mask, "p_adj"] = padj_e
        stats_df.loc[expl_mask, "significant_05"] = rej_e

    stats_df.to_csv(out_dir / "stats_tests.csv", index=False)
    pd.DataFrame(seed_desc_rows).to_csv(out_dir / "seed_descriptive_stats.csv", index=False)

    pc_df = pd.DataFrame(per_class_ci_rows)
    pc_df.to_csv(tables_dir / "table_per_class_ci.csv", index=False)
    # Compact markdown for key policies + rare classes
    pc_sub = pc_df[pc_df["aug"].isin(["none", "classic", "cutout_cutmix", "mixup", "guided"])].copy()
    pc_sub["f1_ci"] = pc_sub.apply(lambda r: f"{r['f1_mean']:.4f} [{r['f1_ci95_low']:.4f}, {r['f1_ci95_high']:.4f}]", axis=1)
    pc_sub["recall_ci"] = pc_sub.apply(lambda r: f"{r['recall_mean']:.4f} [{r['recall_ci95_low']:.4f}, {r['recall_ci95_high']:.4f}]", axis=1)
    pc_sub[["domain", "model", "aug", "class", "n_seeds", "f1_ci", "recall_ci"]].to_markdown(
        tables_dir / "table_per_class_ci.md", index=False
    )

    prim_df = stats_df[prim_mask].sort_values(["domain", "metric", "model", "comparison"])
    prim_df.to_markdown(tables_dir / "table_primary_tests.md", index=False)

    print(f"\n=== PRIMARY FAMILY ({int(prim_mask.sum())} tests, Holm) ===")
    print(prim_df[["domain", "model", "comparison", "metric", "delta", "IC95_low", "IC95_high", "p_brut", "p_adj", "significant_05"]].to_string(index=False))
    print(f"\n=== EXPLORATORY SIGNIFICANT ({int((expl_mask & stats_df['significant_05']).sum())} / {int(expl_mask.sum())} tests, BH/FDR) ===")
    print(f"Total runtime: {time.time() - t0:.1f}s")

    # Log to output/run_log.csv
    plan_hash = hashlib.sha256((root / "output" / "analysis_plan.md").read_bytes()).hexdigest()
    data_hash = hashlib.sha256((root / "configs" / "data.yaml").read_bytes()).hexdigest()
    log_path = root / "output" / "run_log.csv"
    with open(log_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "Phase3_T3.1-T3.6(no_T3.3)",
            f"python scripts/run_phase3_stats.py --n-boot {args.n_boot}",
            "all(0-4 resnet50; 0-2 effnet/deit)",
            "ham10000_test + isic2019_dedup",
            f"{time.time() - t0:.1f}",
            f"data:{data_hash[:12]}",
            plan_hash,
            f"primary={int(prim_mask.sum())}, sig_primary={int((prim_mask & stats_df['significant_05']).sum())}, exploratory={int(expl_mask.sum())}",
        ])


if __name__ == "__main__":
    main()
