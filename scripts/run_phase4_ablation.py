"""Phase 4 (T4.2-T4.6, T4.8-T4.10): Guided ablation, controls, sensitivities, and CI table."""

import argparse
import copy
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import torch

from scripts.run_phase4_calibration import export_guided_patch_pool, run_t41_acceptance
from src.augment.compose import apply_batch_augmentations
from src.stats.cluster_bootstrap import (
    compute_bootstrap_metrics_for_run,
    generate_cluster_weights,
    summarize_paired_bootstrap_across_seeds,
)
from src.train.trainer import run_training
from src.utils.config import load_run_configs, load_yaml
from src.utils.pipeline_io import (
    append_run_log,
    evaluate_run_and_cache,
    load_isic_dedup_df,
    sha256_short,
)


@dataclass
class Phase4Job:
    stage: str
    model: str
    aug_base: str
    aug_label: str
    seed: int
    run_name: str
    comparator_aug: str
    imbalance_override: Optional[str] = None
    patience_override: Optional[int] = None
    tau_override: Optional[float] = None
    guided_cutout: Optional[bool] = None
    guided_cutmix: Optional[bool] = None
    use_lesion_target: Optional[bool] = None
    cutout_p_override: Optional[float] = None
    p_mix_override: Optional[float] = None
    mask_perturb: Optional[str] = None
    patch_pool_override: Optional[str] = None
    track_aug_stats: bool = False


def _build_jobs(
    stages: List[str],
    eff_cutout_p: float,
    eff_cutmix_p: float,
    patch_pool_path: Optional[str] = None,
) -> List[Phase4Job]:
    jobs: List[Phase4Job] = []

    if "t42" in stages:
        for model in ("resnet50", "deit_small"):
            for tau in (0.1, 0.3, 0.4):
                label = f"guided_tau{tau:.1f}"
                for seed in (0, 1, 2):
                    jobs.append(Phase4Job(
                        stage="t42", model=model, aug_base="guided", aug_label=label,
                        seed=seed, run_name=f"{model}__{label}__seed{seed}",
                        comparator_aug="guided", tau_override=tau, track_aug_stats=True,
                    ))

    if "t43" in stages:
        for model in ("resnet50", "deit_small"):
            for seed in (0, 1, 2):
                # (rejection=True, target=lam_area)
                jobs.append(Phase4Job(
                    stage="t43", model=model, aug_base="guided", aug_label="guided_rej_only",
                    seed=seed, run_name=f"{model}__guided_rej_only__seed{seed}",
                    comparator_aug="cutout_cutmix", use_lesion_target=False,
                ))
                # (rejection=False, target=lam_lesion)
                jobs.append(Phase4Job(
                    stage="t43", model=model, aug_base="guided", aug_label="guided_target_only",
                    seed=seed, run_name=f"{model}__guided_target_only__seed{seed}",
                    comparator_aug="cutout_cutmix", guided_cutout=False, guided_cutmix=False, use_lesion_target=True,
                ))
                # Matched-intensity cutout_cutmix
                jobs.append(Phase4Job(
                    stage="t43", model=model, aug_base="cutout_cutmix", aug_label="cutout_cutmix_matched",
                    seed=seed, run_name=f"{model}__cutout_cutmix_matched__seed{seed}",
                    comparator_aug="guided", cutout_p_override=eff_cutout_p, p_mix_override=eff_cutmix_p,
                ))
        for model in ("resnet50", "efficientnet_b0", "deit_small"):
            for seed in (0, 1, 2):
                # Patch-size-matched and probability-matched unguided cutout_cutmix
                jobs.append(Phase4Job(
                    stage="t43", model=model, aug_base="cutout_cutmix", aug_label="cutout_cutmix_patch_matched",
                    seed=seed, run_name=f"{model}__cutout_cutmix_patch_matched__seed{seed}",
                    comparator_aug="guided", cutout_p_override=eff_cutout_p, p_mix_override=eff_cutmix_p,
                    patch_pool_override=patch_pool_path,
                ))

    if "t43s34" in stages:
        # Revision: extend the patch-size-matched control to seeds 3-4 (5 seeds in total).
        for model in ("resnet50", "efficientnet_b0", "deit_small"):
            for seed in (3, 4):
                jobs.append(Phase4Job(
                    stage="t43", model=model, aug_base="cutout_cutmix", aug_label="cutout_cutmix_patch_matched",
                    seed=seed, run_name=f"{model}__cutout_cutmix_patch_matched__seed{seed}",
                    comparator_aug="guided", cutout_p_override=eff_cutout_p, p_mix_override=eff_cutmix_p,
                    patch_pool_override=patch_pool_path,
                ))

    if "lp" in stages:
        # Revision: guided CutMix that pastes the partner's lesion box (configs/aug/guided_lesionpaste.yaml).
        for model in ("resnet50", "efficientnet_b0", "deit_small"):
            for seed in (0, 1, 2, 3, 4):
                jobs.append(Phase4Job(
                    stage="lp", model=model, aug_base="guided_lesionpaste", aug_label="guided_lesionpaste",
                    seed=seed, run_name=f"{model}__guided_lesionpaste__seed{seed}",
                    comparator_aug="guided", track_aug_stats=True,
                ))

    if "t44" in stages:
        for model in ("resnet50", "efficientnet_b0", "deit_small"):
            for seed in (0, 1, 2):
                jobs.append(Phase4Job(
                    stage="t44", model=model, aug_base="guided_mixup_bg", aug_label="guided_mixup_bg",
                    seed=seed, run_name=f"{model}__guided_mixup_bg__seed{seed}",
                    comparator_aug="guided",
                ))

    if "t45" in stages:
        for mode in ("dilate_k5", "dilate_k11", "erode_k5", "auto_otsu"):
            label = f"guided_mask_{mode}"
            for seed in (0, 1, 2):
                jobs.append(Phase4Job(
                    stage="t45", model="resnet50", aug_base="guided", aug_label=label,
                    seed=seed, run_name=f"resnet50__{label}__seed{seed}",
                    comparator_aug="guided", mask_perturb=mode,
                ))

    if "t46" in stages:
        for model in ("resnet50", "efficientnet_b0", "deit_small"):
            for seed in (0, 1, 2):
                jobs.append(Phase4Job(
                    stage="t46", model=model, aug_base="saliencymix", aug_label="saliencymix",
                    seed=seed, run_name=f"{model}__saliencymix__seed{seed}",
                    comparator_aug="guided",
                ))

    if "t48" in stages:
        for aug in ("classic", "cutout_cutmix", "guided"):
            label = f"{aug}_noes"
            for seed in (0, 1, 2):
                jobs.append(Phase4Job(
                    stage="t48", model="resnet50", aug_base=aug, aug_label=label,
                    seed=seed, run_name=f"resnet50__{label}__seed{seed}",
                    comparator_aug=aug, patience_override=999,
                ))

    if "t49" in stages:
        for aug in ("classic", "cutout_cutmix", "guided"):
            label = f"{aug}_wloss"
            for seed in (0, 1, 2):
                jobs.append(Phase4Job(
                    stage="t49", model="resnet50", aug_base=aug, aug_label=label,
                    seed=seed, run_name=f"resnet50__{label}__seed{seed}",
                    comparator_aug=aug, imbalance_override="weighted_loss",
                ))

    return jobs


def _apply_job_overrides(cfgs: Dict[str, Any], job: Phase4Job) -> Dict[str, Any]:
    out = copy.deepcopy(cfgs)
    aug_cfg = out["aug"]
    aug_cfg["name"] = job.aug_label
    if job.tau_override is not None:
        aug_cfg.setdefault("guided", {})["tau"] = float(job.tau_override)
    if job.guided_cutout is not None:
        aug_cfg["cutout"]["guided"] = bool(job.guided_cutout)
    if job.guided_cutmix is not None:
        aug_cfg["cutmix"]["guided"] = bool(job.guided_cutmix)
    if job.use_lesion_target is not None:
        aug_cfg["cutmix"]["use_lesion_target"] = bool(job.use_lesion_target)
    if job.cutout_p_override is not None:
        aug_cfg["cutout"]["p"] = float(job.cutout_p_override)
    if job.p_mix_override is not None:
        aug_cfg["p_mix"] = float(job.p_mix_override)
    if job.mask_perturb is not None:
        aug_cfg.setdefault("guided", {})["mask_perturb"] = job.mask_perturb
    if job.patch_pool_override is not None:
        aug_cfg["cutout"]["patch_pool_path"] = str(job.patch_pool_override)
        aug_cfg["cutmix"]["patch_pool_path"] = str(job.patch_pool_override)
    return out


def run_t410_ablation_table(root: Path, data_cfg: Dict[str, Any], jobs: List[Phase4Job], out_dir: Path, n_boot: int = 2000) -> None:
    print("\n=== [T4.10] Phase 4 Ablation Summary & Paired Cluster Bootstrap CI ===")
    perf_csv = out_dir / "performance.csv"
    if not perf_csv.exists():
        print("No Phase 4 performance.csv found; skipping T4.10.")
        return

    classes = list(data_cfg["ham10000"]["classes"])
    ham_manifest = pd.read_csv(root / "results_v2" / "predictions" / "ham_test_manifest.csv")
    isic_manifest = pd.read_csv(root / "results_v2" / "predictions" / "isic2019_dedup_manifest.csv")

    domains = {
        "ham10000_test": (ham_manifest, root / "results_v2" / "predictions" / "ham_test"),
        "isic2019_dedup": (isic_manifest, root / "results_v2" / "predictions" / "isic2019_dedup"),
    }

    groups = {}
    for j in jobs:
        key = (j.stage, j.model, j.aug_label, j.comparator_aug)
        groups.setdefault(key, []).append(j)

    rows: List[Dict[str, Any]] = []
    for dom_name, (manifest, ref_pred_dir) in domains.items():
        labels = manifest["label"].to_numpy(dtype=np.int64)
        w, inv, _ = generate_cluster_weights(manifest["cluster_id"].to_numpy(), n_boot=n_boot, seed=0)
        p4_pred_dir = out_dir / "predictions" / ("ham_test" if dom_name == "ham10000_test" else "isic2019_dedup")

        for (stage, model, aug_label, comp_aug), grp_jobs in sorted(groups.items()):
            seeds = sorted({j.seed for j in grp_jobs})
            pt_list, bt_list = [], []
            ref_pt_list, ref_bt_list = [], []
            for s in seeds:
                p4_path = p4_pred_dir / f"{model}__{aug_label}__seed{s}.npy"
                ref_path = ref_pred_dir / f"{model}__{comp_aug}__seed{s}.npy"
                if not p4_path.exists() or not ref_path.exists():
                    continue
                pt_a, bt_a = compute_bootstrap_metrics_for_run(np.load(p4_path), labels, inv, w, classes, include_auc=False)
                pt_b, bt_b = compute_bootstrap_metrics_for_run(np.load(ref_path), labels, inv, w, classes, include_auc=False)
                pt_list.append(pt_a)
                bt_list.append(bt_a)
                ref_pt_list.append(pt_b)
                ref_bt_list.append(bt_b)
            if not pt_list:
                continue

            for metric in ("macro_f1", "mel_recall", "balanced_accuracy", "ece"):
                val_pt = float(np.mean([p[metric] for p in pt_list]))
                val_bt = np.mean(np.stack([b[metric] for b in bt_list], axis=0), axis=0)
                ci_low, ci_high = float(np.percentile(val_bt, 2.5)), float(np.percentile(val_bt, 97.5))
                paired = summarize_paired_bootstrap_across_seeds(pt_list, bt_list, ref_pt_list, ref_bt_list, metric)
                rows.append({
                    "stage": stage, "domain": dom_name, "model": model,
                    "aug": aug_label, "comparator": comp_aug, "metric": metric,
                    "n_seeds": len(pt_list), "value": val_pt,
                    "val_IC95_low": ci_low, "val_IC95_high": ci_high,
                    "delta_vs_comp": paired["delta"],
                    "delta_IC95_low": paired["IC95_low"],
                    "delta_IC95_high": paired["IC95_high"],
                    "p_brut": paired["p_brut"],
                })

    out_df = pd.DataFrame(rows)
    tables_dir = root / "results_v2" / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(tables_dir / "table_guided_ablation.csv", index=False)
    (tables_dir / "table_guided_ablation.md").write_text(out_df.round(4).to_markdown(index=False) + "\n", encoding="utf-8")
    print(f"Saved T4.10 table ({len(out_df)} rows) -> {tables_dir / 'table_guided_ablation.md'}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 4 (T4.2-T4.6, T4.8-T4.10)")
    parser.add_argument("--stages", nargs="+", default=["t42", "t43", "t44", "t45", "t46", "t48", "t49", "t410"])
    parser.add_argument("--dry-run", action="store_true", help="Print planned runs without training")
    parser.add_argument("--max-runs", type=int, default=0, help="Optional cap on new runs executed (0 = unlimited)")
    parser.add_argument("--n-boot", type=int, default=2000)
    args = parser.parse_args()

    t0 = time.time()
    root = Path(__file__).resolve().parents[1]
    out_dir = root / "results_v2" / "phase4"
    runs_dir = root / "runs_v2" / "phase4"
    out_dir.mkdir(parents=True, exist_ok=True)
    runs_dir.mkdir(parents=True, exist_ok=True)

    data_cfg = load_yaml(root / "configs" / "data.yaml")
    train_cfg = load_yaml(root / "configs" / "train.yaml")

    # Ensure T4.1 acceptance stats & empirical patch pool exist if T4.3 needs them
    acc_csv = out_dir / "guided_acceptance.csv"
    pool_npz = out_dir / "guided_patch_pool.npz"
    eff_cutout_p, eff_cutmix_p = 0.5, 0.5
    if "t43" in args.stages or "t43s34" in args.stages:
        if acc_csv.exists():
            acc_df = pd.read_csv(acc_csv)
            row_02 = acc_df[acc_df["config"] == "guided_tau0.2"].iloc[0]
            eff_cutout_p = float(row_02["cutout_effective_p"])
            eff_cutmix_p = float(row_02["cutmix_effective_p"])
        elif not args.dry_run:
            acc_df = run_t41_acceptance(root, data_cfg, train_cfg, out_dir, n_passes=3)
            row_02 = acc_df[acc_df["config"] == "guided_tau0.2"].iloc[0]
            eff_cutout_p = float(row_02["cutout_effective_p"])
            eff_cutmix_p = float(row_02["cutmix_effective_p"])
        if not pool_npz.exists() and not args.dry_run:
            export_guided_patch_pool(root, data_cfg, train_cfg, out_dir, n_passes=3)

    jobs = _build_jobs(args.stages, eff_cutout_p, eff_cutmix_p, patch_pool_path=str(pool_npz))
    if args.dry_run:
        print(f"Planned Phase 4 jobs: {len(jobs)} (matched cutout_p={eff_cutout_p:.4f}, p_mix={eff_cutmix_p:.4f})")
        for idx, j in enumerate(jobs, 1):
            done = (runs_dir / j.run_name / "best.pt").exists() and (runs_dir / j.run_name / "metrics.json").exists()
            print(f"  [{idx:02d}/{len(jobs)}] {j.stage} | {j.run_name} | done={done}")
        return

    split_df = pd.read_csv(root / data_cfg["split"]["csv_path"])
    ham_test_df = split_df[split_df["split"] == "test"].reset_index(drop=True)
    isic_df = load_isic_dedup_df(root, data_cfg)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    executed = 0
    for idx, job in enumerate(jobs, 1):
        run_dir = runs_dir / job.run_name
        metrics_path = run_dir / "metrics.json"
        already_eval = False
        if (run_dir / "best.pt").exists() and metrics_path.exists():
            with open(metrics_path, "r", encoding="utf-8") as f:
                m_json = json.load(f)
            already_eval = ("test" in m_json) and ("isic2019_dedup" in m_json)

        if already_eval:
            print(f"[SKIP {idx}/{len(jobs)}] {job.run_name} already trained & evaluated.")
            continue

        if args.max_runs > 0 and executed >= args.max_runs:
            print(f"Reached --max-runs={args.max_runs}, stopping training loop.")
            break

        cfgs = _apply_job_overrides(load_run_configs(job.model, job.aug_base, str(root / "configs")), job)
        if not (run_dir / "best.pt").exists():
            print(f"[TRAIN {idx}/{len(jobs)}] {job.run_name} (stage={job.stage})")
            run_training(
                configs=cfgs,
                seed=job.seed,
                resume=True,
                imbalance_override=job.imbalance_override,
                batch_augment_fn=apply_batch_augmentations,
                patience_override=job.patience_override,
                runs_dir_override=runs_dir,
                results_dir_override=out_dir,
                run_name_override=job.run_name,
                track_aug_stats=job.track_aug_stats,
            )

        print(f"[EVAL {idx}/{len(jobs)}] {job.run_name} on HAM test + ISIC 2019 dedup")
        evaluate_run_and_cache(
            run_dir=run_dir,
            model_name=job.model,
            aug_label=job.aug_label,
            seed=job.seed,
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

    if "t410" in args.stages:
        all_jobs = _build_jobs(["t42", "t43", "t44", "t45", "t46", "t48", "t49"], eff_cutout_p, eff_cutmix_p, str(pool_npz))
        run_t410_ablation_table(root, data_cfg, all_jobs, out_dir, n_boot=args.n_boot)

    append_run_log(
        root=root,
        phase_task=f"Phase4_{','.join(args.stages)}",
        command_or_artifact=f"python scripts/run_phase4_ablation.py --stages {' '.join(args.stages)}",
        seed="0-2",
        split="ham_test+isic2019_dedup",
        duration_s=time.time() - t0,
        config_hash=f"guided:{sha256_short(root / 'configs' / 'aug' / 'guided.yaml')}",
        notes=f"Executed {executed} new Phase 4 runs across {args.stages}",
    )
    print(f"Phase 4 stages {args.stages} complete in {time.time() - t0:.1f}s (new runs={executed})")


if __name__ == "__main__":
    main()
