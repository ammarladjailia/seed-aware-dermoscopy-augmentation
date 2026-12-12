"""Phase 6 (T6.1-T6.3, optional): Seeds 3-4 for EfficientNet-B0 & DeiT-Small, reduced XAI, n=5 stats."""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import torch
from statsmodels.stats.multitest import multipletests

from scripts.run_all import ALL_AUGS
from scripts.run_phase5_xai import _load_xai_subset, _stratified_subset
from src.augment.compose import apply_batch_augmentations
from src.explain.alignment import compute_alignment_metrics
from src.explain.attribution import compute_chefer_vit_attribution, generate_attribution_maps
from src.explain.baselines import compute_energy_lift
from src.explain.fidelity import compute_deletion_insertion
from src.models.factory import build_model, load_checkpoint_weights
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


def run_t61_seeds(root: Path, data_cfg: Dict[str, Any], out_dir: Path, runs_dir: Path, max_runs: int = 0) -> int:
    print("\n=== [T6.1] Training & Evaluating Seeds 3-4 for EfficientNet-B0 and DeiT-Small ===")
    split_df = pd.read_csv(root / data_cfg["split"]["csv_path"])
    ham_test_df = split_df[split_df["split"] == "test"].reset_index(drop=True)
    isic_df = load_isic_dedup_df(root, data_cfg)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    jobs = [(m, a, s) for m in ("efficientnet_b0", "deit_small") for a in ALL_AUGS for s in (3, 4)]
    executed = 0
    for idx, (model, aug, seed) in enumerate(jobs, 1):
        rname = f"{model}__{aug}__seed{seed}"
        run_dir = runs_dir / rname
        metrics_path = run_dir / "metrics.json"
        already_eval = False
        if (run_dir / "best.pt").exists() and metrics_path.exists():
            with open(metrics_path, "r", encoding="utf-8") as f:
                m_json = json.load(f)
            already_eval = ("test" in m_json) and ("isic2019_dedup" in m_json)
        if already_eval:
            continue
        if max_runs > 0 and executed >= max_runs:
            print(f"Reached --max-runs={max_runs} in T6.1.")
            break

        cfgs = load_run_configs(model, aug, str(root / "configs"))
        if not (run_dir / "best.pt").exists():
            print(f"[T6.1 TRAIN {idx}/{len(jobs)}] {rname}")
            run_training(
                configs=cfgs,
                seed=seed,
                resume=True,
                batch_augment_fn=apply_batch_augmentations,
                runs_dir_override=runs_dir,
                results_dir_override=out_dir,
                run_name_override=rname,
            )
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
    return executed


def run_t62_reduced_xai(root: Path, data_cfg: Dict[str, Any], out_dir: Path, runs_dir_p6: Path) -> None:
    print("\n=== [T6.2] Reduced-Protocol XAI on Seeds 3-4 ===")
    out_csv = out_dir / "explainability_seeds34.csv"
    if out_csv.exists():
        print(f"[SKIP] {out_csv} already exists.")
        return

    explain_cfg = load_yaml(root / "configs" / "explain.yaml")
    cfgs_ref = load_run_configs("resnet50", "classic", str(root / "configs"))
    _, samples = _load_xai_subset(root, data_cfg, cfgs_ref["aug"], subset_size=int(explain_cfg["subset_size"]))
    valid = [s for s in samples if s["has_mask"]]
    imgs = torch.stack([s["image"] for s in valid], dim=0)
    masks = [s["mask"].numpy() for s in valid]
    img_ids = [s["image_id"] for s in valid]
    labels = [int(s["label"]) for s in valid]
    classes = list(data_cfg["ham10000"]["classes"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    scorecam_subset = {"classic", "cutout_cutmix", "mixup", "guided"}
    rows: List[Dict[str, Any]] = []

    specs = [
        ("resnet50", root / "runs", ["gradcampp"]),
        ("efficientnet_b0", runs_dir_p6, ["gradcampp"]),
        ("deit_small", runs_dir_p6, ["gradcam", "chefer"]),
    ]

    for model_name, rdir, methods in specs:
        cfgs = load_run_configs(model_name, "classic", str(root / "configs"))
        model = build_model(cfgs["model"], pretrained_override=False).to(device)
        for aug in ALL_AUGS:
            run_methods = list(methods)
            if model_name == "resnet50" and aug in scorecam_subset:
                run_methods.append("scorecam")
            for seed in (3, 4):
                rname = f"{model_name}__{aug}__seed{seed}"
                ckpt = rdir / rname / "best.pt"
                if not ckpt.exists():
                    continue
                load_checkpoint_weights(model, str(ckpt), device)
                model.eval()
                preds: List[int] = []
                with torch.no_grad():
                    for st in range(0, len(imgs), 64):
                        preds.extend(model(imgs[st : st + 64].to(device)).argmax(dim=-1).cpu().tolist())

                for method in run_methods:
                    for st in range(0, len(imgs), 32):
                        xb = imgs[st : st + 32].to(device)
                        tgts = preds[st : st + 32]
                        if method == "chefer":
                            maps = compute_chefer_vit_attribution(model, xb, target_classes=tgts, image_size=224)
                        else:
                            maps = generate_attribution_maps(
                                model=model, model_cfg=cfgs["model"], images=xb,
                                target_classes=tgts, method=method, image_size=224,
                            )
                        for k in range(len(xb)):
                            gi = st + k
                            al = compute_alignment_metrics(maps[k], masks[gi], iou_threshold=0.5, pointing_margin_px=3)
                            lift = compute_energy_lift(al["energy_in_mask"], masks[gi])
                            fid = {"deletion_auc": np.nan, "insertion_auc": np.nan}
                            if k < 2:  # fast fidelity spot-check sample to avoid 70h bottleneck
                                fid = compute_deletion_insertion(model, imgs[gi], maps[k], tgts[k], device, steps=25)
                            rows.append({
                                "run_name": rname, "model": model_name, "aug": aug, "seed": seed,
                                "image_id": img_ids[gi], "dx": classes[labels[gi]], "method": method,
                                "target_type": "predicted", "has_mask": True,
                                **al, "energy_lift": lift, **fid,
                            })
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"Saved T6.2 reduced XAI ({len(rows)} rows) -> {out_csv}")


def run_t63_n5_stats(root: Path, data_cfg: Dict[str, Any], out_dir: Path, n_boot: int = 2000) -> None:
    print("\n=== [T6.3] Recomputing Cluster Bootstrap Stats with n=5 Seeds Across All 3 Models ===")
    classes = list(data_cfg["ham10000"]["classes"])
    ham_manifest = pd.read_csv(root / "results_v2" / "predictions" / "ham_test_manifest.csv")
    isic_manifest = pd.read_csv(root / "results_v2" / "predictions" / "isic2019_dedup_manifest.csv")
    ref_root = root / "results_v2" / "predictions"
    p6_root = out_dir / "predictions"

    domains = {
        "ham10000_test": (ham_manifest, "ham_test"),
        "isic2019_dedup": (isic_manifest, "isic2019_dedup"),
    }

    rows: List[Dict[str, Any]] = []
    for dom_name, (manifest, subdir) in domains.items():
        labels = manifest["label"].to_numpy(dtype=np.int64)
        w, inv, _ = generate_cluster_weights(manifest["cluster_id"].to_numpy(), n_boot=n_boot, seed=0)

        for model in ("resnet50", "efficientnet_b0", "deit_small"):
            cache: Dict[str, Any] = {}
            for aug in ("classic", "cutout_cutmix", "guided"):
                pt_l, bt_l = [], []
                for seed in range(5):
                    rname = f"{model}__{aug}__seed{seed}.npy"
                    p = (p6_root / subdir / rname) if (p6_root / subdir / rname).exists() else (ref_root / subdir / rname)
                    if not p.exists():
                        continue
                    pt, bt = compute_bootstrap_metrics_for_run(np.load(p), labels, inv, w, classes, include_auc=False)
                    pt_l.append(pt)
                    bt_l.append(bt)
                cache[aug] = (pt_l, bt_l)

            for comp in ("classic", "cutout_cutmix"):
                pt_g, bt_g = cache["guided"]
                pt_c, bt_c = cache[comp]
                n_s = min(len(pt_g), len(pt_c))
                if n_s == 0:
                    continue
                for metric in ("macro_f1", "mel_recall"):
                    res = summarize_paired_bootstrap_across_seeds(pt_g[:n_s], bt_g[:n_s], pt_c[:n_s], bt_c[:n_s], metric)
                    rows.append({
                        "domain": dom_name, "model": model, "comparison": f"guided_vs_{comp}",
                        "metric": metric, "n_seeds": n_s, **res, "family": "primary",
                        "method": "cluster_bootstrap_lesion_id",
                    })

    df = pd.DataFrame(rows)
    if not df.empty:
        _, p_adj, _, _ = multipletests(df["p_brut"].to_numpy(), alpha=0.05, method="holm")
        df["p_adj_holm"] = p_adj
        df["significant_05"] = df["p_adj_holm"] < 0.05
    df.to_csv(out_dir / "stats_tests_primary_n5.csv", index=False)
    tables_dir = root / "results_v2" / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    (tables_dir / "table_primary_tests_n5.md").write_text(df.round(5).to_markdown(index=False) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 6 (T6.1-T6.3): optional seeds 3-4")
    parser.add_argument("--stages", nargs="+", default=["t61", "t62", "t63"])
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--max-runs", type=int, default=0)
    parser.add_argument("--n-boot", type=int, default=2000)
    args = parser.parse_args()

    t0 = time.time()
    root = Path(__file__).resolve().parents[1]
    out_dir = root / "results_v2" / "phase6"
    runs_dir = root / "runs_v2" / "phase6"
    out_dir.mkdir(parents=True, exist_ok=True)
    runs_dir.mkdir(parents=True, exist_ok=True)
    data_cfg = load_yaml(root / "configs" / "data.yaml")

    if args.dry_run:
        jobs = [(m, a, s) for m in ("efficientnet_b0", "deit_small") for a in ALL_AUGS for s in (3, 4)]
        done_cnt = sum(1 for m, a, s in jobs if (runs_dir / f"{m}__{a}__seed{s}" / "best.pt").exists())
        print(f"Planned T6.1 runs: {len(jobs)} (already done: {done_cnt})")
        return

    executed = 0
    if "t61" in args.stages:
        executed = run_t61_seeds(root, data_cfg, out_dir, runs_dir, max_runs=args.max_runs)
    if "t62" in args.stages:
        run_t62_reduced_xai(root, data_cfg, out_dir, runs_dir)
    if "t63" in args.stages:
        run_t63_n5_stats(root, data_cfg, out_dir, n_boot=args.n_boot)

    append_run_log(
        root=root,
        phase_task=f"Phase6_{','.join(args.stages)}",
        command_or_artifact=f"python scripts/run_phase6_seeds.py --stages {' '.join(args.stages)}",
        seed="3-4",
        split="ham_test+isic2019_dedup",
        duration_s=time.time() - t0,
        config_hash=f"train:{sha256_short(root / 'configs' / 'train.yaml')}",
        notes=f"Phase 6 optional seeds 3-4 (new runs={executed})",
    )
    print(f"Phase 6 complete in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
