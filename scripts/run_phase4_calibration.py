"""Phase 4 (T4.1 & T4.7): Guided acceptance/lambda statistics and Temperature Scaling calibration."""

import argparse
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.augment.compose import apply_batch_augmentations
from src.data.dataset import HAM10000Dataset
from src.data.preprocessing import build_transforms
from src.eval.calibration import apply_temperature_scaling, compute_brier_score, compute_ece, fit_temperature
from src.eval.external import ISIC2019Dataset
from src.models.factory import build_model, load_checkpoint_weights
from src.utils.config import load_run_configs, load_yaml
from src.utils.pipeline_io import append_run_log, load_isic_dedup_df, predict_logits_loader, sha256_short


def run_t41_acceptance(root: Path, data_cfg: Dict, train_cfg: Dict, out_dir: Path, n_passes: int = 3,
                       only: Optional[List[str]] = None) -> pd.DataFrame:
    print("\n=== [T4.1] Guided Rejection Acceptance & Lambda Distribution ===")
    split_df = pd.read_csv(root / data_cfg["split"]["csv_path"])
    train_df = split_df[split_df["split"] == "train"].reset_index(drop=True)
    cfgs_ref = load_run_configs("resnet50", "guided", str(root / "configs"))
    eval_tf = build_transforms(cfgs_ref["aug"], data_cfg, is_train=False)
    ds = HAM10000Dataset(train_df, data_cfg, transform=eval_tf, return_mask=True)
    loader = DataLoader(ds, batch_size=int(train_cfg["batch_size"]), shuffle=True, num_workers=4, drop_last=True)

    rows: List[Dict] = []
    configs_to_probe = [
        ("guided_tau0.1", "guided", 0.1),
        ("guided_tau0.2", "guided", 0.2),
        ("guided_tau0.3", "guided", 0.3),
        ("guided_tau0.4", "guided", 0.4),
        ("guided_mixup_bg_tau0.2", "guided_mixup_bg", 0.2),
        ("guided_lesionpaste_tau0.2", "guided_lesionpaste", 0.2),
    ]
    if only:
        configs_to_probe = [c for c in configs_to_probe if c[0] in only]
    for label, aug_name, tau in configs_to_probe:
        aug_cfg = load_yaml(root / "configs" / "aug" / f"{aug_name}.yaml")
        aug_cfg["guided"]["tau"] = float(tau)
        rng = np.random.default_rng(1000)
        stats: Dict[str, float] = {}
        for _ in range(n_passes):
            for batch in loader:
                apply_batch_augmentations(
                    batch["image"], batch["target"], batch["mask"], aug_cfg, rng, stats_out=stats
                )
        c_att = max(1.0, stats.get("cutout_attempted", 0.0))
        c_acc = stats.get("cutout_accepted", 0.0)
        c_fb = stats.get("cutout_fallback", 0.0)
        c_lcnt = max(1.0, stats.get("cutout_lesion_count", 0.0))
        m_att = max(1.0, stats.get("cutmix_attempted", 0.0))
        m_acc = stats.get("cutmix_accepted", 0.0)
        m_fb = stats.get("cutmix_fallback", 0.0)
        m_lcnt = max(1.0, stats.get("cutmix_lesion_count", 0.0))

        c_p_nom = float(aug_cfg["cutout"]["p"])
        m_p_nom = float(aug_cfg["p_mix"]) * (0.5 if aug_cfg["mixup"]["enabled"] else 1.0)
        c_acc_rate = c_acc / c_att
        m_acc_rate = m_acc / m_att
        rows.append({
            "config": label,
            "tau": tau,
            "n_passes": n_passes,
            "cutout_attempted": int(c_att),
            "cutout_accept_rate": c_acc_rate,
            "cutout_fallback_rate": c_fb / c_att,
            "cutout_effective_p": c_p_nom * c_acc_rate,
            "cutout_mean_lesion_occluded": stats.get("cutout_occluded_frac_sum", 0.0) / c_lcnt,
            "cutmix_attempted": int(m_att),
            "cutmix_accept_rate": m_acc_rate,
            "cutmix_fallback_rate": m_fb / m_att,
            "cutmix_effective_p": m_p_nom * m_acc_rate,
            "cutmix_mean_lesion_occluded": stats.get("cutmix_occluded_frac_sum", 0.0) / m_lcnt,
            "mean_lam_lesion": stats.get("cutmix_lam_lesion_sum", 0.0) / m_att,
            "mean_lam_area": stats.get("cutmix_lam_area_sum", 0.0) / m_att,
            "lam_eq_1_frac": stats.get("cutmix_lam_eq_1", 0.0) / m_att,
        })

    df = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    prev = out_dir / "guided_acceptance.csv"
    if only and prev.exists():
        # Probe a subset only: keep previously published rows, replace the re-probed ones.
        old = pd.read_csv(prev)
        df = pd.concat([old[~old["config"].isin(df["config"])], df], ignore_index=True)
    df.to_csv(out_dir / "guided_acceptance.csv", index=False)
    tables_dir = root / "results_v2" / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    (tables_dir / "table_guided_acceptance.md").write_text(df.round(4).to_markdown(index=False) + "\n", encoding="utf-8")
    print(df.round(4).to_string(index=False))
    return df


def export_guided_patch_pool(root: Path, data_cfg: Dict, train_cfg: Dict, out_dir: Path, n_passes: int = 3) -> Path:
    """Extract empirical accepted Cutout sides and CutMix (h, w) boxes under guided tau=0.2."""
    split_df = pd.read_csv(root / data_cfg["split"]["csv_path"])
    train_df = split_df[split_df["split"] == "train"].reset_index(drop=True)
    aug_cfg = load_yaml(root / "configs" / "aug" / "guided.yaml")
    aug_cfg["guided"]["tau"] = 0.2
    train_tf = build_transforms(aug_cfg, data_cfg, is_train=True)
    ds = HAM10000Dataset(train_df, data_cfg, transform=train_tf, return_mask=True)
    loader = DataLoader(ds, batch_size=int(train_cfg["batch_size"]), shuffle=True, num_workers=4, drop_last=True)

    rng = np.random.default_rng(1000)
    stats: Dict[str, object] = {"_cutout_sides": [], "_cutmix_hw": []}
    for _ in range(n_passes):
        for batch in loader:
            apply_batch_augmentations(batch["image"], batch["target"], batch["mask"], aug_cfg, rng, stats_out=stats)

    out_dir.mkdir(parents=True, exist_ok=True)
    pool_path = out_dir / "guided_patch_pool.npz"
    cutout_sides = np.asarray(stats["_cutout_sides"], dtype=np.int32)
    cutmix_hw = np.asarray(stats["_cutmix_hw"], dtype=np.int32)
    np.savez_compressed(pool_path, cutout_sides=cutout_sides, cutmix_hw=cutmix_hw)
    print(
        f"Saved empirical guided patch pool -> {pool_path} "
        f"(cutout n={len(cutout_sides)} mean_side={cutout_sides.mean():.2f}, "
        f"cutmix n={len(cutmix_hw)} mean_area_frac={(cutmix_hw[:,0]*cutmix_hw[:,1]).mean()/(224*224):.4f})"
    )
    return pool_path


def run_t47_temperature_scaling(root: Path, data_cfg: Dict, train_cfg: Dict, out_dir: Path, device: torch.device) -> pd.DataFrame:
    print("\n=== [T4.7] Post-Hoc Temperature Scaling Calibration (HAM Val -> HAM Test & ISIC 2019 Dedup) ===")
    split_df = pd.read_csv(root / data_cfg["split"]["csv_path"])
    val_df = split_df[split_df["split"] == "val"].reset_index(drop=True)
    test_df = split_df[split_df["split"] == "test"].reset_index(drop=True)
    isic_df = load_isic_dedup_df(root, data_cfg)

    cfgs_ref = load_run_configs("resnet50", "classic", str(root / "configs"))
    eval_tf = build_transforms(cfgs_ref["aug"], data_cfg, is_train=False)
    bs = int(train_cfg["batch_size"])
    nw = int(train_cfg["num_workers"])
    num_classes = len(data_cfg["ham10000"]["classes"])
    ece_bins = int(train_cfg["eval"]["ece_bins"])

    val_loader = DataLoader(HAM10000Dataset(val_df, data_cfg, transform=eval_tf, return_mask=False), batch_size=bs, shuffle=False, num_workers=nw, pin_memory=True)
    test_loader = DataLoader(HAM10000Dataset(test_df, data_cfg, transform=eval_tf, return_mask=False), batch_size=bs, shuffle=False, num_workers=nw, pin_memory=True)
    isic_loader = DataLoader(ISIC2019Dataset(isic_df, data_cfg, transform=eval_tf), batch_size=bs, shuffle=False, num_workers=nw, pin_memory=True)

    perf = pd.read_csv(root / "results" / "performance.csv")
    run_names = sorted(perf["run_name"].unique())
    models_cache: Dict[str, torch.nn.Module] = {}
    rows: List[Dict] = []

    for rname in run_names:
        parts = rname.split("__")
        model_name, aug_name, seed = parts[0], parts[1], int(parts[2].replace("seed", ""))
        ckpt_path = root / "runs" / rname / "best.pt"
        if not ckpt_path.exists():
            continue
        if model_name not in models_cache:
            mcfg = load_run_configs(model_name, aug_name, str(root / "configs"))["model"]
            models_cache[model_name] = build_model(mcfg, pretrained_override=False).to(device)
        model = models_cache[model_name]
        load_checkpoint_weights(model, str(ckpt_path), device)

        val_logits, val_labels = predict_logits_loader(model, val_loader, device)
        temp = fit_temperature(val_logits, val_labels)

        for dom_name, loader in (("ham_test", test_loader), ("isic2019_dedup", isic_loader)):
            logits, labels = predict_logits_loader(model, loader, device)
            probs_raw = apply_temperature_scaling(logits, 1.0)
            probs_cal = apply_temperature_scaling(logits, temp)
            ece_raw = compute_ece(probs_raw, labels, n_bins=ece_bins)["ece"]
            ece_cal = compute_ece(probs_cal, labels, n_bins=ece_bins)["ece"]
            brier_raw = compute_brier_score(probs_raw, labels, num_classes)
            brier_cal = compute_brier_score(probs_cal, labels, num_classes)
            rows.append({
                "run_name": rname, "model": model_name, "aug": aug_name, "seed": seed,
                "domain": dom_name, "temperature": temp,
                "ece_raw": ece_raw, "ece_ts": ece_cal, "ece_delta": ece_cal - ece_raw,
                "brier_raw": brier_raw, "brier_ts": brier_cal,
            })

    df = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "temperature_scaling.csv", index=False)

    summary = df.groupby(["domain", "model", "aug"], as_index=False).agg(
        temperature_mean=("temperature", "mean"),
        ece_raw_mean=("ece_raw", "mean"),
        ece_ts_mean=("ece_ts", "mean"),
        ece_delta_mean=("ece_delta", "mean"),
        brier_raw_mean=("brier_raw", "mean"),
        brier_ts_mean=("brier_ts", "mean"),
    ).round(4)
    tables_dir = root / "results_v2" / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(tables_dir / "table_temperature_scaling.csv", index=False)
    (tables_dir / "table_temperature_scaling.md").write_text(summary.to_markdown(index=False) + "\n", encoding="utf-8")
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 4 T4.1 (acceptance) & T4.7 (Temperature Scaling)")
    parser.add_argument("--stages", nargs="+", default=["t41", "t47"])
    parser.add_argument("--n-passes", type=int, default=3)
    parser.add_argument("--only", nargs="+", default=None,
                        help="T4.1: probe only these configs (e.g. guided_lesionpaste_tau0.2) and merge into the CSV")
    args = parser.parse_args()

    t0 = time.time()
    root = Path(__file__).resolve().parents[1]
    out_dir = root / "results_v2" / "phase4"
    data_cfg = load_yaml(root / "configs" / "data.yaml")
    train_cfg = load_yaml(root / "configs" / "train.yaml")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if "t41" in args.stages:
        run_t41_acceptance(root, data_cfg, train_cfg, out_dir, n_passes=args.n_passes, only=args.only)
    if "t47" in args.stages:
        run_t47_temperature_scaling(root, data_cfg, train_cfg, out_dir, device)

    append_run_log(
        root=root,
        phase_task=f"Phase4_{','.join(args.stages)}",
        command_or_artifact=f"python scripts/run_phase4_calibration.py --stages {' '.join(args.stages)}",
        seed="0-4",
        split="ham_val+test+isic2019_dedup",
        duration_s=time.time() - t0,
        config_hash=f"guided:{sha256_short(root / 'configs' / 'aug' / 'guided.yaml')}",
        notes="T4.1 acceptance/lambda distribution and T4.7 post-hoc Temperature Scaling",
    )
    print(f"Phase 4 calibration stages {args.stages} complete in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
