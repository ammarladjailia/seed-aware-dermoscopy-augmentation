"""Shared evaluation, prediction caching, and run-logging utilities for Phase 3-8 pipelines."""

import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.data.dataset import HAM10000Dataset
from src.data.preprocessing import build_transforms
from src.eval.external import ISIC2019Dataset
from src.eval.metrics import (
    compute_classification_metrics,
    flatten_metrics_row,
    upsert_performance_csv,
)
from src.models.factory import build_model, load_checkpoint_weights


def sha256_short(path: Path, length: int = 12) -> str:
    """Return short SHA256 hex digest of a file if it exists."""
    if not path.exists():
        return "missing"
    return hashlib.sha256(path.read_bytes()).hexdigest()[:length]


def append_run_log(
    root: Path,
    phase_task: str,
    command_or_artifact: str,
    seed: str,
    split: str,
    duration_s: float,
    config_hash: str,
    notes: str,
) -> None:
    """Append one execution row to output/run_log.csv."""
    log_path = root / "output" / "run_log.csv"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    plan_path = root / "output" / "analysis_plan.md"
    plan_hash = hashlib.sha256(plan_path.read_bytes()).hexdigest() if plan_path.exists() else "missing"
    write_header = not log_path.exists()
    with open(log_path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if write_header:
            w.writerow([
                "timestamp_utc", "phase_task", "command_or_artifact", "seed",
                "split", "duration_s", "config_hash", "analysis_plan_hash", "notes",
            ])
        w.writerow([
            datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            phase_task,
            command_or_artifact,
            seed,
            split,
            f"{duration_s:.1f}",
            config_hash,
            plan_hash,
            notes,
        ])


@torch.no_grad()
def predict_logits_loader(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool = True,
    amp_dtype: torch.dtype = torch.bfloat16,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run inference and return (logits_fp32, integer_labels)."""
    model.eval()
    all_logits = []
    all_labels = []
    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        labels = batch["label"].numpy()
        with torch.amp.autocast("cuda", enabled=use_amp and device.type == "cuda", dtype=amp_dtype):
            logits = model(images).float()
        all_logits.append(logits.cpu().numpy())
        all_labels.append(labels)
    return np.concatenate(all_logits, axis=0), np.concatenate(all_labels, axis=0)


def load_isic_dedup_df(root: Path, data_cfg: Dict[str, Any]) -> pd.DataFrame:
    """Load deduplicated ISIC 2019 manifest with cluster_id and label columns."""
    classes = list(data_cfg["ham10000"]["classes"])
    class_to_idx = {c: i for i, c in enumerate(classes)}
    pred_manifest = root / "results_v2" / "predictions" / "isic2019_dedup_manifest.csv"
    if pred_manifest.exists():
        return pd.read_csv(pred_manifest)
    isic_df = pd.read_csv(root / "output" / "isic2019_dedup_manifest.csv")
    isic_meta = pd.read_csv(root / data_cfg["isic2019"]["metadata_csv"])
    isic_df = isic_df.merge(
        isic_meta[["image", "lesion_id"]], left_on="image_id", right_on="image", how="left", suffixes=("", "_meta")
    )
    if "lesion_id_meta" in isic_df.columns:
        isic_df["lesion_id"] = isic_df["lesion_id"].fillna(isic_df["lesion_id_meta"])
    isic_df["label"] = [class_to_idx[dx] for dx in isic_df["dx"]]
    has_lid = isic_df["lesion_id"].notna() & (isic_df["lesion_id"].astype(str).str.strip() != "")
    isic_df["cluster_id"] = np.where(has_lid, isic_df["lesion_id"].astype(str), isic_df["image_id"].astype(str))
    isic_df["has_lesion_id"] = has_lid
    return isic_df


def evaluate_run_and_cache(
    run_dir: Path,
    model_name: str,
    aug_label: str,
    seed: int,
    ham_test_df: pd.DataFrame,
    isic_df: Optional[pd.DataFrame],
    data_cfg: Dict[str, Any],
    train_cfg: Dict[str, Any],
    model_cfg: Dict[str, Any],
    aug_cfg: Dict[str, Any],
    perf_csv: Path,
    summary_csv: Path,
    pred_out_dir: Optional[Path],
    device: torch.device,
    test_split_tag: str = "test",
) -> Dict[str, Any]:
    """Evaluate a run checkpoint on HAM test and deduplicated ISIC 2019, updating CSVs and .npy cache."""
    eval_tf = build_transforms(aug_cfg, data_cfg, is_train=False)
    batch_size = int(train_cfg["batch_size"])
    num_workers = int(train_cfg["num_workers"])
    pin_memory = bool(train_cfg.get("pin_memory", True))
    amp_cfg = train_cfg["amp"]
    use_amp = bool(amp_cfg["enabled"]) and device.type == "cuda"
    amp_dtype = torch.bfloat16 if amp_cfg["dtype"] == "bf16" else torch.float16
    class_names = list(data_cfg["ham10000"]["classes"])
    ece_bins = int(train_cfg["eval"]["ece_bins"])

    model = build_model(model_cfg, pretrained_override=False).to(device)
    load_checkpoint_weights(model, str(run_dir / "best.pt"), device)
    model.eval()

    run_name = run_dir.name
    metrics_path = run_dir / "metrics.json"
    existing: Dict[str, Any] = {}
    if metrics_path.exists():
        with open(metrics_path, "r", encoding="utf-8") as f:
            existing = json.load(f)

    # 1. HAM test
    test_ds = HAM10000Dataset(ham_test_df.reset_index(drop=True), data_cfg, transform=eval_tf, return_mask=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_memory)
    test_logits, test_labels = predict_logits_loader(model, test_loader, device, use_amp, amp_dtype)
    test_probs = torch.softmax(torch.from_numpy(test_logits), dim=-1).numpy().astype(np.float32)
    test_metrics = compute_classification_metrics(test_probs, test_labels, class_names, ece_bins=ece_bins)
    existing[test_split_tag] = test_metrics
    upsert_performance_csv(
        flatten_metrics_row(run_name, model_name, aug_label, seed, test_split_tag, test_metrics),
        perf_csv=perf_csv,
        summary_csv=summary_csv,
    )
    if pred_out_dir is not None:
        p_ham = pred_out_dir / "ham_test"
        p_ham.mkdir(parents=True, exist_ok=True)
        np.save(p_ham / f"{run_name}.npy", test_probs)

    # 2. Deduplicated ISIC 2019
    if isic_df is not None:
        isic_ds = ISIC2019Dataset(isic_df.reset_index(drop=True), data_cfg, transform=eval_tf)
        isic_loader = DataLoader(isic_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_memory)
        isic_logits, isic_labels = predict_logits_loader(model, isic_loader, device, use_amp, amp_dtype)
        isic_probs = torch.softmax(torch.from_numpy(isic_logits), dim=-1).numpy().astype(np.float32)
        isic_metrics = compute_classification_metrics(isic_probs, isic_labels, class_names, ece_bins=ece_bins)
        existing["isic2019_dedup"] = isic_metrics
        upsert_performance_csv(
            flatten_metrics_row(run_name, model_name, aug_label, seed, "isic2019_dedup", isic_metrics),
            perf_csv=perf_csv,
            summary_csv=summary_csv,
        )
        if pred_out_dir is not None:
            p_isic = pred_out_dir / "isic2019_dedup"
            p_isic.mkdir(parents=True, exist_ok=True)
            np.save(p_isic / f"{run_name}.npy", isic_probs)

    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(existing, f, indent=2)
    return existing
