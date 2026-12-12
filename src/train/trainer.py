"""Training and evaluation loop with AMP, early stopping, resume, and logging."""

import copy
import csv
import inspect
import json
import math
import time
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data.dataset import HAM10000Dataset
from src.data.preprocessing import build_transforms
from src.eval.metrics import compute_classification_metrics, flatten_metrics_row, upsert_performance_csv
from src.models.factory import build_model
from src.train.losses import SoftTargetCrossEntropy, compute_class_weights
from src.train.sampler import build_weighted_sampler
from src.utils.config import save_yaml
from src.utils.repro import get_env_metadata, set_seed


def build_lr_scheduler(
    optimizer: torch.optim.Optimizer,
    total_epochs: int,
    warmup_epochs: int,
    min_lr: float,
    base_lr: float,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Create linear warmup followed by cosine decay LR scheduler."""
    min_ratio = min_lr / base_lr if base_lr > 0 else 0.0

    def lr_lambda(epoch: int) -> float:
        if warmup_epochs > 0 and epoch < warmup_epochs:
            return float(epoch + 1) / float(warmup_epochs)
        progress = float(epoch - warmup_epochs) / float(max(1, total_epochs - warmup_epochs))
        cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
        return min_ratio + (1.0 - min_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


@torch.no_grad()
def predict_loader(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run inference over a DataLoader and return (probabilities, integer labels)."""
    model.eval()
    all_probs = []
    all_labels = []
    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        labels = batch["label"].numpy()
        with torch.amp.autocast("cuda", enabled=use_amp and device.type == "cuda", dtype=amp_dtype):
            logits = model(images)
            probs = F.softmax(logits.float(), dim=-1)
        all_probs.append(probs.cpu().numpy())
        all_labels.append(labels)
    return np.concatenate(all_probs, axis=0), np.concatenate(all_labels, axis=0)


def _subset_debug_df(df: pd.DataFrame, max_samples: int, seed: int) -> pd.DataFrame:
    """Take a small stratified subset across splits for --debug smoke tests."""
    parts = []
    for split_name, ratio in (("train", 0.7), ("val", 0.1), ("test", 0.2)):
        sub = df[df["split"] == split_name]
        n = max(14, int(round(max_samples * ratio)))
        n = min(n, len(sub))
        parts.append(sub.sample(n=n, random_state=seed))
    return pd.concat(parts, ignore_index=True)


def run_training(
    configs: Dict[str, Any],
    seed: int,
    debug: bool = False,
    resume: bool = True,
    imbalance_override: Optional[str] = None,
    batch_augment_fn: Optional[Callable[..., Tuple[torch.Tensor, torch.Tensor]]] = None,
    run_suffix: str = "",
    epochs_override: Optional[int] = None,
    patience_override: Optional[int] = None,
    split_csv_override: Optional[str | Path] = None,
    runs_dir_override: Optional[str | Path] = None,
    results_dir_override: Optional[str | Path] = None,
    run_name_override: Optional[str] = None,
    track_aug_stats: bool = False,
) -> Path:
    """Execute full training, validation monitoring, and artifact logging for one run."""
    data_cfg = copy.deepcopy(configs["data"])
    train_cfg = copy.deepcopy(configs["train"])
    model_cfg = copy.deepcopy(configs["model"])
    aug_cfg = copy.deepcopy(configs["aug"])

    if split_csv_override is not None:
        data_cfg["split"]["csv_path"] = str(split_csv_override)
    if runs_dir_override is not None:
        train_cfg["paths"]["runs_dir"] = str(runs_dir_override)
    if results_dir_override is not None:
        train_cfg["paths"]["results_dir"] = str(results_dir_override)
    if epochs_override is not None:
        train_cfg["epochs"] = int(epochs_override)
    if patience_override is not None:
        train_cfg["early_stopping"]["patience"] = int(patience_override)

    repro_cfg = train_cfg["reproducibility"]
    set_seed(
        seed,
        deterministic=bool(repro_cfg["deterministic"]),
        cudnn_benchmark=bool(repro_cfg["cudnn_benchmark"]),
    )

    model_name = model_cfg["name"]
    aug_name = aug_cfg["name"]
    run_name = run_name_override or f"{model_name}__{aug_name}{run_suffix}__seed{seed}"
    if debug and not run_name.startswith("debug__"):
        run_name = f"debug__{run_name}"

    runs_dir = Path(train_cfg["paths"]["runs_dir"])
    run_dir = runs_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    # Save resolved config and environment metadata
    env_meta = get_env_metadata()
    full_cfg = {
        "run_name": run_name,
        "seed": seed,
        "debug": debug,
        "imbalance_strategy": imbalance_override or train_cfg["imbalance"]["strategy"],
        "env": env_meta,
        "data": data_cfg,
        "train": train_cfg,
        "model": model_cfg,
        "aug": aug_cfg,
    }
    save_yaml(full_cfg, run_dir / "config.yaml")

    split_df = pd.read_csv(data_cfg["split"]["csv_path"])
    if debug:
        split_df = _subset_debug_df(split_df, int(data_cfg["debug"]["max_samples"]), seed)
        epochs = int(data_cfg["debug"]["epochs"])
    else:
        epochs = int(train_cfg["epochs"])

    train_df = split_df[split_df["split"] == "train"].reset_index(drop=True)
    val_df = split_df[split_df["split"] == "val"].reset_index(drop=True)

    train_tf = build_transforms(aug_cfg, data_cfg, is_train=True)
    eval_tf = build_transforms(aug_cfg, data_cfg, is_train=False)

    train_ds = HAM10000Dataset(
        train_df,
        data_cfg,
        transform=train_tf,
        return_mask=True,
        mask_log_path=run_dir / "missing_masks_train.json",
    )
    val_ds = HAM10000Dataset(
        val_df,
        data_cfg,
        transform=eval_tf,
        return_mask=False,
    )

    num_classes = len(data_cfg["ham10000"]["classes"])
    imbalance_strategy = imbalance_override or train_cfg["imbalance"]["strategy"]

    sampler = None
    shuffle = True
    class_weights = None
    if imbalance_strategy == "weighted_sampler":
        sampler = build_weighted_sampler(train_ds.labels, num_classes, seed)
        shuffle = False
    elif imbalance_strategy == "weighted_loss":
        class_weights = compute_class_weights(train_ds.labels, num_classes)
    elif imbalance_strategy != "none":
        raise ValueError(f"Unknown imbalance strategy: {imbalance_strategy}")

    batch_size = int(train_cfg["batch_size"])
    num_workers = 0 if debug else int(train_cfg["num_workers"])
    pin_memory = bool(train_cfg.get("pin_memory", True))

    dl_gen = torch.Generator()
    dl_gen.manual_seed(seed)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        sampler=sampler,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True if len(train_ds) >= batch_size else False,
        generator=dl_gen if shuffle else None,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(model_cfg).to(device)
    criterion = SoftTargetCrossEntropy(class_weights=class_weights).to(device)

    opt_cfg = train_cfg["optimizer"]
    lr = float(opt_cfg["vit_lr"]) if model_cfg.get("lr_group") == "vit" else float(opt_cfg["lr"])
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=float(opt_cfg["weight_decay"]),
    )

    sched_cfg = train_cfg["scheduler"]
    scheduler = build_lr_scheduler(
        optimizer,
        total_epochs=epochs,
        warmup_epochs=int(sched_cfg["warmup_epochs"]),
        min_lr=float(sched_cfg["min_lr"]),
        base_lr=lr,
    )

    amp_cfg = train_cfg["amp"]
    use_amp = bool(amp_cfg["enabled"]) and device.type == "cuda"
    amp_dtype = torch.bfloat16 if amp_cfg["dtype"] == "bf16" else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and amp_dtype == torch.float16)

    es_cfg = train_cfg["early_stopping"]
    patience = int(es_cfg["patience"])
    best_score = -float("inf")
    best_epoch = -1
    epochs_no_improve = 0
    start_epoch = 0
    total_train_time = 0.0

    last_ckpt_path = run_dir / "last.pt"
    best_ckpt_path = run_dir / "best.pt"
    log_csv_path = run_dir / "log.csv"

    if resume and last_ckpt_path.exists():
        ckpt = torch.load(last_ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_score = float(ckpt["best_score"])
        best_epoch = int(ckpt["best_epoch"])
        epochs_no_improve = int(ckpt["epochs_no_improve"])
        total_train_time = float(ckpt.get("total_train_time", 0.0))

    if not log_csv_path.exists() or start_epoch == 0:
        with open(log_csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "epoch",
                    "lr",
                    "train_loss",
                    "val_accuracy",
                    "val_balanced_accuracy",
                    "val_macro_f1",
                    "val_macro_auc",
                    "val_ece",
                    "val_mel_recall",
                    "epoch_time_s",
                ]
            )

    class_names = list(data_cfg["ham10000"]["classes"])
    ece_bins = int(train_cfg["eval"]["ece_bins"])
    aug_rng = np.random.default_rng(seed + 1000)
    supports_stats_kw = (
        track_aug_stats
        and batch_augment_fn is not None
        and "stats_out" in inspect.signature(batch_augment_fn).parameters
    )
    aug_stats_path = run_dir / "aug_stats_per_epoch.csv"
    if track_aug_stats and (not aug_stats_path.exists() or start_epoch == 0):
        with open(aug_stats_path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(
                [
                    "epoch",
                    "cutout_attempted",
                    "cutout_accepted",
                    "cutout_fallback",
                    "cutout_accept_rate",
                    "cutout_mean_occluded_frac",
                    "cutmix_attempted",
                    "cutmix_accepted",
                    "cutmix_fallback",
                    "cutmix_accept_rate",
                    "cutmix_mean_occluded_frac",
                    "cutmix_mean_lam_lesion",
                    "cutmix_mean_lam_area",
                    "cutmix_lam_eq_1_frac",
                ]
            )

    for epoch in range(start_epoch, epochs):
        t0 = time.perf_counter()
        model.train()
        running_loss = 0.0
        n_batches = 0
        epoch_aug_stats: Dict[str, float] = {}

        pbar = tqdm(train_loader, desc=f"[{run_name}] Epoch {epoch+1}/{epochs}", leave=False)
        for batch in pbar:
            images = batch["image"].to(device, non_blocking=True)
            targets = batch["target"].to(device, non_blocking=True)
            masks = batch["mask"].to(device, non_blocking=True)

            if batch_augment_fn is not None:
                aug_kwargs = dict(
                    images=images,
                    targets=targets,
                    masks=masks,
                    aug_cfg=aug_cfg,
                    rng=aug_rng,
                )
                if supports_stats_kw:
                    aug_kwargs["stats_out"] = epoch_aug_stats
                images, targets = batch_augment_fn(**aug_kwargs)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                logits = model(images)
                loss = criterion(logits, targets)

            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()

            running_loss += float(loss.item())
            n_batches += 1

        scheduler.step()
        epoch_time = time.perf_counter() - t0
        total_train_time += epoch_time
        train_loss = running_loss / max(1, n_batches)

        if track_aug_stats:
            c_att = epoch_aug_stats.get("cutout_attempted", 0.0)
            c_acc = epoch_aug_stats.get("cutout_accepted", 0.0)
            c_fb = epoch_aug_stats.get("cutout_fallback", 0.0)
            c_lcnt = epoch_aug_stats.get("cutout_lesion_count", 0.0)
            m_att = epoch_aug_stats.get("cutmix_attempted", 0.0)
            m_acc = epoch_aug_stats.get("cutmix_accepted", 0.0)
            m_fb = epoch_aug_stats.get("cutmix_fallback", 0.0)
            m_lcnt = epoch_aug_stats.get("cutmix_lesion_count", 0.0)
            with open(aug_stats_path, "a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(
                    [
                        epoch,
                        int(c_att),
                        int(c_acc),
                        int(c_fb),
                        f"{(c_acc / c_att) if c_att > 0 else 0.0:.6f}",
                        f"{(epoch_aug_stats.get('cutout_occluded_frac_sum', 0.0) / c_lcnt) if c_lcnt > 0 else 0.0:.6f}",
                        int(m_att),
                        int(m_acc),
                        int(m_fb),
                        f"{(m_acc / m_att) if m_att > 0 else 0.0:.6f}",
                        f"{(epoch_aug_stats.get('cutmix_occluded_frac_sum', 0.0) / m_lcnt) if m_lcnt > 0 else 0.0:.6f}",
                        f"{(epoch_aug_stats.get('cutmix_lam_lesion_sum', 0.0) / m_att) if m_att > 0 else 0.0:.6f}",
                        f"{(epoch_aug_stats.get('cutmix_lam_area_sum', 0.0) / m_att) if m_att > 0 else 0.0:.6f}",
                        f"{(epoch_aug_stats.get('cutmix_lam_eq_1', 0.0) / m_att) if m_att > 0 else 0.0:.6f}",
                    ]
                )

        val_probs, val_labels = predict_loader(model, val_loader, device, use_amp, amp_dtype)
        val_metrics = compute_classification_metrics(
            val_probs, val_labels, class_names, ece_bins=ece_bins
        )
        val_score = float(val_metrics[es_cfg["metric"]])
        current_lr = float(optimizer.param_groups[0]["lr"])

        with open(log_csv_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    epoch,
                    f"{current_lr:.6e}",
                    f"{train_loss:.6f}",
                    f"{val_metrics['accuracy']:.6f}",
                    f"{val_metrics['balanced_accuracy']:.6f}",
                    f"{val_metrics['macro_f1']:.6f}",
                    f"{val_metrics['macro_auc']:.6f}",
                    f"{val_metrics['ece']:.6f}",
                    f"{val_metrics['mel_recall']:.6f}",
                    f"{epoch_time:.2f}",
                ]
            )

        print(
            f"[{run_name}] Ep {epoch+1:02d}/{epochs:02d} | "
            f"loss={train_loss:.4f} | val_macro_f1={val_metrics['macro_f1']:.4f} | "
            f"val_bal_acc={val_metrics['balanced_accuracy']:.4f} | "
            f"val_mel_rec={val_metrics['mel_recall']:.4f} | {epoch_time:.1f}s"
        )

        is_best = val_score > best_score
        if is_best:
            best_score = val_score
            best_epoch = epoch
            epochs_no_improve = 0
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "best_score": best_score,
                    "val_metrics": val_metrics,
                },
                best_ckpt_path,
            )
        else:
            epochs_no_improve += 1

        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "best_score": best_score,
                "best_epoch": best_epoch,
                "epochs_no_improve": epochs_no_improve,
                "total_train_time": total_train_time,
            },
            last_ckpt_path,
        )

        if epochs_no_improve >= patience:
            print(f"[{run_name}] Early stopping at epoch {epoch+1} (best epoch={best_epoch+1})")
            break

    # Final validation summary using best checkpoint
    best_ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=False)
    best_val_metrics = best_ckpt["val_metrics"]
    summary_json = {
        "run_name": run_name,
        "model": model_name,
        "aug": aug_name,
        "seed": seed,
        "best_epoch": int(best_ckpt["epoch"]),
        "total_train_time_s": round(total_train_time, 2),
        "avg_epoch_time_s": round(total_train_time / max(1, (epoch + 1 - start_epoch) if start_epoch < epochs else epochs), 2),
        "imbalance_strategy": imbalance_strategy,
        "env": env_meta,
        "val": best_val_metrics,
    }
    with open(run_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary_json, f, indent=2)

    if not debug:
        row = flatten_metrics_row(run_name, model_name, aug_name + run_suffix, seed, "val", best_val_metrics)
        upsert_performance_csv(
            row,
            perf_csv=Path(train_cfg["paths"]["results_dir"]) / "performance.csv",
            summary_csv=Path(train_cfg["paths"]["results_dir"]) / "performance_summary.csv",
        )

    return run_dir
