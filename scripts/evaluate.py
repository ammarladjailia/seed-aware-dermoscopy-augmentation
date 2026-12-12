"""CLI script to evaluate a trained run on val/test and optional external datasets."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.data.dataset import HAM10000Dataset
from src.data.preprocessing import build_transforms
from src.eval.external import ISIC2019Dataset, load_isic2019_dataframe
from src.eval.metrics import (
    compute_classification_metrics,
    flatten_metrics_row,
    upsert_performance_csv,
)
from src.models.factory import build_model, load_checkpoint_weights
from src.train.trainer import predict_loader
from src.utils.config import load_yaml


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained HAM10000 run")
    parser.add_argument("--run", type=str, required=True, help="Path to run directory")
    parser.add_argument("--split", type=str, default="test", choices=["val", "test"])
    parser.add_argument("--external", type=str, default=None, choices=[None, "isic2019"])
    args = parser.parse_args()

    run_dir = Path(args.run)
    cfg = load_yaml(run_dir / "config.yaml")
    data_cfg = cfg["data"]
    train_cfg = cfg["train"]
    model_cfg = cfg["model"]
    aug_cfg = cfg["aug"]
    seed = int(cfg["seed"])
    run_name = str(cfg["run_name"])
    is_debug = bool(cfg.get("debug", False))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(model_cfg, pretrained_override=False).to(device)
    model = load_checkpoint_weights(model, str(run_dir / "best.pt"), device)

    eval_tf = build_transforms(aug_cfg, data_cfg, is_train=False)
    split_df = pd.read_csv(data_cfg["split"]["csv_path"])
    sub_df = split_df[split_df["split"] == args.split].reset_index(drop=True)

    ds = HAM10000Dataset(sub_df, data_cfg, transform=eval_tf, return_mask=False)
    loader = DataLoader(
        ds,
        batch_size=int(train_cfg["batch_size"]),
        shuffle=False,
        num_workers=0 if is_debug else int(train_cfg["num_workers"]),
        pin_memory=bool(train_cfg.get("pin_memory", True)),
    )

    amp_cfg = train_cfg["amp"]
    use_amp = bool(amp_cfg["enabled"]) and device.type == "cuda"
    amp_dtype = torch.bfloat16 if amp_cfg["dtype"] == "bf16" else torch.float16

    probs, labels = predict_loader(model, loader, device, use_amp, amp_dtype)
    class_names = list(data_cfg["ham10000"]["classes"])
    metrics = compute_classification_metrics(
        probs, labels, class_names, ece_bins=int(train_cfg["eval"]["ece_bins"])
    )

    metrics_path = run_dir / "metrics.json"
    existing = {}
    if metrics_path.exists():
        with open(metrics_path, "r", encoding="utf-8") as f:
            existing = json.load(f)
    existing[args.split] = metrics

    if not is_debug:
        row = flatten_metrics_row(
            run_name, model_cfg["name"], aug_cfg["name"], seed, args.split, metrics
        )
        upsert_performance_csv(
            row,
            perf_csv=Path(train_cfg["paths"]["results_dir"]) / "performance.csv",
            summary_csv=Path(train_cfg["paths"]["results_dir"]) / "performance_summary.csv",
        )

    print(
        f"[{run_name}] {args.split}: acc={metrics['accuracy']:.4f}, "
        f"bal_acc={metrics['balanced_accuracy']:.4f}, macro_f1={metrics['macro_f1']:.4f}, "
        f"mel_recall={metrics['mel_recall']:.4f}, ece={metrics['ece']:.4f}"
    )

    if args.external == "isic2019":
        isic_df, isic_stats = load_isic2019_dataframe(
            data_cfg, data_cfg["ham10000"]["metadata_csv"]
        )
        isic_ds = ISIC2019Dataset(isic_df, data_cfg, transform=eval_tf)
        isic_loader = DataLoader(
            isic_ds,
            batch_size=int(train_cfg["batch_size"]),
            shuffle=False,
            num_workers=0 if is_debug else int(train_cfg["num_workers"]),
            pin_memory=bool(train_cfg.get("pin_memory", True)),
        )
        ext_probs, ext_labels = predict_loader(model, isic_loader, device, use_amp, amp_dtype)
        ext_metrics = compute_classification_metrics(
            ext_probs, ext_labels, class_names, ece_bins=int(train_cfg["eval"]["ece_bins"])
        )
        ext_metrics["dataset_stats"] = isic_stats
        existing["isic2019"] = ext_metrics

        if not is_debug:
            ext_row = flatten_metrics_row(
                run_name, model_cfg["name"], aug_cfg["name"], seed, "isic2019", ext_metrics
            )
            upsert_performance_csv(
                ext_row,
                perf_csv=Path(train_cfg["paths"]["results_dir"]) / "performance.csv",
                summary_csv=Path(train_cfg["paths"]["results_dir"]) / "performance_summary.csv",
            )
        print(
            f"[{run_name}] ISIC2019 (n={isic_stats['retained']}, dups_removed={isic_stats['ham_duplicates_removed']}): "
            f"bal_acc={ext_metrics['balanced_accuracy']:.4f}, macro_f1={ext_metrics['macro_f1']:.4f}, "
            f"mel_recall={ext_metrics['mel_recall']:.4f}"
        )

    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(existing, f, indent=2)


if __name__ == "__main__":
    main()
