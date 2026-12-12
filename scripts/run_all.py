"""Orchestrator script to run full ablation training, evaluation, and explainability."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.augment.compose import apply_batch_augmentations
from src.train.trainer import run_training
from src.utils.config import load_run_configs, load_yaml


ALL_AUGS = [
    "none",
    "classic",
    "randaug",
    "trivialaug",
    "cutout",
    "cutmix",
    "mixup",
    "cutout_cutmix",
    "cutout_mixup",
    "cutmix_mixup",
    "triple",
    "guided",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full ablation pipeline")
    parser.add_argument("--models", nargs="+", default=["resnet50"])
    parser.add_argument("--augs", nargs="+", default=["all"])
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--configs-dir", type=str, default="configs")
    parser.add_argument("--imbalance", type=str, default=None)
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--force", action="store_true", help="Re-run even if best.pt and metrics.json exist")
    args = parser.parse_args()

    train_cfg = load_yaml(Path(args.configs_dir) / "train.yaml")
    augs = ALL_AUGS if args.augs == ["all"] else args.augs
    seeds = [0] if args.debug else (args.seeds if args.seeds is not None else list(train_cfg["seeds"]))

    for model_name in args.models:
        for aug_name in augs:
            for seed in seeds:
                configs = load_run_configs(model_name, aug_name, args.configs_dir)
                prefix = "debug__" if args.debug else ""
                run_name = f"{prefix}{model_name}__{aug_name}__seed{seed}"
                run_dir = Path(train_cfg["paths"]["runs_dir"]) / run_name
                if not args.force and (run_dir / "best.pt").exists() and (run_dir / "metrics.json").exists():
                    print(f"[SKIP] {run_name} already completed.")
                    continue
                print(f"[START] {run_name}")
                run_training(
                    configs=configs,
                    seed=seed,
                    debug=args.debug,
                    resume=not args.force,
                    imbalance_override=args.imbalance,
                    batch_augment_fn=apply_batch_augmentations,
                )


if __name__ == "__main__":
    main()
