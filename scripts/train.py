"""CLI script to train a single model + augmentation + seed configuration."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.augment.compose import apply_batch_augmentations
from src.train.trainer import run_training
from src.utils.config import load_run_configs


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a HAM10000 model run")
    parser.add_argument("--model", type=str, required=True, help="Model config name (e.g. resnet50)")
    parser.add_argument("--aug", type=str, required=True, help="Augmentation config name (e.g. classic)")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument("--configs-dir", type=str, default="configs")
    parser.add_argument("--imbalance", type=str, default=None, help="Override imbalance strategy")
    parser.add_argument("--run-suffix", type=str, default="", help="Optional suffix for run directory name")
    parser.add_argument("--no-resume", action="store_true", help="Disable resuming from last.pt")
    parser.add_argument("--debug", action="store_true", help="Run fast 2-epoch debug mode")
    args = parser.parse_args()

    configs = load_run_configs(args.model, args.aug, args.configs_dir)
    run_dir = run_training(
        configs=configs,
        seed=args.seed,
        debug=args.debug,
        resume=not args.no_resume,
        imbalance_override=args.imbalance,
        batch_augment_fn=apply_batch_augmentations,
        run_suffix=args.run_suffix,
    )
    print(f"Finished training run: {run_dir}")


if __name__ == "__main__":
    main()
