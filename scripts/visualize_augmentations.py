"""Visualize 16 augmented training examples per augmentation configuration."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.augment.compose import apply_batch_augmentations
from src.data.dataset import HAM10000Dataset
from src.data.preprocessing import build_transforms
from src.utils.config import load_yaml
from src.utils.repro import set_seed


def denormalize(img: torch.Tensor, mean: list[float], std: list[float]) -> np.ndarray:
    """Convert normalized CHW tensor back to uint8 HWC array."""
    t = img.clone().cpu()
    for c in range(3):
        t[c] = t[c] * std[c] + mean[c]
    arr = t.clamp(0.0, 1.0).permute(1, 2, 0).numpy()
    return arr


def main() -> None:
    parser = argparse.ArgumentParser(description="Save 16 augmented examples per config")
    parser.add_argument(
        "--augs",
        nargs="+",
        default=["none", "classic", "cutout", "cutmix", "mixup", "triple", "guided"],
    )
    parser.add_argument("--out-dir", type=str, default="figures/aug_examples")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    set_seed(args.seed)
    data_cfg = load_yaml("configs/data.yaml")
    split_df = pd.read_csv(data_cfg["split"]["csv_path"])
    train_df = split_df[split_df["split"] == "train"].head(16).reset_index(drop=True)
    classes = list(data_cfg["ham10000"]["classes"])
    mean = list(data_cfg["preprocessing"]["mean"])
    std = list(data_cfg["preprocessing"]["std"])

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for aug_name in args.augs:
        aug_cfg = load_yaml(f"configs/aug/{aug_name}.yaml")
        tf = build_transforms(aug_cfg, data_cfg, is_train=True)
        ds = HAM10000Dataset(train_df, data_cfg, transform=tf, return_mask=True)
        batch = next(iter(DataLoader(ds, batch_size=16, shuffle=False)))

        rng = np.random.default_rng(args.seed)
        aug_cfg_vis = dict(aug_cfg)
        if aug_cfg_vis.get("p_mix", 0.0) > 0:
            aug_cfg_vis["p_mix"] = 1.0

        imgs, targets = apply_batch_augmentations(
            batch["image"], batch["target"], batch["mask"], aug_cfg_vis, rng
        )

        fig, axes = plt.subplots(4, 4, figsize=(12, 12))
        for idx, ax in enumerate(axes.flat):
            vis_img = denormalize(imgs[idx], mean, std)
            ax.imshow(vis_img)
            # Overlay segmentation mask contour for guided vs blind comparison
            mask_np = batch["mask"][idx].numpy()
            if mask_np.max() > 0:
                ax.contour(mask_np, levels=[0.5], colors=["lime"], linewidths=1.0)
            top2 = torch.topk(targets[idx], k=2)
            lbl_parts = [
                f"{classes[int(c)]}:{float(w):.2f}"
                for w, c in zip(top2.values, top2.indices)
                if float(w) > 0.01
            ]
            ax.set_title(" | ".join(lbl_parts), fontsize=8)
            ax.axis("off")

        fig.suptitle(f"Augmentation: {aug_name} (16 examples)", fontsize=14)
        fig.tight_layout()
        fig.savefig(out_dir / f"aug_{aug_name}.png", dpi=200)
        plt.close(fig)
        print(f"Saved {out_dir / f'aug_{aug_name}.png'}")


if __name__ == "__main__":
    main()
