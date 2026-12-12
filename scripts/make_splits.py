"""CLI script to generate train/val/test splits and verify dataset integrity."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.dataset import resolve_image_paths
from src.data.splits import create_stratified_group_splits, save_splits_and_summary, validate_splits
from src.utils.config import load_yaml


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate HAM10000 splits grouped by lesion_id")
    parser.add_argument("--config", type=str, default="configs/data.yaml")
    parser.add_argument("--summary-out", type=str, default="results/dataset_summary.json")
    args = parser.parse_args()

    data_cfg = load_yaml(args.config)
    ham_cfg = data_cfg["ham10000"]
    split_cfg = data_cfg["split"]

    df_splits = create_stratified_group_splits(ham_cfg["metadata_csv"], split_cfg)
    summary = validate_splits(df_splits, split_cfg)

    resolved_imgs = resolve_image_paths(df_splits["image_id"].tolist(), ham_cfg["image_dirs"])
    mask_dir = Path(ham_cfg["mask_dir"])
    mask_suffix = ham_cfg["mask_suffix"]
    n_masks = sum(1 for img_id in df_splits["image_id"] if (mask_dir / f"{img_id}{mask_suffix}").exists())

    summary["images_found"] = len(resolved_imgs)
    summary["masks_found"] = int(n_masks)
    summary["masks_missing"] = int(len(df_splits) - n_masks)

    csv_out, sum_out = save_splits_and_summary(
        df_splits, summary, split_cfg["csv_path"], args.summary_out
    )

    print(f"Splits saved to {csv_out} | Summary saved to {sum_out}")
    print(
        f"Images found: {summary['images_found']}/{summary['total_images']} | "
        f"Masks found: {summary['masks_found']}/{summary['total_images']}"
    )
    for split_name in ("train", "val", "test"):
        info = summary["splits"][split_name]
        print(
            f"  {split_name:5s}: {info['n_images']:5d} images ({info['ratio']*100:5.2f}%), "
            f"{info['n_lesions']:5d} lesions | classes: {info['class_counts']}"
        )


if __name__ == "__main__":
    main()
