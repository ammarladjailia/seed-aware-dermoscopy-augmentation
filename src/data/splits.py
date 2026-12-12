"""Stratified group splitting by lesion_id and leakage validation."""

from pathlib import Path
from typing import Any, Dict, Tuple
import json

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


def create_stratified_group_splits(
    metadata_csv: str | Path,
    split_cfg: Dict[str, Any],
) -> pd.DataFrame:
    """Split HAM10000 into train/val/test grouped by lesion_id without data leakage."""
    df = pd.read_csv(metadata_csv)
    required_cols = {"image_id", "lesion_id", "dx"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in {metadata_csv}: {missing}")

    n_folds = int(split_cfg["n_folds"])
    seed = int(split_cfg["seed"])
    train_folds = set(split_cfg["train_folds"])
    val_folds = set(split_cfg["val_folds"])
    test_folds = set(split_cfg["test_folds"])

    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    fold_assignment = pd.Series(index=df.index, dtype=int)

    for fold_idx, (_, val_idx) in enumerate(
        sgkf.split(df, df["dx"], groups=df["lesion_id"])
    ):
        fold_assignment.iloc[val_idx] = fold_idx

    def _map_split(fold_id: int) -> str:
        if fold_id in train_folds:
            return "train"
        if fold_id in val_folds:
            return "val"
        if fold_id in test_folds:
            return "test"
        raise ValueError(f"Fold {fold_id} is not assigned to train/val/test.")

    out = df[["image_id", "lesion_id", "dx"]].copy()
    out["split"] = fold_assignment.map(_map_split)
    validate_splits(out, split_cfg)
    return out


def validate_splits(df: pd.DataFrame, split_cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Verify zero lesion_id leakage across splits and check class proportions."""
    splits = {}
    for name in ("train", "val", "test"):
        splits[name] = set(df.loc[df["split"] == name, "lesion_id"].unique())

    leak_tv = splits["train"] & splits["val"]
    leak_tt = splits["train"] & splits["test"]
    leak_vt = splits["val"] & splits["test"]
    if leak_tv or leak_tt or leak_vt:
        raise AssertionError(
            f"lesion_id leakage detected: tv={len(leak_tv)}, tt={len(leak_tt)}, vt={len(leak_vt)}"
        )

    target_ratios = split_cfg["target_ratios"]
    tol = float(split_cfg["ratio_tolerance"])
    total_images = len(df)
    summary: Dict[str, Any] = {
        "total_images": int(total_images),
        "total_lesions": int(df["lesion_id"].nunique()),
        "splits": {},
        "per_class_proportions": {},
    }

    for name in ("train", "val", "test"):
        sub = df[df["split"] == name]
        ratio = len(sub) / total_images
        target = float(target_ratios[name])
        if abs(ratio - target) > tol:
            raise AssertionError(
                f"Global split ratio {name}={ratio:.4f} outside tolerance {target}+/-{tol}"
            )
        summary["splits"][name] = {
            "n_images": int(len(sub)),
            "n_lesions": int(sub["lesion_id"].nunique()),
            "ratio": round(ratio, 4),
            "class_counts": {str(k): int(v) for k, v in sub["dx"].value_counts().to_dict().items()},
        }

    for dx, group in df.groupby("dx"):
        n_cls = len(group)
        cls_ratios = {}
        for name in ("train", "val", "test"):
            r = float((group["split"] == name).sum()) / n_cls
            cls_ratios[name] = round(r, 4)
            target = float(target_ratios[name])
            if abs(r - target) > tol:
                raise AssertionError(
                    f"Class {dx}, split {name}: ratio {r:.4f} outside tolerance {target}+/-{tol}"
                )
        summary["per_class_proportions"][str(dx)] = cls_ratios

    return summary


def save_splits_and_summary(
    df: pd.DataFrame,
    summary: Dict[str, Any],
    csv_path: str | Path,
    summary_path: str | Path,
) -> Tuple[Path, Path]:
    """Save the split CSV and summary JSON files."""
    csv_out = Path(csv_path)
    csv_out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_out, index=False)

    sum_out = Path(summary_path)
    sum_out.parent.mkdir(parents=True, exist_ok=True)
    with open(sum_out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    return csv_out, sum_out
