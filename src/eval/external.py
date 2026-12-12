"""External validation dataset loader for ISIC 2019 with HAM10000 deduplication."""

from pathlib import Path
from typing import Any, Dict, List, Set, Tuple
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from src.data.preprocessing import resize_and_cache_image


def load_isic2019_dataframe(
    data_cfg: Dict[str, Any],
    ham_metadata_csv: str | Path,
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Load ISIC 2019 metadata, map classes to HAM10000, and remove HAM10000 duplicates."""
    isic_cfg = data_cfg["isic2019"]
    gt_df = pd.read_csv(isic_cfg["groundtruth_csv"])
    meta_df = pd.read_csv(isic_cfg["metadata_csv"])
    ham_df = pd.read_csv(ham_metadata_csv)

    ham_image_ids: Set[str] = set(ham_df["image_id"].astype(str))
    ham_lesion_ids: Set[str] = set(ham_df["lesion_id"].astype(str))

    merged = gt_df.merge(meta_df[["image", "lesion_id"]], on="image", how="left")
    class_map: Dict[str, str] = isic_cfg["class_mapping"]
    excluded: List[str] = list(isic_cfg["excluded_classes"])

    # Determine one-hot label column
    all_gt_cols = list(class_map.keys()) + excluded
    argmax_col = merged[all_gt_cols].idxmax(axis=1)
    merged["isic_class"] = argmax_col

    n_total = len(merged)
    valid_mask = ~merged["isic_class"].isin(excluded)
    n_excluded_class = int((~valid_mask).sum())
    merged = merged[valid_mask].copy()

    # Deduplicate against HAM10000 by image_id or lesion_id
    dup_by_img = merged["image"].astype(str).isin(ham_image_ids)
    dup_by_lesion = merged["lesion_id"].fillna("").astype(str).isin(ham_lesion_ids)
    is_dup = dup_by_img | dup_by_lesion
    n_duplicates = int(is_dup.sum())
    merged = merged[~is_dup].copy()

    merged["dx"] = merged["isic_class"].map(class_map)
    merged = merged.rename(columns={"image": "image_id"})
    merged = merged[["image_id", "lesion_id", "dx"]].reset_index(drop=True)

    stats = {
        "total_raw": int(n_total),
        "excluded_scc_unk": n_excluded_class,
        "ham_duplicates_removed": n_duplicates,
        "retained": int(len(merged)),
    }
    return merged, stats


class ISIC2019Dataset(Dataset):
    """PyTorch Dataset for ISIC 2019 external evaluation."""

    def __init__(
        self,
        df: pd.DataFrame,
        data_cfg: Dict[str, Any],
        transform: Any,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.transform = transform
        ham_cfg = data_cfg["ham10000"]
        prep_cfg = data_cfg["preprocessing"]
        isic_cfg = data_cfg["isic2019"]

        self.classes: List[str] = list(ham_cfg["classes"])
        self.class_to_idx: Dict[str, int] = {c: i for i, c in enumerate(self.classes)}
        self.labels = np.array([self.class_to_idx[dx] for dx in self.df["dx"]], dtype=np.int64)

        self.image_size = int(prep_cfg["image_size"])
        self.use_cache = bool(prep_cfg.get("use_cache", True))
        self.cache_dir = Path(prep_cfg.get("cache_dir", "data/cache"))
        self.image_dir = Path(isic_cfg["image_dir"])

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        row = self.df.iloc[idx]
        img_id = str(row["image_id"])
        label = int(self.labels[idx])

        src_path = self.image_dir / f"{img_id}.jpg"
        if not src_path.exists():
            src_path = self.image_dir / f"{img_id}.png"

        cache_path = (
            self.cache_dir / f"isic2019_{self.image_size}" / f"{img_id}.npy"
            if self.use_cache
            else None
        )
        image = resize_and_cache_image(src_path, cache_path, self.image_size)
        img_tensor = self.transform(image=image)["image"]

        one_hot = torch.zeros(len(self.classes), dtype=torch.float32)
        one_hot[label] = 1.0

        return {
            "image": img_tensor,
            "target": one_hot,
            "label": label,
            "image_id": img_id,
        }
