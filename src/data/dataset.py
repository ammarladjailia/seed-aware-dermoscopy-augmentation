"""PyTorch Dataset for HAM10000 with optional segmentation masks and disk caching."""

from pathlib import Path
from typing import Any, Dict, List, Optional
import json

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from src.data.preprocessing import resize_and_cache_image, resize_and_cache_mask


def resolve_image_paths(
    image_ids: List[str],
    image_dirs: List[str | Path],
) -> Dict[str, Path]:
    """Map each image_id to its image file across the given directories."""
    lookup: Dict[str, Path] = {}
    for d in image_dirs:
        p = Path(d)
        if not p.exists():
            continue
        for ext in ("*.jpg", "*.jpeg", "*.png"):
            for fp in p.glob(ext):
                lookup[fp.stem] = fp

    resolved: Dict[str, Path] = {}
    missing: List[str] = []
    for img_id in image_ids:
        if img_id in lookup:
            resolved[img_id] = lookup[img_id]
        else:
            missing.append(img_id)
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} images not found (examples: {missing[:5]})"
        )
    return resolved


class HAM10000Dataset(Dataset):
    """HAM10000 dataset returning image tensor, soft/hard labels, mask, and IDs."""

    def __init__(
        self,
        split_df: pd.DataFrame,
        data_cfg: Dict[str, Any],
        transform: Any = None,
        return_mask: bool = True,
        mask_log_path: Optional[str | Path] = None,
    ) -> None:
        self.df = split_df.reset_index(drop=True)
        self.data_cfg = data_cfg
        self.transform = transform
        self.return_mask = return_mask

        ham_cfg = data_cfg["ham10000"]
        prep_cfg = data_cfg["preprocessing"]

        self.classes: List[str] = list(ham_cfg["classes"])
        self.class_to_idx: Dict[str, int] = {c: i for i, c in enumerate(self.classes)}
        self.labels = np.array([self.class_to_idx[dx] for dx in self.df["dx"]], dtype=np.int64)

        self.image_size = int(prep_cfg["image_size"])
        self.use_cache = bool(prep_cfg.get("use_cache", True))
        self.cache_dir = Path(prep_cfg.get("cache_dir", "data/cache"))
        self.min_mask_area_ratio = float(ham_cfg.get("min_mask_area_ratio", 0.01))

        self.image_paths = resolve_image_paths(
            self.df["image_id"].tolist(),
            ham_cfg["image_dirs"],
        )

        mask_dir = Path(ham_cfg["mask_dir"])
        mask_suffix = ham_cfg["mask_suffix"]
        self.mask_paths: Dict[str, Optional[Path]] = {}
        missing_masks: List[str] = []
        for img_id in self.df["image_id"]:
            mp = mask_dir / f"{img_id}{mask_suffix}"
            if mp.exists():
                self.mask_paths[img_id] = mp
            else:
                self.mask_paths[img_id] = None
                missing_masks.append(img_id)

        if mask_log_path is not None:
            log_p = Path(mask_log_path)
            log_p.parent.mkdir(parents=True, exist_ok=True)
            with open(log_p, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "total_samples": len(self.df),
                        "missing_masks_count": len(missing_masks),
                        "missing_masks": missing_masks,
                    },
                    f,
                    indent=2,
                )

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        row = self.df.iloc[idx]
        img_id = str(row["image_id"])
        lesion_id = str(row["lesion_id"])
        label = int(self.labels[idx])

        img_cache = (
            self.cache_dir / f"images_{self.image_size}" / f"{img_id}.npy"
            if self.use_cache
            else None
        )
        image = resize_and_cache_image(self.image_paths[img_id], img_cache, self.image_size)

        mask_path = self.mask_paths.get(img_id)
        has_mask = False
        mask_arr = np.zeros((self.image_size, self.image_size), dtype=np.uint8)
        if self.return_mask and mask_path is not None:
            mask_cache = (
                self.cache_dir / f"masks_{self.image_size}" / f"{img_id}.npy"
                if self.use_cache
                else None
            )
            mask_arr = resize_and_cache_mask(mask_path, mask_cache, self.image_size)
            area_ratio = float(mask_arr.mean())
            has_mask = area_ratio >= self.min_mask_area_ratio

        if self.transform is not None:
            if self.return_mask:
                transformed = self.transform(image=image, mask=mask_arr)
                img_tensor = transformed["image"]
                m_out = transformed["mask"]
                if not isinstance(m_out, torch.Tensor):
                    m_out = torch.from_numpy(np.asarray(m_out))
                mask_tensor = m_out.float()
                # Re-check mask area after spatial transforms (e.g. RandomResizedCrop)
                if float(mask_tensor.mean()) < self.min_mask_area_ratio:
                    has_mask = False
            else:
                transformed = self.transform(image=image)
                img_tensor = transformed["image"]
                mask_tensor = torch.zeros((self.image_size, self.image_size), dtype=torch.float32)
        else:
            img_tensor = torch.from_numpy(image.transpose(2, 0, 1)).float() / 255.0
            mask_tensor = torch.from_numpy(mask_arr).float()

        one_hot = torch.zeros(len(self.classes), dtype=torch.float32)
        one_hot[label] = 1.0

        return {
            "image": img_tensor,
            "target": one_hot,
            "label": label,
            "mask": mask_tensor,
            "has_mask": bool(has_mask),
            "image_id": img_id,
            "lesion_id": lesion_id,
        }
