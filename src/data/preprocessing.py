"""Image/mask resizing cache and base augmentation transforms."""

import os
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
import uuid

import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2
import numpy as np
from PIL import Image
import torch
import torchvision.transforms as T


def _atomic_save_npy(arr: np.ndarray, cache_path: Path) -> None:
    """Safely write a .npy file using a process-unique temporary path."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = cache_path.with_name(f"{cache_path.stem}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp.npy")
    try:
        np.save(tmp_path, arr)
        tmp_path.replace(cache_path)
    except FileNotFoundError:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def resize_and_cache_image(
    src_path: Path,
    cache_path: Optional[Path],
    image_size: int,
) -> np.ndarray:
    """Load an RGB image, resize with bicubic interpolation, and cache as uint8 .npy."""
    if cache_path is not None and cache_path.exists():
        return np.load(cache_path)

    with Image.open(src_path) as img:
        img_rgb = img.convert("RGB")
        if img_rgb.size != (image_size, image_size):
            img_rgb = img_rgb.resize((image_size, image_size), Image.Resampling.BICUBIC)
        arr = np.asarray(img_rgb, dtype=np.uint8)

    if cache_path is not None:
        _atomic_save_npy(arr, cache_path)
    return arr


def resize_and_cache_mask(
    src_path: Path,
    cache_path: Optional[Path],
    image_size: int,
) -> np.ndarray:
    """Load a binary mask (0/1), resize with nearest interpolation, and cache as uint8 .npy."""
    if cache_path is not None and cache_path.exists():
        return np.load(cache_path)

    with Image.open(src_path) as m:
        m_gray = m.convert("L")
        if m_gray.size != (image_size, image_size):
            m_gray = m_gray.resize((image_size, image_size), Image.Resampling.NEAREST)
        arr = (np.asarray(m_gray, dtype=np.uint8) > 127).astype(np.uint8)

    if cache_path is not None:
        _atomic_save_npy(arr, cache_path)
    return arr


class TorchvisionTransformWrapper:
    """Apply a torchvision transform (RandAugment/TrivialAugmentWide) to RGB + mask."""

    def __init__(
        self,
        tv_transform: Any,
        image_size: int,
        mean: Tuple[float, ...],
        std: Tuple[float, ...],
    ) -> None:
        self.tv_transform = tv_transform
        self.to_tensor_norm = T.Compose(
            [
                T.Resize((image_size, image_size), interpolation=T.InterpolationMode.BICUBIC),
                T.ToTensor(),
                T.Normalize(mean=mean, std=std),
            ]
        )

    def __call__(self, image: np.ndarray, mask: Optional[np.ndarray] = None) -> Dict[str, Any]:
        pil_img = Image.fromarray(image)
        aug_img = self.tv_transform(pil_img)
        tensor_img = self.to_tensor_norm(aug_img)
        out: Dict[str, Any] = {"image": tensor_img}
        if mask is not None:
            out["mask"] = torch.from_numpy(mask.astype(np.float32))
        return out


def build_transforms(
    aug_cfg: Dict[str, Any],
    data_cfg: Dict[str, Any],
    is_train: bool,
) -> Any:
    """Build spatial and photometric transform pipeline."""
    prep = data_cfg["preprocessing"]
    image_size = int(prep["image_size"])
    mean = tuple(float(x) for x in prep["mean"])
    std = tuple(float(x) for x in prep["std"])

    if not is_train or aug_cfg.get("base", "none") == "none":
        return A.Compose(
            [
                A.Resize(image_size, image_size, interpolation=cv2.INTER_CUBIC),
                A.Normalize(mean=mean, std=std),
                ToTensorV2(),
            ]
        )

    base = aug_cfg["base"]
    if base == "classic":
        c = aug_cfg["classic"]
        cj = c["color_jitter"]
        rrc_scale = tuple(float(x) for x in c["rrc_scale"])
        return A.Compose(
            [
                A.HorizontalFlip(p=float(c["hflip_p"])),
                A.VerticalFlip(p=float(c["vflip_p"])),
                A.Rotate(
                    limit=int(c["rotate_limit"]),
                    border_mode=cv2.BORDER_REFLECT_101,
                    p=float(c["rotate_p"]),
                ),
                A.RandomResizedCrop(
                    size=(image_size, image_size),
                    scale=rrc_scale,
                    interpolation=cv2.INTER_CUBIC,
                    p=float(c["rrc_p"]),
                ),
                A.ColorJitter(
                    brightness=float(cj["brightness"]),
                    contrast=float(cj["contrast"]),
                    saturation=float(cj["saturation"]),
                    hue=float(cj["hue"]),
                    p=float(cj["p"]),
                ),
                A.Normalize(mean=mean, std=std),
                ToTensorV2(),
            ]
        )

    if base == "randaug":
        ra = aug_cfg["randaug"]
        tv_tf = T.RandAugment(
            num_ops=int(ra["num_ops"]),
            magnitude=int(ra["magnitude"]),
        )
        return TorchvisionTransformWrapper(tv_tf, image_size, mean, std)

    if base == "trivialaug":
        tv_tf = T.TrivialAugmentWide()
        return TorchvisionTransformWrapper(tv_tf, image_size, mean, std)

    raise ValueError(f"Unknown base augmentation: {base}")
