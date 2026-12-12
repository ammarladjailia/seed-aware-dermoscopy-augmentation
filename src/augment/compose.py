"""Unified batch-level augmentation composer (Cutout -> MixUp / CutMix / SaliencyMix)."""

from typing import Any, Dict, Optional, Tuple
import numpy as np
import torch

from src.augment.cutmix import apply_cutmix
from src.augment.cutout import apply_cutout
from src.augment.guided import apply_guided_cutmix, apply_guided_cutout, perturb_masks
from src.augment.mixup import apply_mixup
from src.augment.saliencymix import apply_saliencymix


def apply_batch_augmentations(
    images: torch.Tensor,
    targets: torch.Tensor,
    masks: torch.Tensor,
    aug_cfg: Dict[str, Any],
    rng: np.random.Generator,
    stats_out: Optional[Dict[str, float]] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply configured batch-level mixing augmentations in fixed order.

    Order:
      1) Optional mask perturbation for robustness testing (T4.5).
      2) Per-image Cutout (if enabled, standard or guided).
      3) With probability p_mix, apply CutMix / SaliencyMix / MixUp.
    """
    mask_perturb = str(aug_cfg.get("guided", {}).get("mask_perturb", "none"))
    if mask_perturb and mask_perturb != "none":
        masks = perturb_masks(masks, mode=mask_perturb, images=images)

    c_cfg = aug_cfg.get("cutout", {})
    if c_cfg.get("enabled", False):
        if c_cfg.get("guided", False):
            images, erased = apply_guided_cutout(images, masks, aug_cfg, rng, stats_out=stats_out)
        else:
            images, erased = apply_cutout(images, aug_cfg, rng)
        # Update effective remaining mask after cutout for downstream guided mixing
        masks = masks * (1.0 - erased)

    p_mix = float(aug_cfg.get("p_mix", 0.0))
    use_cutmix = bool(aug_cfg.get("cutmix", {}).get("enabled", False))
    use_mixup = bool(aug_cfg.get("mixup", {}).get("enabled", False))
    use_saliencymix = bool(aug_cfg.get("saliencymix", {}).get("enabled", False))

    if (use_cutmix or use_mixup or use_saliencymix) and rng.random() < p_mix:
        if use_saliencymix and not (use_cutmix or use_mixup):
            choice = "saliencymix"
        elif use_cutmix and use_mixup:
            choice = "cutmix" if rng.random() < 0.5 else "mixup"
        elif use_cutmix:
            choice = "cutmix"
        else:
            choice = "mixup"

        if choice == "saliencymix":
            images, targets = apply_saliencymix(images, targets, aug_cfg, rng)
        elif choice == "cutmix":
            cm_cfg = aug_cfg["cutmix"]
            is_guided = bool(cm_cfg.get("guided", False))
            use_lesion_target = bool(cm_cfg.get("use_lesion_target", is_guided))
            if is_guided or use_lesion_target:
                images, targets = apply_guided_cutmix(
                    images,
                    targets,
                    masks,
                    aug_cfg,
                    rng,
                    rejection=is_guided,
                    use_lesion_target=use_lesion_target,
                    stats_out=stats_out,
                )
            else:
                images, targets = apply_cutmix(images, targets, aug_cfg, rng)
        else:
            images, targets = apply_mixup(images, targets, masks, aug_cfg, rng)

    return images, targets
