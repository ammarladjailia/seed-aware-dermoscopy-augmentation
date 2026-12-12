"""Segmentation-guided Cutout and CutMix operators preserving lesion integrity."""

from typing import Any, Dict, Optional, Tuple
import cv2
import numpy as np
import torch
import torch.nn.functional as F

from src.augment.cutmix import sample_cutmix_bbox


def perturb_masks(
    masks: torch.Tensor,
    mode: str = "none",
    images: Optional[torch.Tensor] = None,
    mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
    std: Tuple[float, float, float] = (0.229, 0.224, 0.225),
) -> torch.Tensor:
    """Apply morphological perturbation or automatic Otsu segmentation to lesion masks."""
    if not mode or mode == "none":
        return masks
    if mode in ("dilate_k5", "dilate_k11"):
        k = 5 if mode == "dilate_k5" else 11
        return F.max_pool2d(masks.unsqueeze(1).float(), kernel_size=k, stride=1, padding=k // 2).squeeze(1)
    if mode == "erode_k5":
        k = 5
        inv = 1.0 - masks.unsqueeze(1).float()
        eroded = 1.0 - F.max_pool2d(inv, kernel_size=k, stride=1, padding=k // 2)
        return eroded.squeeze(1).clamp(0.0, 1.0)
    if mode == "auto_otsu":
        if images is None:
            raise ValueError("images tensor is required for auto_otsu mask perturbation")
        b, _, h, w = images.shape
        mean_t = torch.tensor(mean, device=images.device, dtype=images.dtype).view(1, 3, 1, 1)
        std_t = torch.tensor(std, device=images.device, dtype=images.dtype).view(1, 3, 1, 1)
        rgb = (images * std_t + mean_t).clamp(0.0, 1.0)
        gray_np = (rgb.mean(dim=1).detach().cpu().numpy() * 255.0).round().astype(np.uint8)
        out = np.zeros((b, h, w), dtype=np.float32)
        for idx in range(b):
            g = cv2.GaussianBlur(gray_np[idx], (5, 5), 0)
            _, th = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
            # If border pixels are mostly foreground, invert so center lesion is foreground
            border_mean = float(np.concatenate([th[0, :], th[-1, :], th[:, 0], th[:, -1]]).mean())
            if border_mean > 127.5:
                th = 255 - th
            out[idx] = (th > 0).astype(np.float32)
        return torch.from_numpy(out).to(device=masks.device, dtype=masks.dtype)
    raise ValueError(f"Unknown mask_perturb mode: {mode}")


def _accum_stat(stats_out: Optional[Dict[str, float]], key: str, value: float) -> None:
    if stats_out is not None:
        stats_out[key] = float(stats_out.get(key, 0.0)) + float(value)


def apply_guided_cutout(
    images: torch.Tensor,
    masks: torch.Tensor,
    aug_cfg: Dict[str, Any],
    rng: np.random.Generator,
    stats_out: Optional[Dict[str, float]] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply lesion-preserving Cutout via rejection sampling (overlap <= tau)."""
    c_cfg = aug_cfg["cutout"]
    g_cfg = aug_cfg["guided"]
    p = float(c_cfg["p"])
    scale_min = float(c_cfg["scale_min"])
    scale_max = float(c_cfg["scale_max"])
    fill_value = float(c_cfg.get("fill_value", 0.0))
    tau = float(g_cfg["tau"])
    max_tries = int(g_cfg["max_tries"])

    b, _, h, w = images.shape
    out = images.clone()
    erased_masks = torch.zeros((b, h, w), dtype=torch.float32, device=images.device)

    for i in range(b):
        if rng.random() >= p:
            continue
        _accum_stat(stats_out, "cutout_attempted", 1.0)
        lesion_mask = masks[i]
        lesion_area = float(lesion_mask.sum().item())

        accepted_box = None
        accepted_frac = 0.0
        for _ in range(max_tries):
            side = max(1, int(round(rng.uniform(scale_min, scale_max) * min(h, w))))
            side = min(side, h, w)
            y1 = int(rng.integers(0, h - side + 1))
            x1 = int(rng.integers(0, w - side + 1))
            y2, x2 = y1 + side, x1 + side

            if lesion_area <= 0.0:
                accepted_box = (y1, x1, y2, x2)
                break

            covered = float(lesion_mask[y1:y2, x1:x2].sum().item())
            frac = covered / lesion_area
            if frac <= tau:
                accepted_box = (y1, x1, y2, x2)
                accepted_frac = frac
                break

        if accepted_box is not None:
            y1, x1, y2, x2 = accepted_box
            out[i, :, y1:y2, x1:x2] = fill_value
            erased_masks[i, y1:y2, x1:x2] = 1.0
            _accum_stat(stats_out, "cutout_accepted", 1.0)
            if stats_out is not None and "_cutout_sides" in stats_out:
                stats_out["_cutout_sides"].append(int(y2 - y1))
            if lesion_area > 0.0:
                _accum_stat(stats_out, "cutout_occluded_frac_sum", accepted_frac)
                _accum_stat(stats_out, "cutout_lesion_count", 1.0)
        else:
            _accum_stat(stats_out, "cutout_fallback", 1.0)

    return out, erased_masks


def _partner_lesion_patch(
    image_j: torch.Tensor,
    mask_j: torch.Tensor,
    out_h: int,
    out_w: int,
    margin: float,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Crop the partner's lesion bounding box (plus a relative margin) and resize it to (out_h, out_w).

    Returns (patch_image [C, out_h, out_w], patch_mask [out_h, out_w]) or None if the partner has no lesion.
    """
    ys, xs = torch.nonzero(mask_j > 0.5, as_tuple=True)
    if ys.numel() == 0:
        return None
    h, w = mask_j.shape
    y1, y2 = int(ys.min()), int(ys.max()) + 1
    x1, x2 = int(xs.min()), int(xs.max()) + 1
    my, mx = int(round(margin * (y2 - y1))), int(round(margin * (x2 - x1)))
    y1, y2 = max(0, y1 - my), min(h, y2 + my)
    x1, x2 = max(0, x1 - mx), min(w, x2 + mx)
    crop = image_j[:, y1:y2, x1:x2].unsqueeze(0)
    crop_m = mask_j[y1:y2, x1:x2].unsqueeze(0).unsqueeze(0).float()
    patch = F.interpolate(crop, size=(out_h, out_w), mode="bilinear", align_corners=False)[0]
    patch_m = F.interpolate(crop_m, size=(out_h, out_w), mode="nearest")[0, 0]
    return patch.to(image_j.dtype), patch_m


def apply_guided_cutmix(
    images: torch.Tensor,
    targets: torch.Tensor,
    masks: torch.Tensor,
    aug_cfg: Dict[str, Any],
    rng: np.random.Generator,
    rejection: Optional[bool] = None,
    use_lesion_target: Optional[bool] = None,
    stats_out: Optional[Dict[str, float]] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply CutMix with optional geometric rejection (overlap <= tau) and lesion-area soft targets.

    cutmix.source selects the pasted content:
      "same_coords" (default): the partner's pixels at the same box coordinates (standard CutMix);
      "partner_lesion": the partner's lesion bounding box (plus cutmix.lesion_margin), resized to the
                        accepted box, so the pasted region always contains the partner lesion.
    """
    cm_cfg = aug_cfg["cutmix"]
    g_cfg = aug_cfg.get("guided", {"tau": 0.2, "max_tries": 10})
    alpha = float(cm_cfg["alpha"])
    tau = float(g_cfg["tau"])
    max_tries = int(g_cfg["max_tries"])
    do_rejection = bool(cm_cfg.get("guided", True)) if rejection is None else bool(rejection)
    do_lesion_target = bool(cm_cfg.get("use_lesion_target", True)) if use_lesion_target is None else bool(use_lesion_target)
    source = str(cm_cfg.get("source", "same_coords"))
    if source not in ("same_coords", "partner_lesion"):
        raise ValueError(f"Unknown cutmix.source: {source}")
    lesion_margin = float(cm_cfg.get("lesion_margin", 0.1))

    b, _, h, w = images.shape
    if b < 2:
        return images, targets

    perm = rng.permutation(b)
    out = images.clone()
    mixed_targets = targets.clone()

    for i in range(b):
        _accum_stat(stats_out, "cutmix_attempted", 1.0)
        j = int(perm[i])
        m_i = masks[i]
        m_j = masks[j]
        lesion_i_total = float(m_i.sum().item())

        accepted = None
        tries = max_tries if do_rejection else 1
        for _ in range(tries):
            lam = float(rng.beta(alpha, alpha)) if alpha > 0.0 else 1.0
            y1, x1, y2, x2, lam_area = sample_cutmix_bbox(h, w, lam, rng)
            if lesion_i_total <= 0.0:
                accepted = (y1, x1, y2, x2, lam_area, 0.0)
                break
            covered_i = float(m_i[y1:y2, x1:x2].sum().item())
            if (not do_rejection) or ((covered_i / lesion_i_total) <= tau):
                accepted = (y1, x1, y2, x2, lam_area, covered_i)
                break

        if accepted is None:
            _accum_stat(stats_out, "cutmix_fallback", 1.0)
            _accum_stat(stats_out, "cutmix_lam_lesion_sum", 1.0)
            _accum_stat(stats_out, "cutmix_lam_area_sum", 1.0)
            _accum_stat(stats_out, "cutmix_lam_eq_1", 1.0)
            continue

        y1, x1, y2, x2, lam_area, covered_i = accepted
        pasted = None
        if source == "partner_lesion":
            pasted = _partner_lesion_patch(images[j], m_j, y2 - y1, x2 - x1, lesion_margin)
        if pasted is not None:
            out[i, :, y1:y2, x1:x2] = pasted[0]
            lesion_j_pasted = float(pasted[1].sum().item())
            _accum_stat(stats_out, "cutmix_partner_lesion_pasted", 1.0)
        else:
            out[i, :, y1:y2, x1:x2] = images[j, :, y1:y2, x1:x2]
            lesion_j_pasted = float(m_j[y1:y2, x1:x2].sum().item())
        _accum_stat(stats_out, "cutmix_accepted", 1.0)
        if stats_out is not None and "_cutmix_hw" in stats_out:
            stats_out["_cutmix_hw"].append((int(y2 - y1), int(x2 - x1)))

        lesion_i_rem = max(0.0, lesion_i_total - covered_i)
        denom = lesion_i_rem + lesion_j_pasted
        if denom > 0.0:
            lam_lesion = lesion_i_rem / denom
        else:
            lam_lesion = lam_area

        lam_final = lam_lesion if do_lesion_target else lam_area
        mixed_targets[i] = lam_final * targets[i] + (1.0 - lam_final) * targets[j]

        _accum_stat(stats_out, "cutmix_lam_lesion_sum", lam_lesion)
        _accum_stat(stats_out, "cutmix_lam_area_sum", lam_area)
        if lam_final >= 1.0 - 1e-6:
            _accum_stat(stats_out, "cutmix_lam_eq_1", 1.0)
        if lesion_i_total > 0.0:
            _accum_stat(stats_out, "cutmix_occluded_frac_sum", covered_i / lesion_i_total)
            _accum_stat(stats_out, "cutmix_lesion_count", 1.0)

    return out, mixed_targets
