"""Shortcut reliance tests: lesion_masked (inpainting) and background_only."""

from typing import Any, Dict, List, Optional
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as TF

from src.eval.metrics import compute_classification_metrics


def _tensor_to_uint8(img: torch.Tensor, mean: List[float], std: List[float]) -> np.ndarray:
    t = img.clone().cpu()
    for c in range(3):
        t[c] = t[c] * std[c] + mean[c]
    arr = (t.clamp(0.0, 1.0).permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
    return arr


def _uint8_to_tensor(arr: np.ndarray, mean: List[float], std: List[float]) -> torch.Tensor:
    t = torch.from_numpy(arr.astype(np.float32) / 255.0).permute(2, 0, 1)
    for c in range(3):
        t[c] = (t[c] - mean[c]) / std[c]
    return t


def apply_shortcut_intervention(
    image: torch.Tensor,
    mask: np.ndarray,
    mode: str,
    mean: List[float],
    std: List[float],
    inpaint_radius: int = 5,
    rng: Optional[np.random.Generator] = None,
) -> torch.Tensor:
    """Apply 'lesion_masked' (Telea/blur/noise/mean) or 'background_only' (standard/dilated) intervention."""
    bin_mask = (mask > 0.5).astype(np.uint8)
    if bin_mask.sum() == 0:
        return image.clone()

    if mode == "background_only":
        out = image.clone()
        m_t = torch.from_numpy(bin_mask).bool()
        out[:, m_t] = 0.0  # Fill lesion with dataset mean (0 after normalization)
        return out

    if mode == "background_only_dilated10":
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
        dil_mask = cv2.dilate(bin_mask, kernel, iterations=1)
        out = image.clone()
        m_t = torch.from_numpy(dil_mask > 0).bool()
        out[:, m_t] = 0.0
        return out

    if mode in ("lesion_masked", "lesion_masked_telea"):
        rgb = _tensor_to_uint8(image, mean, std)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        inpainted_bgr = cv2.inpaint(bgr, bin_mask * 255, inpaint_radius, cv2.INPAINT_TELEA)
        inpainted_rgb = cv2.cvtColor(inpainted_bgr, cv2.COLOR_BGR2RGB)
        return _uint8_to_tensor(inpainted_rgb, mean, std)

    if mode == "lesion_masked_blur":
        blurred = TF.gaussian_blur(image.unsqueeze(0), kernel_size=[21, 21], sigma=[10.0, 10.0]).squeeze(0)
        out = image.clone()
        m_t = torch.from_numpy(bin_mask).bool()
        out[:, m_t] = blurred[:, m_t]
        return out

    if mode == "lesion_masked_mean":
        out = image.clone()
        m_t = torch.from_numpy(bin_mask).bool()
        out[:, m_t] = 0.0
        return out

    if mode == "lesion_masked_noise":
        gen = rng if rng is not None else np.random.default_rng(0)
        noise_rgb = (gen.random((*bin_mask.shape, 3)) * 255.0).astype(np.uint8)
        noise_t = _uint8_to_tensor(noise_rgb, mean, std)
        out = image.clone()
        m_t = torch.from_numpy(bin_mask).bool()
        out[:, m_t] = noise_t[:, m_t]
        return out

    raise ValueError(f"Unknown shortcut mode: {mode}")


def make_random_same_area_mask(mask: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Create a random square mask with the same area as `mask` at a random location."""
    h, w = mask.shape
    area = int((mask > 0.5).sum())
    if area <= 0:
        return np.zeros_like(mask, dtype=np.uint8)
    side = max(1, min(min(h, w), int(round(np.sqrt(area)))))
    y1 = int(rng.integers(0, max(1, h - side + 1)))
    x1 = int(rng.integers(0, max(1, w - side + 1)))
    out = np.zeros((h, w), dtype=np.uint8)
    out[y1 : y1 + side, x1 : x1 + side] = 1
    return out


def make_bg_disjoint_same_area_mask(mask: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Create a compact background mask strictly disjoint from `mask` (zero lesion overlap)."""
    bin_m = (mask > 0.5).astype(np.uint8)
    h, w = bin_m.shape
    area = int(bin_m.sum())
    if area <= 0:
        return np.zeros_like(bin_m, dtype=np.uint8)
    side = max(1, min(min(h, w), int(round(np.sqrt(area)))))
    for _ in range(300):
        y1 = int(rng.integers(0, max(1, h - side + 1)))
        x1 = int(rng.integers(0, max(1, w - side + 1)))
        if int(bin_m[y1 : y1 + side, x1 : x1 + side].sum()) == 0:
            out = np.zeros((h, w), dtype=np.uint8)
            out[y1 : y1 + side, x1 : x1 + side] = 1
            return out
    bg_y, bg_x = np.where(bin_m == 0)
    out = np.zeros((h, w), dtype=np.uint8)
    if len(bg_y) > 0:
        pick = int(rng.integers(0, len(bg_y)))
        cy, cx = bg_y[pick], bg_x[pick]
        dist2 = (bg_y - cy) ** 2 + (bg_x - cx) ** 2
        k = min(area, len(bg_y))
        sel = np.argpartition(dist2, k - 1)[:k] if k < len(bg_y) else np.arange(len(bg_y))
        out[bg_y[sel], bg_x[sel]] = 1
    return out


@torch.no_grad()
def evaluate_shortcuts(
    model: nn.Module,
    dataset: Any,
    device: torch.device,
    class_names: List[str],
    mean: List[float],
    std: List[float],
    modes: List[str],
    batch_size: int = 32,
    inpaint_radius: int = 5,
    ece_bins: int = 15,
) -> Dict[str, Dict[str, float]]:
    """Evaluate classification performance under shortcut interventions on masked samples."""
    model.eval()
    results: Dict[str, Dict[str, float]] = {}

    valid_samples = [dataset[i] for i in range(len(dataset)) if dataset[i]["has_mask"]]
    if not valid_samples:
        return results

    use_amp = device.type == "cuda"
    for mode in ["original"] + list(modes):
        probs_list = []
        labels_list = []
        batch_imgs = []
        for pos, sample in enumerate(valid_samples):
            img = sample["image"]
            if mode != "original":
                img = apply_shortcut_intervention(
                    img,
                    sample["mask"].numpy(),
                    mode=mode,
                    mean=mean,
                    std=std,
                    inpaint_radius=inpaint_radius,
                )
            batch_imgs.append(img)
            labels_list.append(int(sample["label"]))

            if len(batch_imgs) == batch_size or pos == len(valid_samples) - 1:
                x = torch.stack(batch_imgs, dim=0).to(device)
                with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.bfloat16):
                    p = F.softmax(model(x).float(), dim=-1).cpu().numpy()
                probs_list.append(p)
                batch_imgs = []

        probs = np.concatenate(probs_list, axis=0)
        labels = np.array(labels_list, dtype=np.int64)
        m = compute_classification_metrics(probs, labels, class_names, ece_bins=ece_bins)
        results[mode] = {
            "accuracy": m["accuracy"],
            "balanced_accuracy": m["balanced_accuracy"],
            "macro_f1": m["macro_f1"],
            "mel_recall": m["mel_recall"],
            "n_samples": int(len(labels)),
        }

    if "original" in results:
        orig_f1 = results["original"]["macro_f1"]
        orig_acc = results["original"]["balanced_accuracy"]
        for mode in modes:
            if mode in results:
                results[mode]["delta_macro_f1"] = results[mode]["macro_f1"] - orig_f1
                results[mode]["delta_balanced_accuracy"] = results[mode]["balanced_accuracy"] - orig_acc

    return results
