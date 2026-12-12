"""Faithfulness evaluation via deletion and insertion AUC curves."""

from typing import Dict, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as TF


def _make_baseline_image(
    image: torch.Tensor,
    fill_mode: str = "blur",
    blur_ksize: int = 21,
    blur_sigma: float = 10.0,
) -> torch.Tensor:
    """Create baseline reference image (Gaussian blurred or zero/mean)."""
    if fill_mode == "blur":
        k = blur_ksize if blur_ksize % 2 == 1 else blur_ksize + 1
        return TF.gaussian_blur(image.unsqueeze(0), kernel_size=[k, k], sigma=[blur_sigma, blur_sigma]).squeeze(0)
    if fill_mode == "mean":
        return torch.zeros_like(image)
    raise ValueError(f"Unknown fidelity fill_mode: {fill_mode}")


@torch.no_grad()
def compute_deletion_insertion(
    model: nn.Module,
    image: torch.Tensor,
    saliency: np.ndarray,
    target_class: int,
    device: torch.device,
    steps: int = 50,
    fill_mode: str = "blur",
    blur_ksize: int = 21,
    blur_sigma: float = 10.0,
) -> Dict[str, Any] if False else Dict[str, object]:
    """Compute Deletion and Insertion curves and their normalized AUCs in [0, 1]."""
    model.eval()
    c, h, w = image.shape
    total_pixels = h * w
    img_dev = image.to(device)
    baseline = _make_baseline_image(img_dev, fill_mode, blur_ksize, blur_sigma)

    order = np.argsort(-saliency.ravel())
    order_t = torch.from_numpy(order).to(device)

    del_imgs = []
    ins_imgs = []
    img_flat = img_dev.view(c, total_pixels)
    base_flat = baseline.view(c, total_pixels)

    for step in range(steps + 1):
        k = int(round((step / float(steps)) * total_pixels))
        top_idx = order_t[:k]

        d_flat = img_flat.clone()
        if k > 0:
            d_flat[:, top_idx] = base_flat[:, top_idx]
        del_imgs.append(d_flat.view(c, h, w))

        i_flat = base_flat.clone()
        if k > 0:
            i_flat[:, top_idx] = img_flat[:, top_idx]
        ins_imgs.append(i_flat.view(c, h, w))

    del_batch = torch.stack(del_imgs, dim=0)
    ins_batch = torch.stack(ins_imgs, dim=0)

    use_amp = device.type == "cuda"
    with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.bfloat16):
        del_probs = F.softmax(model(del_batch).float(), dim=-1)[:, target_class].cpu().numpy()
        ins_probs = F.softmax(model(ins_batch).float(), dim=-1)[:, target_class].cpu().numpy()

    x = np.linspace(0.0, 1.0, steps + 1)
    del_auc = float(np.clip(np.trapezoid(del_probs, x), 0.0, 1.0))
    ins_auc = float(np.clip(np.trapezoid(ins_probs, x), 0.0, 1.0))

    return {
        "deletion_auc": del_auc,
        "insertion_auc": ins_auc,
        "deletion_curve": del_probs.tolist(),
        "insertion_curve": ins_probs.tolist(),
    }
