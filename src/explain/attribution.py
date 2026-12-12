"""Attribution map generators for CNNs (Grad-CAM++, Score-CAM) and ViTs (Rollout, Grad-CAM)."""

from typing import Any, Dict, List, Optional
import cv2
import numpy as np
import torch
import torch.nn as nn
from pytorch_grad_cam import GradCAM, GradCAMPlusPlus, LayerCAM, ScoreCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget


def resolve_module_path(model: nn.Module, path: str) -> nn.Module:
    """Resolve a dotted/indexed module path like 'layer4[-1]' or 'blocks[-1].norm1'."""
    curr: Any = model
    for part in path.split("."):
        if "[" in part and part.endswith("]"):
            attr, idx_str = part[:-1].split("[")
            curr = getattr(curr, attr)[int(idx_str)]
        else:
            curr = getattr(curr, part)
    return curr


def vit_reshape_transform(tensor: torch.Tensor, height: int = 14, width: int = 14) -> torch.Tensor:
    """Reshape ViT token activations (B, 1+H*W, C) into spatial (B, C, H, W)."""
    result = tensor[:, 1:, :].reshape(tensor.size(0), height, width, tensor.size(2))
    return result.permute(0, 3, 1, 2)


def normalize_saliency_map(cam: np.ndarray, image_size: int = 224) -> np.ndarray:
    """Normalize a 2D saliency map into [0, 1] and resize to (image_size, image_size)."""
    if cam.shape != (image_size, image_size):
        cam = cv2.resize(cam.astype(np.float32), (image_size, image_size), interpolation=cv2.INTER_CUBIC)
    cam = np.maximum(cam, 0.0).astype(np.float32)
    c_min, c_max = float(cam.min()), float(cam.max())
    if c_max - c_min > 1e-8:
        cam = (cam - c_min) / (c_max - c_min)
    else:
        cam = np.zeros((image_size, image_size), dtype=np.float32)
    return np.clip(cam, 0.0, 1.0)


def compute_attention_rollout(
    model: nn.Module,
    images: torch.Tensor,
    discard_ratio: float = 0.9,
    image_size: int = 224,
) -> np.ndarray:
    """Compute ViT Attention Rollout maps for a batch of images."""
    attentions: List[torch.Tensor] = []
    hooks = []
    prev_fused = []

    for blk in getattr(model, "blocks", []):
        attn_mod = getattr(blk, "attn", None)
        if attn_mod is None:
            continue
        if hasattr(attn_mod, "fused_attn"):
            prev_fused.append((attn_mod, attn_mod.fused_attn))
            attn_mod.fused_attn = False

        def _hook(_mod, _inp, out):
            attentions.append(out.detach().cpu())

        if hasattr(attn_mod, "attn_drop"):
            hooks.append(attn_mod.attn_drop.register_forward_hook(_hook))

    try:
        with torch.no_grad():
            _ = model(images)
    finally:
        for h in hooks:
            h.remove()
        for attn_mod, old_val in prev_fused:
            attn_mod.fused_attn = old_val

    if not attentions:
        return np.zeros((images.shape[0], image_size, image_size), dtype=np.float32)

    b = images.shape[0]
    n_tokens = attentions[0].shape[-1]
    result = torch.eye(n_tokens).unsqueeze(0).repeat(b, 1, 1)

    for attn in attentions:
        # Average across heads: (B, N, N)
        attn_heads_fused = attn.mean(dim=1)
        if discard_ratio > 0.0:
            flat = attn_heads_fused.view(b, -1)
            k = int(flat.shape[1] * discard_ratio)
            if k > 0:
                _, idx = flat.topk(k, dim=-1, largest=False)
                flat.scatter_(1, idx, 0.0)
        eye = torch.eye(n_tokens).unsqueeze(0)
        a = 0.5 * attn_heads_fused + 0.5 * eye
        a = a / a.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        result = torch.bmm(a, result)

    # CLS token attention to patch tokens
    mask = result[:, 0, 1:]
    grid_size = int(np.sqrt(mask.shape[1]))
    maps = mask.reshape(b, grid_size, grid_size).numpy()
    return np.stack([normalize_saliency_map(m, image_size=image_size) for m in maps], axis=0)


def compute_chefer_vit_attribution(
    model: nn.Module,
    images: torch.Tensor,
    target_classes: List[int],
    image_size: int = 224,
) -> np.ndarray:
    """Compute class-discriminative Transformer attribution (Chefer et al., CVPR 2021)."""
    attentions: List[torch.Tensor] = []
    attn_grads: List[torch.Tensor] = []
    hooks = []
    prev_fused = []

    for blk in getattr(model, "blocks", []):
        attn_mod = getattr(blk, "attn", None)
        if attn_mod is None:
            continue
        if hasattr(attn_mod, "fused_attn"):
            prev_fused.append((attn_mod, attn_mod.fused_attn))
            attn_mod.fused_attn = False

        def _fwd_hook(_mod, _inp, out):
            attentions.append(out)
            out.retain_grad()

        if hasattr(attn_mod, "attn_drop"):
            hooks.append(attn_mod.attn_drop.register_forward_hook(_fwd_hook))

    try:
        model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            logits = model(images)
            idx = torch.arange(images.shape[0], device=images.device)
            targets = torch.tensor(target_classes, dtype=torch.long, device=images.device)
            loss = logits[idx, targets].sum()
            loss.backward()
        for a in attentions:
            g = a.grad if a.grad is not None else torch.zeros_like(a)
            attn_grads.append(g.detach().cpu())
    finally:
        for h in hooks:
            h.remove()
        for attn_mod, old_val in prev_fused:
            attn_mod.fused_attn = old_val
        model.zero_grad(set_to_none=True)

    if not attentions:
        return np.zeros((images.shape[0], image_size, image_size), dtype=np.float32)

    b = images.shape[0]
    n_tokens = attentions[0].shape[-1]
    R = torch.eye(n_tokens).unsqueeze(0).repeat(b, 1, 1)

    for attn_t, grad_t in zip(attentions, attn_grads):
        attn_cpu = attn_t.detach().cpu()
        # Positive gradient-weighted attention averaged across heads
        cam = (grad_t * attn_cpu).clamp(min=0.0).mean(dim=1)  # (B, N, N)
        R = R + torch.bmm(cam, R)

    mask = R[:, 0, 1:]
    grid_size = int(np.sqrt(mask.shape[1]))
    maps = mask.reshape(b, grid_size, grid_size).numpy()
    return np.stack([normalize_saliency_map(m, image_size=image_size) for m in maps], axis=0)


def generate_attribution_maps(
    model: nn.Module,
    model_cfg: Dict[str, Any],
    images: torch.Tensor,
    target_classes: List[int],
    method: str,
    image_size: int = 224,
    target_layer_override: Optional[str] = None,
) -> np.ndarray:
    """Generate normalized [0, 1] attribution maps of shape (B, H, W)."""
    model.eval()
    arch_family = model_cfg.get("arch_family", "cnn")
    n_images = images.shape[0]
    if n_images == 0:
        return np.zeros((0, image_size, image_size), dtype=np.float32)

    # ScoreCAM allocates (B, C, 3, H, W) internally; process 1 image at a time to avoid OOM.
    chunk_size = 1 if method == "scorecam" else (8 if method == "chefer" else 16)
    if n_images > chunk_size:
        chunks = [
            generate_attribution_maps(
                model,
                model_cfg,
                images[start : start + chunk_size],
                target_classes[start : start + chunk_size],
                method=method,
                image_size=image_size,
                target_layer_override=target_layer_override,
            )
            for start in range(0, n_images, chunk_size)
        ]
        return np.concatenate(chunks, axis=0)

    if method == "rollout":
        return compute_attention_rollout(model, images, image_size=image_size)

    if method == "chefer":
        return compute_chefer_vit_attribution(model, images, target_classes, image_size=image_size)

    layer_path = target_layer_override if target_layer_override else model_cfg["target_layer"]
    target_layer = resolve_module_path(model, layer_path)
    targets = [ClassifierOutputTarget(int(c)) for c in target_classes]
    reshape_tf = vit_reshape_transform if arch_family == "vit" else None

    if method == "gradcampp":
        cam_cls = GradCAMPlusPlus
    elif method == "scorecam":
        cam_cls = ScoreCAM
    elif method == "gradcam":
        cam_cls = GradCAM
    elif method == "layercam":
        cam_cls = LayerCAM
    else:
        raise ValueError(f"Unknown attribution method: {method}")

    with cam_cls(model=model, target_layers=[target_layer], reshape_transform=reshape_tf) as cam:
        if method == "scorecam":
            cam.batch_size = min(32, images.shape[0] * 8)
        grayscale_cam = cam(input_tensor=images, targets=targets)

    return np.stack(
        [normalize_saliency_map(m, image_size=image_size) for m in grayscale_cam], axis=0
    )
