"""Sanity checks (Adebayo et al.): cascading and independent weight randomization with Spearman, SSIM, and HOG."""

import copy
from typing import Any, Dict, List
import numpy as np
import torch
import torch.nn as nn
from skimage.feature import hog
from skimage.metrics import structural_similarity as ssim

from src.explain.attribution import generate_attribution_maps
from src.explain.robustness import compute_spearman_map_corr


def compute_ssim_map(map_a: np.ndarray, map_b: np.ndarray) -> float:
    """Compute SSIM between two [0, 1] 2D saliency maps."""
    a = map_a.astype(np.float32)
    b = map_b.astype(np.float32)
    if np.std(a) < 1e-8 and np.std(b) < 1e-8:
        return 1.0
    return float(ssim(a, b, data_range=1.0))


def compute_hog_cosine_sim(map_a: np.ndarray, map_b: np.ndarray) -> float:
    """Compute cosine similarity between HOG descriptors of two 2D saliency maps."""
    a = map_a.astype(np.float32)
    b = map_b.astype(np.float32)
    if np.std(a) < 1e-8 or np.std(b) < 1e-8:
        return 0.0
    ha = hog(a, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2), feature_vector=True)
    hb = hog(b, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2), feature_vector=True)
    na = float(np.linalg.norm(ha))
    nb = float(np.linalg.norm(hb))
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(ha, hb) / (na * nb))


def _randomize_module_params(mod: nn.Module, rngs: Dict[torch.device, torch.Generator], seed: int, randomize_bn: bool) -> None:
    if isinstance(mod, (nn.Linear, nn.Conv2d)):
        if hasattr(mod, "weight") and mod.weight is not None:
            w_dev = mod.weight.device
            if w_dev not in rngs:
                rngs[w_dev] = torch.Generator(device=w_dev).manual_seed(seed)
            nn.init.normal_(mod.weight, mean=0.0, std=0.02, generator=rngs[w_dev])
        if hasattr(mod, "bias") and mod.bias is not None:
            nn.init.zeros_(mod.bias)
    elif randomize_bn and isinstance(mod, (nn.BatchNorm2d, nn.LayerNorm)):
        if hasattr(mod, "weight") and mod.weight is not None:
            nn.init.ones_(mod.weight)
        if hasattr(mod, "bias") and mod.bias is not None:
            nn.init.zeros_(mod.bias)
        if hasattr(mod, "running_mean") and mod.running_mean is not None:
            mod.running_mean.zero_()
        if hasattr(mod, "running_var") and mod.running_var is not None:
            mod.running_var.fill_(1.0)


def run_cascading_sanity_check(
    model: nn.Module,
    model_cfg: Dict[str, Any],
    images: torch.Tensor,
    target_classes: List[int],
    method: str,
    fractions: List[float],
    device: torch.device,
    image_size: int = 224,
    seed: int = 0,
    randomize_bn: bool = False,
    return_all_metrics: bool = False,
) -> Dict[str, Any]:
    """Randomize increasing fractions of layers from head->input and record saliency correlation."""
    base_maps = generate_attribution_maps(
        model, model_cfg, images.to(device), target_classes, method=method, image_size=image_size
    )

    target_types = (nn.Linear, nn.Conv2d, nn.BatchNorm2d, nn.LayerNorm) if randomize_bn else (nn.Linear, nn.Conv2d)
    param_modules = [m for m in model.modules() if isinstance(m, target_types)]
    n_modules = len(param_modules)
    rngs: Dict[torch.device, torch.Generator] = {}

    results: Dict[str, Any] = {}
    for frac in fractions:
        if frac <= 0.0:
            if return_all_metrics:
                results[f"frac_{frac:.2f}"] = {"spearman": 1.0, "ssim": 1.0, "hog": 1.0}
            else:
                results[f"frac_{frac:.2f}"] = 1.0
            continue

        rand_model = copy.deepcopy(model).to(device)
        rand_modules = [m for m in rand_model.modules() if isinstance(m, target_types)]
        k = max(1, int(round(frac * n_modules)))
        for mod in rand_modules[-k:]:
            _randomize_module_params(mod, rngs, seed, randomize_bn)

        rand_maps = generate_attribution_maps(
            rand_model, model_cfg, images.to(device), target_classes, method=method, image_size=image_size
        )
        corrs = [compute_spearman_map_corr(base_maps[i], rand_maps[i]) for i in range(len(base_maps))]
        if return_all_metrics:
            ssims = [compute_ssim_map(base_maps[i], rand_maps[i]) for i in range(len(base_maps))]
            hogs = [compute_hog_cosine_sim(base_maps[i], rand_maps[i]) for i in range(len(base_maps))]
            results[f"frac_{frac:.2f}"] = {
                "spearman": float(np.mean(corrs)),
                "ssim": float(np.mean(ssims)),
                "hog": float(np.mean(hogs)),
            }
        else:
            results[f"frac_{frac:.2f}"] = float(np.mean(corrs))
        del rand_model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return results


def run_independent_sanity_check(
    model: nn.Module,
    model_cfg: Dict[str, Any],
    images: torch.Tensor,
    target_classes: List[int],
    method: str,
    device: torch.device,
    image_size: int = 224,
    seed: int = 0,
    n_bands: int = 4,
    randomize_bn: bool = False,
) -> Dict[str, Dict[str, float]]:
    """Independent (non-cascading) randomization of layer depth quartiles from head to input."""
    base_maps = generate_attribution_maps(
        model, model_cfg, images.to(device), target_classes, method=method, image_size=image_size
    )
    target_types = (nn.Linear, nn.Conv2d, nn.BatchNorm2d, nn.LayerNorm) if randomize_bn else (nn.Linear, nn.Conv2d)
    n_modules = sum(1 for m in model.modules() if isinstance(m, target_types))
    rngs: Dict[torch.device, torch.Generator] = {}

    results: Dict[str, Dict[str, float]] = {}
    edges = np.linspace(0, n_modules, n_bands + 1, dtype=int)
    for b in range(n_bands):
        # Band 0 = closest to head (last modules), Band n_bands-1 = closest to input
        start_from_end = edges[b]
        end_from_end = edges[b + 1]
        lo = n_modules - end_from_end
        hi = n_modules - start_from_end

        rand_model = copy.deepcopy(model).to(device)
        rand_modules = [m for m in rand_model.modules() if isinstance(m, target_types)]
        for mod in rand_modules[lo:hi]:
            _randomize_module_params(mod, rngs, seed + b, randomize_bn)

        rand_maps = generate_attribution_maps(
            rand_model, model_cfg, images.to(device), target_classes, method=method, image_size=image_size
        )
        corrs = [compute_spearman_map_corr(base_maps[i], rand_maps[i]) for i in range(len(base_maps))]
        ssims = [compute_ssim_map(base_maps[i], rand_maps[i]) for i in range(len(base_maps))]
        hogs = [compute_hog_cosine_sim(base_maps[i], rand_maps[i]) for i in range(len(base_maps))]
        results[f"band_{b+1}_head_to_input"] = {
            "spearman": float(np.mean(corrs)),
            "ssim": float(np.mean(ssims)),
            "hog": float(np.mean(hogs)),
        }
        del rand_model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return results
