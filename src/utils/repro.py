"""Reproducibility helpers and environment metadata logging."""

import importlib.metadata
import os
import random
import subprocess
from typing import Any, Dict

import numpy as np
import torch


def set_seed(seed: int, deterministic: bool = True, cudnn_benchmark: bool = False) -> None:
    """Fix Python, NumPy, and PyTorch random seeds."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = cudnn_benchmark


def get_git_commit() -> str:
    """Return the current git commit hash or 'unknown'."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
        return out
    except Exception:
        return "unknown"


def get_env_metadata() -> Dict[str, Any]:
    """Collect key package versions and GPU device metadata."""
    packages = [
        "torch",
        "torchvision",
        "timm",
        "grad-cam",
        "scikit-learn",
        "pandas",
        "numpy",
        "scipy",
        "albumentations",
        "PyYAML",
        "matplotlib",
    ]
    versions: Dict[str, str] = {}
    for pkg in packages:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = "not_installed"

    gpu_name = (
        torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    )
    return {
        "git_commit": get_git_commit(),
        "gpu": gpu_name,
        "cuda_available": torch.cuda.is_available(),
        "packages": versions,
    }
