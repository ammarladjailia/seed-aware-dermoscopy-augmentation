"""Class-balanced sampler utilities."""

import numpy as np
import torch
from torch.utils.data import WeightedRandomSampler


def build_weighted_sampler(
    labels: np.ndarray,
    num_classes: int,
    seed: int,
) -> WeightedRandomSampler:
    """Build a WeightedRandomSampler with weights inversely proportional to class frequency."""
    counts = np.bincount(labels, minlength=num_classes).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    class_weights = 1.0 / counts
    sample_weights = torch.tensor(class_weights[labels], dtype=torch.double)
    generator = torch.Generator()
    generator.manual_seed(seed)
    return WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(labels),
        replacement=True,
        generator=generator,
    )
