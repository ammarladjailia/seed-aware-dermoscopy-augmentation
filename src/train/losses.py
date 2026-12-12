"""Soft-target cross-entropy loss compatible with MixUp/CutMix and class weights."""

from typing import Optional
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_class_weights(labels: np.ndarray, num_classes: int) -> torch.Tensor:
    """Compute inverse-frequency normalized class weights."""
    counts = np.bincount(labels, minlength=num_classes).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    weights = len(labels) / (num_classes * counts)
    return torch.tensor(weights, dtype=torch.float32)


class SoftTargetCrossEntropy(nn.Module):
    """Cross-entropy loss supporting soft probability targets and optional class weights."""

    def __init__(self, class_weights: Optional[torch.Tensor] = None) -> None:
        super().__init__()
        if class_weights is not None:
            self.register_buffer("class_weights", class_weights.float())
        else:
            self.class_weights = None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        log_probs = F.log_softmax(logits, dim=-1)
        if self.class_weights is not None:
            weights = self.class_weights.to(device=logits.device, dtype=logits.dtype)
            sample_losses = -(targets * log_probs * weights.unsqueeze(0)).sum(dim=-1)
        else:
            sample_losses = -(targets * log_probs).sum(dim=-1)
        return sample_losses.mean()
