"""Model factory using timm backbones."""

from typing import Any, Dict
import timm
import torch
import torch.nn as nn


def build_model(model_cfg: Dict[str, Any], pretrained_override: bool | None = None) -> nn.Module:
    """Instantiate a timm classification model from configuration."""
    pretrained = (
        bool(model_cfg.get("pretrained", True))
        if pretrained_override is None
        else pretrained_override
    )
    model = timm.create_model(
        model_cfg["timm_name"],
        pretrained=pretrained,
        num_classes=int(model_cfg["num_classes"]),
    )
    return model


def load_checkpoint_weights(
    model: nn.Module,
    checkpoint_path: str,
    device: torch.device,
) -> nn.Module:
    """Load model state dict from a saved training checkpoint."""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state_dict = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state_dict)
    return model
