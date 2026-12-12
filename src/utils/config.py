"""YAML configuration loading and saving utilities."""

from pathlib import Path
from typing import Any, Dict
import yaml


def load_yaml(path: str | Path) -> Dict[str, Any]:
    """Load a YAML file and return a dictionary."""
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data if data is not None else {}


def save_yaml(data: Dict[str, Any], path: str | Path) -> None:
    """Save a dictionary to a YAML file."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False, allow_unicode=True)


def load_run_configs(
    model_name: str,
    aug_name: str,
    configs_dir: str | Path = "configs",
) -> Dict[str, Any]:
    """Load and assemble data, train, model, and aug YAML configurations."""
    cfg_root = Path(configs_dir)
    return {
        "data": load_yaml(cfg_root / "data.yaml"),
        "train": load_yaml(cfg_root / "train.yaml"),
        "model": load_yaml(cfg_root / "models" / f"{model_name}.yaml"),
        "aug": load_yaml(cfg_root / "aug" / f"{aug_name}.yaml"),
    }
