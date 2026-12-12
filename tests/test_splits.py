"""Mandatory Milestone 1 tests: split integrity, zero leakage, and sample loading."""

from pathlib import Path
import pandas as pd
import pytest

from tests.conftest import requires_ham
from src.data.dataset import HAM10000Dataset
from src.data.preprocessing import build_transforms
from src.data.splits import create_stratified_group_splits, validate_splits
from src.utils.config import load_yaml


def test_no_lesion_leakage_and_class_proportions() -> None:
    """Verify zero lesion_id leakage across splits and class ratios within tolerance."""
    data_cfg = load_yaml("configs/data.yaml")
    split_cfg = data_cfg["split"]
    split_csv = Path(split_cfg["csv_path"])

    if split_csv.exists():
        df = pd.read_csv(split_csv)
    else:
        df = create_stratified_group_splits(data_cfg["ham10000"]["metadata_csv"], split_cfg)

    summary = validate_splits(df, split_cfg)
    assert summary["total_images"] == 10015

    train_l = set(df.loc[df["split"] == "train", "lesion_id"])
    val_l = set(df.loc[df["split"] == "val", "lesion_id"])
    test_l = set(df.loc[df["split"] == "test", "lesion_id"])
    assert len(train_l & val_l) == 0
    assert len(train_l & test_l) == 0
    assert len(val_l & test_l) == 0


@requires_ham
def test_dataset_sample_loading() -> None:
    """Verify single sample tensor shapes, one-hot target sum, and mask presence."""
    data_cfg = load_yaml("configs/data.yaml")
    aug_cfg = load_yaml("configs/aug/none.yaml")
    split_csv = Path(data_cfg["split"]["csv_path"])
    assert split_csv.exists(), "Run scripts/make_splits.py before running this test."

    df = pd.read_csv(split_csv).head(10)
    tf = build_transforms(aug_cfg, data_cfg, is_train=False)
    ds = HAM10000Dataset(df, data_cfg, transform=tf, return_mask=True)
    sample = ds[0]

    assert sample["image"].shape == (3, 224, 224)
    assert sample["mask"].shape == (224, 224)
    assert sample["target"].shape == (7,)
    assert pytest.approx(float(sample["target"].sum()), abs=1e-6) == 1.0
    assert sample["has_mask"] is True
