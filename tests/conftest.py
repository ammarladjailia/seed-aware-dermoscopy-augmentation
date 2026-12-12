"""Shared test markers.

Tests that read the raw datasets are skipped when the images are not present (for example in a
fresh clone); see data/README.md for the expected layout.
"""
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

requires_ham = pytest.mark.skipif(
    not (ROOT / "data" / "raw" / "HAM10000_metadata.csv").exists(),
    reason="HAM10000 raw data not found under data/raw/",
)
requires_isic = pytest.mark.skipif(
    not (ROOT / "data" / "raw" / "isic2019" / "ISIC_2019_Training_GroundTruth.csv").exists(),
    reason="ISIC 2019 raw data not found under data/raw/isic2019/",
)
