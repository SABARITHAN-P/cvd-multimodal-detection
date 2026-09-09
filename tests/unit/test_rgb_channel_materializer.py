"""
Unit Tests: RGB Channel Materializer & RGB Feature Extraction (Phase 1 RGB Investigation)
============================================================================================
Validates the RGB ablation's additive, non-destructive design: it reuses (never
modifies) FundusPreprocessor.crop_retinal_fov and produces exactly 12 named
pseudo-views (4 views x R/G/B) that the existing, unmodified
FundusHealthyReferenceManager / FundusFftEmdExtractor can consume unchanged.
"""

from pathlib import Path

import cv2
import numpy as np
import pytest

from src.core.exceptions import FeatureExtractionError
from src.feature_extraction.fundus.fundus_fft_emd_extractor import FundusFftEmdExtractor
from src.feature_extraction.fundus.fundus_healthy_reference import FundusHealthyReferenceManager
from src.feature_extraction.fundus.rgb_channel_materializer import (
    CHANNELS,
    REQUIRED_VIEWS,
    materialize_patient_rgb_channels,
    pseudo_view_name,
    rgb_pseudo_views,
)

BANDS_CONFIG = [
    {"name": "low", "r_min": 0.00, "r_max": 0.15, "bins": 8},
    {"name": "mid", "r_min": 0.15, "r_max": 0.50, "bins": 10},
    {"name": "high", "r_min": 0.50, "r_max": 1.00, "bins": 10},
]


def _write_synthetic_original(original_dir: Path, seed: int):
    rng = np.random.default_rng(seed)
    original_dir.mkdir(parents=True, exist_ok=True)
    for view in REQUIRED_VIEWS:
        image = rng.integers(20, 235, (256, 256, 3), dtype=np.uint8)
        cv2.imwrite(str(original_dir / f"{view}.png"), image)


def test_rgb_pseudo_views_naming_and_count():
    views = rgb_pseudo_views()
    assert len(views) == 12
    assert views[:3] == ["OD_R", "OD_G", "OD_B"]
    assert pseudo_view_name("SG", "B") == "SG_B"


def test_materialize_patient_rgb_channels_produces_12_grayscale_pngs(tmp_path: Path):
    original_dir = tmp_path / "SRM900" / "original"
    _write_synthetic_original(original_dir, seed=1)

    paths = materialize_patient_rgb_channels(original_dir, tmp_path / "rgb_out")

    assert set(paths.keys()) == set(rgb_pseudo_views())
    for view, path in paths.items():
        assert path.exists()
        img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        assert img.ndim == 2  # single channel
        assert img.shape == (512, 512)
        assert img.dtype == np.uint8


def test_materialize_patient_rgb_channels_raises_on_missing_view(tmp_path: Path):
    original_dir = tmp_path / "SRM901" / "original"
    original_dir.mkdir(parents=True, exist_ok=True)
    # Only write 3 of 4 required views
    for view in REQUIRED_VIEWS[:3]:
        cv2.imwrite(str(original_dir / f"{view}.png"), np.zeros((100, 100, 3), dtype=np.uint8))

    with pytest.raises(FeatureExtractionError):
        materialize_patient_rgb_channels(original_dir, tmp_path / "rgb_out")


def test_rgb_pseudo_views_are_consumable_by_existing_healthy_reference_and_extractor(tmp_path: Path):
    """
    The core design claim under test: FundusHealthyReferenceManager and
    FundusFftEmdExtractor (both unmodified) must work unchanged when given
    12 RGB pseudo-views instead of 4 single-channel views, producing a 36-D
    patient vector.
    """
    views = rgb_pseudo_views()

    def make_patient_paths(seed: int):
        original_dir = tmp_path / f"orig_{seed}"
        _write_synthetic_original(original_dir, seed=seed)
        return materialize_patient_rgb_channels(original_dir, tmp_path / f"rgb_{seed}")

    healthy_paths = {f"SRM{100+i}": make_patient_paths(seed=100 + i) for i in range(3)}
    reference = FundusHealthyReferenceManager(healthy_paths, BANDS_CONFIG, views=views)
    assert reference.views == views

    extractor = FundusFftEmdExtractor(reference)
    patient_paths = make_patient_paths(seed=200)
    vector, names = extractor.extract_patient(patient_paths)

    assert vector.shape == (36,)
    assert len(names) == 36
    assert names[0] == "OD_R_low" and names[-1] == "SG_B_high"
    assert not np.isnan(vector).any()
    assert not np.isinf(vector).any()
