"""
Unit Tests: Fundus FFT -> Radial Frequency Bands -> Fold-Scoped Healthy EMD
=============================================================================
Validates:
1. 2D FFT -> normalized log-magnitude spectrum -> radial band decomposition (Low, Mid, High).
2. Earth Mover's Distance (1-Wasserstein) against a multi-sample healthy reference pool.
3. The healthy reference pool must be built from an explicit, caller-supplied set of
   patients only (fold-scoped) -- it must reject an empty pool rather than fabricate one.
4. Per-view, per-patient feature extraction yields exactly [view_low, view_mid, view_high].
5. Patient-level aggregation preserves all 4 views separately as a fixed 12-D vector,
   in [OD_low..OD_high, OS_low..OS_high, DG_low..DG_high, SG_low..SG_high] order.
6. No NaN/Inf values anywhere in the pipeline.
"""

from pathlib import Path

import cv2
import numpy as np
import pytest

from src.core.exceptions import FeatureExtractionError
from src.feature_extraction.fundus import FundusFftEmdExtractor, FundusHealthyReferenceManager
from src.feature_extraction.fundus.feature_vector import feature_names
from src.feature_extraction.fundus.frequency_partition import compute_band_histograms_from_image

BANDS_CONFIG = [
    {"name": "low", "r_min": 0.00, "r_max": 0.15, "bins": 8},
    {"name": "mid", "r_min": 0.15, "r_max": 0.50, "bins": 10},
    {"name": "high", "r_min": 0.50, "r_max": 1.00, "bins": 10},
]
VIEWS = ["OD", "OS", "DG", "SG"]


def _write_synthetic_view(directory: Path, seed: int) -> Path:
    rng = np.random.default_rng(seed)
    directory.mkdir(parents=True, exist_ok=True)
    image = rng.integers(10, 240, (64, 64), dtype=np.uint8)
    path = directory / "img.png"
    cv2.imwrite(str(path), image)
    return path


def _make_patient_view_paths(tmp_path: Path, patient_id: str, seed: int) -> dict:
    patient_dir = tmp_path / patient_id
    return {view: str(_write_synthetic_view(patient_dir / view, seed + i)) for i, view in enumerate(VIEWS)}


def _make_reference(tmp_path: Path, n_healthy: int = 3) -> FundusHealthyReferenceManager:
    healthy_paths = {
        f"SRM{100 + i}": _make_patient_view_paths(tmp_path, f"SRM{100 + i}", seed=100 + i)
        for i in range(n_healthy)
    }
    return FundusHealthyReferenceManager(healthy_paths, BANDS_CONFIG, views=VIEWS)


def test_band_decomposition_produces_valid_pmfs():
    """Verifies that FFT -> normalization -> radial partition yields valid per-band PMFs."""
    dummy_img = np.random.randint(10, 240, (64, 64), dtype=np.uint8).astype(np.float64)

    band_hists = compute_band_histograms_from_image(dummy_img, BANDS_CONFIG)

    assert set(band_hists.keys()) == {"low", "mid", "high"}
    for band_name, (coords, weights) in band_hists.items():
        assert len(coords) == len(weights)
        assert np.isclose(np.sum(weights), 1.0, atol=1e-6), f"Band {band_name} weights do not sum to 1"
        assert not np.isnan(weights).any()
        assert not np.isinf(weights).any()


def test_healthy_reference_rejects_empty_pool():
    """The reference manager must fail loudly on an empty pool, never fabricate a baseline."""
    with pytest.raises(FeatureExtractionError):
        FundusHealthyReferenceManager({}, BANDS_CONFIG, views=VIEWS)


def test_healthy_reference_rejects_missing_view_image(tmp_path: Path):
    """A healthy reference patient missing a required view must fail loudly."""
    incomplete_paths = {"SRM100": {"OD": str(tmp_path / "does_not_exist.png")}}
    with pytest.raises(FeatureExtractionError):
        FundusHealthyReferenceManager(incomplete_paths, BANDS_CONFIG, views=VIEWS)


def test_extractor_single_view_feature_names_and_values(tmp_path: Path):
    """Verifies that extract() returns exactly 3 EMD features named '{view}_{band}'."""
    reference = _make_reference(tmp_path)
    extractor = FundusFftEmdExtractor(reference)

    patient_paths = _make_patient_view_paths(tmp_path, "SRM200", seed=200)
    values, names = extractor.extract((patient_paths["OD"], "OD"))

    assert isinstance(values, np.ndarray)
    assert values.shape == (3,)
    assert names == ["OD_low", "OD_mid", "OD_high"]
    assert not np.isnan(values).any()
    assert not np.isinf(values).any()
    assert (values >= 0.0).all()


def test_extractor_rejects_unknown_view(tmp_path: Path):
    reference = _make_reference(tmp_path)
    extractor = FundusFftEmdExtractor(reference)
    patient_paths = _make_patient_view_paths(tmp_path, "SRM201", seed=201)

    with pytest.raises(Exception):
        extractor.extract((patient_paths["OD"], "NOT_A_VIEW"))


def test_extractor_patient_vector_is_12d_and_correctly_ordered(tmp_path: Path):
    """Verifies the full patient feature vector is exactly 12-D, correctly named/ordered, and finite."""
    reference = _make_reference(tmp_path)
    extractor = FundusFftEmdExtractor(reference)

    patient_paths = _make_patient_view_paths(tmp_path, "SRM300", seed=300)
    vector, names = extractor.extract_patient(patient_paths)

    expected_names = feature_names(VIEWS, ["low", "mid", "high"])
    assert names == expected_names
    assert vector.shape == (12,)
    assert not np.isnan(vector).any()
    assert not np.isinf(vector).any()


def test_patient_vector_ordering_is_identical_across_patients(tmp_path: Path):
    """Feature ordering must be identical for every patient (required for tabular consistency)."""
    reference = _make_reference(tmp_path)
    extractor = FundusFftEmdExtractor(reference)

    _, names_a = extractor.extract_patient(_make_patient_view_paths(tmp_path, "SRM301", seed=301))
    _, names_b = extractor.extract_patient(_make_patient_view_paths(tmp_path, "SRM302", seed=302))

    assert names_a == names_b


def test_extractor_rejects_patient_missing_required_view(tmp_path: Path):
    reference = _make_reference(tmp_path)
    extractor = FundusFftEmdExtractor(reference)

    patient_paths = _make_patient_view_paths(tmp_path, "SRM303", seed=303)
    del patient_paths["SG"]

    with pytest.raises(FeatureExtractionError):
        extractor.extract_patient(patient_paths)


def test_no_leakage_between_healthy_reference_and_validation_patients(tmp_path: Path):
    """
    Simulates a fold split: healthy reference is built only from training-fold Normal
    patients, and validation patient IDs must never appear in the reference pool.
    """
    train_normal_ids = [f"SRM{i}" for i in range(10, 13)]
    val_ids = [f"SRM{i}" for i in range(50, 53)]

    healthy_paths = {pid: _make_patient_view_paths(tmp_path, pid, seed=hash(pid) % 1000) for pid in train_normal_ids}
    reference = FundusHealthyReferenceManager(healthy_paths, BANDS_CONFIG, views=VIEWS)

    assert set(reference.healthy_patient_ids) == set(train_normal_ids)
    assert set(reference.healthy_patient_ids).isdisjoint(set(val_ids))

    # Validation patients must still be extractable against the training-fold reference
    # without ever contributing to it.
    for val_id in val_ids:
        val_paths = _make_patient_view_paths(tmp_path, val_id, seed=hash(val_id) % 1000)
        extractor = FundusFftEmdExtractor(reference)
        vector, _ = extractor.extract_patient(val_paths)
        assert vector.shape == (12,)
        assert not np.isnan(vector).any()

    assert set(reference.healthy_patient_ids).isdisjoint(set(val_ids))
