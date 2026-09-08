"""
Unit Tests: Fundus FFT -> Frequency Bands -> Multi-Healthy EMD
==============================================================
Validates:
1. 2D FFT and radial frequency band decomposition (Low, Mid, High).
2. Earth Mover's Distance (EMD / 1-Wasserstein) against multiple healthy references.
3. Dynamic addition of healthy reference samples to reference pool.
4. Patient-level aggregation across multiple eye views (OD/OS).
5. Output vector contains strictly [EMD_low, EMD_mid, EMD_high] and zero handcrafted features.
"""

from pathlib import Path
import cv2
import numpy as np
import pytest

from src.feature_extraction.fundus import FundusFftEmdExtractor, FundusHealthyReferenceManager


def test_fundus_band_decomposition():
    """Verifies that 2D FFT decomposes into the configured frequency bands."""
    ref_mgr = FundusHealthyReferenceManager()
    dummy_img = np.random.randint(10, 240, (256, 256), dtype=np.uint8)

    dists = ref_mgr.compute_band_distributions(dummy_img)

    assert "low" in dists
    assert "mid" in dists
    assert "high" in dists

    for band_name, (coords, weights) in dists.items():
        assert len(coords) == len(weights)
        assert np.isclose(np.sum(weights), 1.0, atol=1e-5), f"Band {band_name} weights do not sum to 1"
        assert not np.isnan(weights).any()


def test_fundus_multi_healthy_reference_emd():
    """Verifies that EMD is evaluated against multiple healthy reference samples."""
    ref_mgr = FundusHealthyReferenceManager()

    # Add 3 distinct synthetic healthy reference samples
    ref_mgr.add_reference_sample(np.full((256, 256), 120, dtype=np.uint8))
    ref_mgr.add_reference_sample(np.random.randint(50, 150, (256, 256), dtype=np.uint8))
    ref_mgr.add_reference_sample(np.random.randint(80, 200, (256, 256), dtype=np.uint8))

    patient_img = np.random.randint(20, 100, (256, 256), dtype=np.uint8)
    patient_dists = ref_mgr.compute_band_distributions(patient_img)

    emd_dict = ref_mgr.compute_emd(patient_dists)

    assert "emd_low" in emd_dict
    assert "emd_mid" in emd_dict
    assert "emd_high" in emd_dict

    for k, val in emd_dict.items():
        assert val >= 0.0, f"{k} was negative"
        assert not np.isnan(val), f"{k} is NaN"


def test_fundus_extractor_feature_vector():
    """Verifies that FundusFftEmdExtractor outputs exactly 3 EMD features."""
    extractor = FundusFftEmdExtractor()
    dummy_img = np.random.randint(20, 220, (256, 256), dtype=np.uint8)

    features, names = extractor.extract(dummy_img)

    assert isinstance(features, np.ndarray)
    assert features.shape == (3,)
    assert names == ["fundus_emd_low", "fundus_emd_mid", "fundus_emd_high"]
    assert not np.isnan(features).any()
    assert not np.isinf(features).any()


def test_fundus_patient_aggregation(tmp_path: Path):
    """Verifies patient-level aggregation across multiple images (OD and OS)."""
    extractor = FundusFftEmdExtractor()

    patient_dir = tmp_path / "SRM999"
    final_dir = patient_dir / "final"
    final_dir.mkdir(parents=True, exist_ok=True)

    # Create OD and OS fundus images
    cv2.imwrite(str(final_dir / "OD0001.png"), np.random.randint(40, 200, (256, 256), dtype=np.uint8))
    cv2.imwrite(str(final_dir / "OS0001.png"), np.random.randint(50, 210, (256, 256), dtype=np.uint8))

    patient_vec, names = extractor.extract_patient_features(patient_dir)

    assert patient_vec.shape == (3,)
    assert names == ["fundus_emd_low", "fundus_emd_mid", "fundus_emd_high"]
    assert not np.isnan(patient_vec).any()

