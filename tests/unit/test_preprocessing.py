"""
Unit Tests for Preprocessing Pipelines (Module 3A, 3B, 3C)
==========================================================
Tests Fundus circular cropping, green channel isolation, CLAHE,
and Echo ultrasound sector cone masking and frame normalization.
Tests Fundus multi-image processing, green channel isolation, CLAHE,
and Echo ultrasound sector cone masking and multi-cine normalization.
"""

from pathlib import Path
import numpy as np
import pytest

from cvd_framework.preprocessing.fundus.fundus_pipeline import FundusPreprocessor
from cvd_framework.preprocessing.echo.echo_pipeline import EchoPreprocessor


def test_fundus_preprocessor_multi_image(synthetic_fundus_image, tmp_path):
    """Test Fundus circular ROI crop, green channel, CLAHE and intermediate stage outputs for multiple images."""
    import cv2
    img1 = tmp_path / "OD_test1.jpg"
    img2 = tmp_path / "OS_test2.jpg"
    cv2.imwrite(str(img1), synthetic_fundus_image)
    cv2.imwrite(str(img2), synthetic_fundus_image)

    preprocessor = FundusPreprocessor({
        "crop": {"enabled": True, "threshold": 10, "target_size": [512, 512]},
        "color": {"isolate_green_channel": True},
        "enhancement": {"clip_limit": 2.0, "tile_grid_size": [8, 8]}
    })

    out_dir = tmp_path / "fundus_out"
    results = preprocessor.process_patient_images("TEST_PT", [img1, img2], out_dir)

    assert len(results) == 2
    assert results[0]["eye_laterality"] == "OD_Right"
    assert results[1]["eye_laterality"] == "OS_Left"

    p_dir = out_dir / "TEST_PT"
    assert (p_dir / "original" / "OD_test1.png").exists()
    assert (p_dir / "roi" / "OD_test1.png").exists()
    assert (p_dir / "green" / "OD_test1.png").exists()
    assert (p_dir / "clahe" / "OD_test1.png").exists()
    assert (p_dir / "final" / "OD_test1.png").exists()
    assert (p_dir / "metadata.json").exists()


def test_echo_sector_mask(synthetic_echo_cine):
    """Test Echo sector cone detection on temporal cine loop."""
    preprocessor = EchoPreprocessor({
        "normalization": {"target_size": [256, 256], "denoise_filter": "none"},
        "masking": {"sector_cone_only": True}
    })

    mask, bbox = preprocessor.compute_sector_mask(synthetic_echo_cine)
    assert mask.shape == (256, 256)
    assert len(bbox) == 4

