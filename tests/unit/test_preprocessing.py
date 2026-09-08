"""
Unit Tests for Fundus Preprocessing Pipeline
============================================
Tests Fundus circular cropping, green channel isolation, CLAHE contrast enhancement,
and 7-stage single image processing.
"""

from pathlib import Path
import cv2
import numpy as np
import pytest

from src.preprocessing.fundus.fundus_pipeline import FundusPreprocessor


def test_fundus_preprocessor_single_image(synthetic_fundus_image, tmp_path):
    """Test Fundus circular ROI crop, green channel, CLAHE and intermediate stage outputs for a single image."""
    img_path = tmp_path / "OD_test1.jpg"
    cv2.imwrite(str(img_path), synthetic_fundus_image)

    preprocessor = FundusPreprocessor({
        "crop": {"enabled": True, "threshold": 10, "target_size": [512, 512]},
        "color": {"isolate_green_channel": True},
        "enhancement": {"clip_limit": 2.0, "tile_grid_size": [8, 8]}
    })

    out_path = tmp_path / "OD_processed.png"
    result_path = preprocessor.process_file(img_path, out_path)

    assert result_path.exists()

    enhanced, stats = preprocessor.process_single_image(img_path, "OD")
    assert isinstance(enhanced, np.ndarray)
    assert enhanced.shape == (512, 512)
    assert stats["view_type"] == "OD"
    assert stats["sharpness"] > 0
