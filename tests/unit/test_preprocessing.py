"""
Unit Tests for Preprocessing Pipelines (Module 3A, 3B, 3C)
==========================================================
Tests Fundus circular cropping, green channel isolation, CLAHE.
"""

from pathlib import Path
import numpy as np
import pytest

from src.preprocessing.fundus.fundus_pipeline import FundusPreprocessor

def test_fundus_preprocessor_multi_image(synthetic_fundus_image, tmp_path):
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
