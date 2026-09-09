"""
Unit Tests: Hybrid Feature Pipeline (24-D)
=============================================
Validates the hybrid representation's design claims: OD/OS get independent
R/G/B pseudo-views (reusing rgb_channel_materializer.py restricted to
views=["OD","OS"]), DG/SG keep the frozen single-channel manifest paths
untouched, and the existing (unmodified) FundusHealthyReferenceManager /
FundusFftEmdExtractor produce a correctly-ordered 24-D vector when fed the
8 hybrid pseudo-views. Also re-verifies leakage safety for this new fold loop.
"""

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

from src.core.exceptions import FeatureExtractionError
from src.feature_extraction.fundus.feature_vector import feature_names
from src.feature_extraction.fundus.fundus_feature_pipeline_hybrid import (
    HYBRID_VIEWS,
    build_hybrid_view_paths,
    run_cv_feature_extraction_hybrid,
)

REQUIRED_RAW_VIEWS = ["OD", "OS", "DG", "SG"]


def _write_patient_originals_and_final(base_dir: Path, patient_id: str, seed: int) -> dict:
    """Mimics the frozen preprocessing pipeline's on-disk layout for one patient."""
    rng = np.random.default_rng(seed)
    patient_dir = base_dir / patient_id
    original_dir = patient_dir / "original"
    final_dir = patient_dir / "final"
    original_dir.mkdir(parents=True, exist_ok=True)
    final_dir.mkdir(parents=True, exist_ok=True)

    for view in REQUIRED_RAW_VIEWS:
        color_img = rng.integers(20, 235, (256, 256, 3), dtype=np.uint8)
        cv2.imwrite(str(original_dir / f"{view}.png"), color_img)
        # DG/SG's frozen "final" single-channel output (what the manifest points to)
        gray_img = rng.integers(20, 235, (512, 512), dtype=np.uint8)
        cv2.imwrite(str(final_dir / f"{view}.png"), gray_img)

    return {
        "patient_id": patient_id,
        "status": "VALID",
        "dg_path": str(final_dir / "DG.png"),
        "sg_path": str(final_dir / "SG.png"),
        "output_dir": str(patient_dir),
    }


def test_hybrid_views_are_exactly_eight_in_fixed_order():
    assert HYBRID_VIEWS == ["OD_R", "OD_G", "OD_B", "OS_R", "OS_G", "OS_B", "DG", "SG"]


def test_build_hybrid_view_paths_materializes_only_od_os(tmp_path: Path):
    rows = [_write_patient_originals_and_final(tmp_path / "raw", f"SRM{i}", seed=i) for i in range(3)]
    manifest_df = pd.DataFrame(rows)

    hybrid_paths = build_hybrid_view_paths(manifest_df, tmp_path / "rgb_channels")

    assert len(hybrid_paths) == 3
    for patient_id, paths in hybrid_paths.items():
        assert set(paths.keys()) == set(HYBRID_VIEWS)
        # OD/OS channels were freshly materialized as single-channel PNGs
        for view in ["OD_R", "OD_G", "OD_B", "OS_R", "OS_G", "OS_B"]:
            img = cv2.imread(str(paths[view]), cv2.IMREAD_UNCHANGED)
            assert img.ndim == 2
        # DG/SG paths are untouched pass-throughs of the frozen manifest paths
        assert paths["DG"].endswith("DG.png") and "final" in paths["DG"]
        assert paths["SG"].endswith("SG.png") and "final" in paths["SG"]

    # rgb_channels_dir must contain only OD/OS materialized files, never DG/SG
    materialized_files = list((tmp_path / "rgb_channels").rglob("*.png"))
    assert all(("DG_" not in f.name and "SG_" not in f.name) for f in materialized_files)


def test_hybrid_feature_extraction_produces_24d_vectors_with_no_leakage(tmp_path: Path):
    bands_config = [
        {"name": "low", "r_min": 0.00, "r_max": 0.15, "bins": 8},
        {"name": "mid", "r_min": 0.15, "r_max": 0.50, "bins": 10},
        {"name": "high", "r_min": 0.50, "r_max": 1.00, "bins": 10},
    ]
    rows = [_write_patient_originals_and_final(tmp_path / "raw", f"SRM{i:03d}", seed=i) for i in range(20)]
    manifest_df = pd.DataFrame(rows)
    hybrid_paths = build_hybrid_view_paths(manifest_df, tmp_path / "rgb_channels")

    patients_df = pd.DataFrame(
        {
            "patient_id": [f"SRM{i:03d}" for i in range(20)],
            "label": [0] * 15 + [1] * 5,
        }
    )

    config = {"frequency_bands": bands_config, "cross_validation": {"n_splits": 2, "n_repeats": 1, "seed": 42}}
    output_dir = tmp_path / "features_out"
    run_cv_feature_extraction_hybrid(patients_df, hybrid_paths, config, str(output_dir))

    expected_names = feature_names(HYBRID_VIEWS, ["low", "mid", "high"])
    assert len(expected_names) == 24

    for fold_dir in sorted(output_dir.glob("repeat_*/fold_*")):
        train_df = pd.read_csv(fold_dir / "train_features.csv")
        val_df = pd.read_csv(fold_dir / "val_features.csv")

        assert list(train_df.columns) == ["patient_id", "label"] + expected_names
        assert train_df.shape[1] == 26  # patient_id + label + 24 features

        feat_cols = expected_names
        assert not train_df[feat_cols].isna().any().any()
        assert not val_df[feat_cols].isna().any().any()

        import json

        ref_manifest = json.loads((fold_dir / "healthy_reference_manifest.json").read_text())
        val_ids = set(val_df["patient_id"])
        assert not (set(ref_manifest["healthy_patient_ids"]) & val_ids), "leakage: val patient in healthy reference"


def test_hybrid_missing_patient_paths_raises(tmp_path: Path):
    rows = [_write_patient_originals_and_final(tmp_path / "raw", f"SRM{i:03d}", seed=i) for i in range(6)]
    manifest_df = pd.DataFrame(rows)
    hybrid_paths = build_hybrid_view_paths(manifest_df, tmp_path / "rgb_channels")
    del hybrid_paths["SRM000"]  # simulate a patient missing from the path map

    patients_df = pd.DataFrame({"patient_id": [f"SRM{i:03d}" for i in range(6)], "label": [0, 0, 0, 1, 1, 0]})
    bands_config = [{"name": "low", "r_min": 0.0, "r_max": 1.0, "bins": 5}]
    config = {"frequency_bands": bands_config, "cross_validation": {"n_splits": 2, "n_repeats": 1, "seed": 42}}

    with pytest.raises(KeyError):
        run_cv_feature_extraction_hybrid(patients_df, hybrid_paths, config, str(tmp_path / "out"))
