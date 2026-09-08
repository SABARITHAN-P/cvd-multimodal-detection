"""
Unit Tests: Cross-Validation Fold Feature Loader
==================================================
Validates that the per-fold feature CSVs produced by the fundus feature
extraction pipeline are correctly and safely loadable by a downstream
consumer: correct shapes, no leakage between train/val, and loud failure on
malformed input.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.core.exceptions import FeatureExtractionError
from src.evaluation.cross_validation import iter_fold_dirs, load_fold_features

FEATURE_COLUMNS = [f"{v}_{b}" for v in ["OD", "OS", "DG", "SG"] for b in ["low", "mid", "high"]]


def _write_fold(fold_dir: Path, train_ids, val_ids):
    fold_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)

    def make_df(ids):
        data = {"patient_id": ids, "label": [i % 2 for i in range(len(ids))]}
        for col in FEATURE_COLUMNS:
            data[col] = rng.random(len(ids))
        return pd.DataFrame(data)

    make_df(train_ids).to_csv(fold_dir / "train_features.csv", index=False)
    make_df(val_ids).to_csv(fold_dir / "val_features.csv", index=False)


def test_load_fold_features_shapes_and_names(tmp_path: Path):
    fold_dir = tmp_path / "repeat_0" / "fold_0"
    _write_fold(fold_dir, ["SRM001", "SRM002"], ["SRM003"])

    X_train, y_train, X_val, y_val, names = load_fold_features(fold_dir)

    assert X_train.shape == (2, 12)
    assert y_train.shape == (2,)
    assert X_val.shape == (1, 12)
    assert y_val.shape == (1,)
    assert names == FEATURE_COLUMNS
    assert not np.isnan(X_train).any() and not np.isnan(X_val).any()


def test_load_fold_features_rejects_train_val_overlap(tmp_path: Path):
    fold_dir = tmp_path / "repeat_0" / "fold_0"
    _write_fold(fold_dir, ["SRM001", "SRM002"], ["SRM002"])

    with pytest.raises(FeatureExtractionError):
        load_fold_features(fold_dir)


def test_load_fold_features_missing_files_raises(tmp_path: Path):
    with pytest.raises(FeatureExtractionError):
        load_fold_features(tmp_path / "repeat_0" / "fold_0")


def test_iter_fold_dirs_discovers_all_folds(tmp_path: Path):
    for repeat in range(2):
        for fold in range(3):
            _write_fold(tmp_path / f"repeat_{repeat}" / f"fold_{fold}", ["SRM001"], ["SRM002"])

    fold_dirs = iter_fold_dirs(tmp_path)
    assert len(fold_dirs) == 6


def test_iter_fold_dirs_empty_root_raises(tmp_path: Path):
    with pytest.raises(FeatureExtractionError):
        iter_fold_dirs(tmp_path / "nonexistent")
