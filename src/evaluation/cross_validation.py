"""
Cross-Validation Fold Feature Loader
=====================================
Loads the per-fold train/val feature tables produced by the Fundus FFT + EMD
feature extraction pipeline (src/feature_extraction/fundus/fundus_feature_pipeline.py)
into the (X, y, feature_names) arrays a downstream classifier training loop
would consume.

Classifier training, PCA/ANOVA/SMOTE feature selection, and evaluation
metrics are not yet implemented (see PROJECT_STATE.md) -- this module only
covers the leakage-safe read-back of already-extracted fold features.
"""

from pathlib import Path
from typing import List, Tuple, Union

import numpy as np
import pandas as pd

from src.core.exceptions import FeatureExtractionError

NON_FEATURE_COLUMNS = ("patient_id", "label")


def load_fold_features(
    fold_dir: Union[str, Path],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """
    Loads one cross-validation fold's train/val feature tables.

    Returns:
        X_train, y_train, X_val, y_val, feature_names
    """
    fold_dir = Path(fold_dir)
    train_path = fold_dir / "train_features.csv"
    val_path = fold_dir / "val_features.csv"

    if not train_path.exists() or not val_path.exists():
        raise FeatureExtractionError(f"Fold feature files not found in {fold_dir}")

    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)

    train_features = [c for c in train_df.columns if c not in NON_FEATURE_COLUMNS]
    val_features = [c for c in val_df.columns if c not in NON_FEATURE_COLUMNS]
    if train_features != val_features:
        raise FeatureExtractionError(
            f"Train/val feature column mismatch in {fold_dir}: {train_features} vs {val_features}"
        )

    X_train = train_df[train_features].to_numpy(dtype=np.float64)
    y_train = train_df["label"].to_numpy(dtype=np.int64)
    X_val = val_df[train_features].to_numpy(dtype=np.float64)
    y_val = val_df["label"].to_numpy(dtype=np.int64)

    if np.isnan(X_train).any() or np.isnan(X_val).any():
        raise FeatureExtractionError(f"NaN values found in fold features at {fold_dir}")
    if np.isinf(X_train).any() or np.isinf(X_val).any():
        raise FeatureExtractionError(f"Inf values found in fold features at {fold_dir}")

    train_ids = set(train_df["patient_id"])
    val_ids = set(val_df["patient_id"])
    if train_ids & val_ids:
        raise FeatureExtractionError(
            f"Patient(s) appear in both train and val splits of {fold_dir}: {train_ids & val_ids}"
        )

    return X_train, y_train, X_val, y_val, train_features


def iter_fold_dirs(features_root: Union[str, Path]) -> List[Path]:
    """Discovers all repeat_*/fold_* directories under a feature extraction output root, sorted deterministically."""
    features_root = Path(features_root)
    fold_dirs = sorted(features_root.glob("repeat_*/fold_*"), key=lambda p: (p.parent.name, p.name))
    if not fold_dirs:
        raise FeatureExtractionError(f"No repeat_*/fold_* feature directories found under {features_root}")
    return fold_dirs
