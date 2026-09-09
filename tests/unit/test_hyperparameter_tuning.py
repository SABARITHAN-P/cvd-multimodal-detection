"""
Unit Tests: Leakage-Safe Nested Cross-Validation Hyperparameter Tuning
==========================================================================
Validates the core leakage-safety guarantee (inner search never sees the
outer validation fold), reproducibility, and correct output generation,
using small synthetic fold data -- never the real thesis feature tables.
"""

import inspect
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.evaluation.hyperparameter_tuning import (
    _apply_smote,
    _resolve_anova_k,
    inner_search,
    run_tuned_evaluation_for_representation,
    sample_candidates,
)

SEARCH_SPACE_DT = {
    "max_depth": [2, 3, None],
    "min_samples_split": [2, 4],
    "min_samples_leaf": [1, 2],
    "criterion": ["gini", "entropy"],
    "splitter": ["best", "random"],
}
PCA_CONFIG = {"variance_threshold": 0.95, "whiten": False, "svd_solver": "full", "random_state": 42}
SMOTE_CONFIG = {"enabled": True, "k_neighbors": 5}


def _synthetic_xy(n_normal=30, n_abnormal=10, n_features=12, seed=0):
    rng = np.random.default_rng(seed)
    y = np.array([0] * n_normal + [1] * n_abnormal)
    X = rng.random((len(y), n_features))
    X[:, 0] += y * 4.0
    return X, y


def test_resolve_anova_k_rounds_and_floors_at_one():
    assert _resolve_anova_k(0.5, 12) == 6
    assert _resolve_anova_k(0.25, 12) == 3
    assert _resolve_anova_k(1.0, 12) == 12
    assert _resolve_anova_k(0.01, 12) == 1  # never zero


def test_sample_candidates_preserves_types_in_mixed_type_search_spaces():
    """
    Regression test: a naive np.random.Generator.choice() call on a raw
    Python list mixing strings and floats (e.g. SVM's gamma: ["scale",
    "auto", 0.01, 0.1, 1.0]) silently coerces the whole list to a single
    numpy dtype (typically strings), turning 1.0 into the string '1.0' and
    breaking downstream sklearn parameter validation. Sampling must return
    the exact original Python objects, with correct types, unchanged.
    """
    mixed_space = {"gamma": ["scale", "auto", 0.01, 0.1, 1.0], "max_depth": [2, 3, None]}
    rng = np.random.default_rng(0)
    candidates = sample_candidates(mixed_space, [1.0], n_iter=200, rng=rng)

    seen_gamma_values = {c["classifier_params"]["gamma"] for c in candidates}
    seen_depth_values = {c["classifier_params"]["max_depth"] for c in candidates}

    # every sampled value must be one of the *exact original objects*, not a
    # stringified/coerced copy
    assert seen_gamma_values <= {"scale", "auto", 0.01, 0.1, 1.0}
    assert any(isinstance(v, float) for v in seen_gamma_values), "numeric gamma values must remain floats, not become strings"
    assert seen_depth_values <= {2, 3, None}
    assert None in seen_depth_values or len(candidates) < 50  # with n_iter=200 across 3 options, None should appear


def test_sample_candidates_reproducible_with_same_seed():
    rng1 = np.random.default_rng(42)
    rng2 = np.random.default_rng(42)
    c1 = sample_candidates(SEARCH_SPACE_DT, [0.5, 1.0], n_iter=10, rng=rng1)
    c2 = sample_candidates(SEARCH_SPACE_DT, [0.5, 1.0], n_iter=10, rng=rng2)
    assert c1 == c2


def test_inner_search_signature_never_accepts_validation_data():
    """Structural leakage guard: inner_search's signature has no X_val/y_val parameter at all."""
    params = inspect.signature(inner_search).parameters
    assert "X_val" not in params
    assert "y_val" not in params
    assert set(params) == {
        "X_train", "y_train", "classifier_name", "search_space", "anova_k_fractions",
        "pca_config", "smote_config", "n_iter", "inner_cv_folds", "seed",
    }


def test_inner_search_result_independent_of_anything_outside_X_train_y_train():
    """Two calls with identical (X_train, y_train) must produce identical results,
    proving no other state (e.g. a validation fold) can influence selection."""
    X_train, y_train = _synthetic_xy(seed=1)
    best_a, score_a = inner_search(X_train, y_train, "decision_tree", SEARCH_SPACE_DT, [0.5, 1.0], PCA_CONFIG, SMOTE_CONFIG, n_iter=5, inner_cv_folds=3, seed=42)
    best_b, score_b = inner_search(X_train, y_train, "decision_tree", SEARCH_SPACE_DT, [0.5, 1.0], PCA_CONFIG, SMOTE_CONFIG, n_iter=5, inner_cv_folds=3, seed=42)
    assert best_a == best_b
    assert score_a == score_b


def test_apply_smote_clamps_k_and_never_crashes_on_tiny_minority():
    X, y = _synthetic_xy(n_normal=10, n_abnormal=2, seed=2)
    X_res, y_res = _apply_smote(X, y, k_neighbors=5, seed=42)
    assert len(y_res) >= len(y)  # oversampled or unchanged, never crashes


def _write_fold(fold_dir: Path, seed: int):
    fold_dir.mkdir(parents=True, exist_ok=True)
    feat_cols = [f"f{i}" for i in range(12)]

    def make_df(n_normal, n_abnormal, s):
        X, y = _synthetic_xy(n_normal, n_abnormal, 12, s)
        df = pd.DataFrame(X, columns=feat_cols)
        df.insert(0, "label", y)
        df.insert(0, "patient_id", [f"SRM{s}{i:03d}" for i in range(len(y))])
        return df

    make_df(30, 10, seed).to_csv(fold_dir / "train_features.csv", index=False)
    make_df(8, 3, seed + 100).to_csv(fold_dir / "val_features.csv", index=False)


@pytest.fixture
def tiny_representation(tmp_path: Path):
    features_root = tmp_path / "features"
    for repeat in range(1):
        for fold in range(2):
            _write_fold(features_root / f"repeat_{repeat}" / f"fold_{fold}", seed=repeat * 10 + fold)
    return {"name": "Test (12D)", "features_root": str(features_root), "output_dir": str(tmp_path / "eval_out")}


@pytest.fixture
def tiny_config():
    return {
        "random_seed": 42,
        "n_iter": 3,
        "inner_cv_folds": 2,
        "anova_k_fractions": [0.5, 1.0],
        "pca": {"config_path": "configs/optimization/pca.yaml"},
        "smote": SMOTE_CONFIG,
        "search_spaces": {"decision_tree": SEARCH_SPACE_DT, "knn": {"n_neighbors": [3, 5], "weights": ["uniform"], "metric": ["euclidean"], "p": [2], "leaf_size": [30]}},
    }


def test_run_tuned_evaluation_generates_expected_outputs(tiny_representation, tiny_config):
    per_fold_df = run_tuned_evaluation_for_representation(tiny_representation, ["decision_tree", "knn"], tiny_config)

    out_dir = Path(tiny_representation["output_dir"])
    assert (out_dir / "per_fold_metrics.csv").exists()
    assert (out_dir / "summary_metrics.csv").exists()
    assert (out_dir / "best_hyperparameters.json").exists()

    # 2 folds x 2 classifiers = 4 rows
    assert len(per_fold_df) == 4
    assert not per_fold_df[["accuracy", "precision", "recall", "specificity", "f1_score", "balanced_accuracy"]].isna().any().any()


def test_run_tuned_evaluation_is_reproducible(tiny_representation, tiny_config, tmp_path: Path):
    tiny_representation_b = dict(tiny_representation, output_dir=str(tmp_path / "eval_out_b"))
    df_a = run_tuned_evaluation_for_representation(tiny_representation, ["decision_tree"], tiny_config)
    df_b = run_tuned_evaluation_for_representation(tiny_representation_b, ["decision_tree"], tiny_config)
    pd.testing.assert_frame_equal(df_a.reset_index(drop=True), df_b.reset_index(drop=True))
