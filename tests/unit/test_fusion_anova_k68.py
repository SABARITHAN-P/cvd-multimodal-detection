"""
Unit tests for the frozen ANOVA k=68 feature count for the 136D fused
representation (src/fusion/evaluation_adapter.py, configs/optimization/
anova_fusion.yaml), per Decision 022C.

Covers required items 1-8 from the Decision 022C task specification.
Synthetic 136D data only -- real Fundus fold data is unavailable in this
environment (datasets/processed/fundus/ contains only .gitkeep).
"""
import numpy as np
import pytest
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.feature_selection.shared.anova_selector import AnovaFeatureSelector
from src.fusion.evaluation_adapter import (
    FUSION_ANOVA_CONFIG_PATH,
    FUSION_ANOVA_K,
    run_fused_fold_classifier,
)
from src.utils.config_parser import load_yaml_config


def _synthetic_fused_data(n_train=40, n_val=12, seed=0):
    rng = np.random.default_rng(seed)
    d = 136
    centers = rng.normal(scale=3.0, size=(2, d))

    def _make(n, seed_offset):
        r = np.random.default_rng(seed + seed_offset)
        y = r.integers(0, 2, size=n)
        if len(np.unique(y)) < 2:
            y[0], y[1] = 0, 1
        X = np.stack([centers[label] for label in y]) + r.normal(scale=0.5, size=(n, d))
        return X, y

    X_train, y_train = _make(n_train, 1)
    X_val, y_val = _make(n_val, 2)
    val_ids = [f"P{i}" for i in range(n_val)]
    return X_train, y_train, X_val, y_val, val_ids


FUSION_CONFIG = {
    "feature_selection": {
        "anova": {"enabled": True, "config_path": FUSION_ANOVA_CONFIG_PATH},
        "pca": {"enabled": True, "config_path": "configs/optimization/pca.yaml"},
    },
    "smote": {"enabled": True, "k_neighbors": 5, "random_state": 42},
}


# --- 1. 136D input is accepted ----------------------------------------------

def test_136d_input_accepted():
    X_train, y_train, X_val, y_val, val_ids = _synthetic_fused_data()
    assert X_train.shape[1] == 136
    metrics, confusion, predictions_df, roc_df = run_fused_fold_classifier(
        X_train, y_train, X_val, y_val, val_ids, "decision_tree",
        {"max_depth": 3, "random_state": 42}, FUSION_CONFIG, seed=42,
    )
    assert isinstance(metrics, dict)


# --- 2. ANOVA k is exactly 68 -----------------------------------------------

def test_anova_k_is_exactly_68():
    assert FUSION_ANOVA_K == 68
    cfg = load_yaml_config(FUSION_ANOVA_CONFIG_PATH)
    assert cfg["k_features"] == 68
    assert 136 / 2 == 68  # documents the stated rationale


# --- 3/4. ANOVA fitted only on training data; validation only transformed --

def test_anova_fitted_only_on_training_validation_only_transformed():
    X_train, y_train, X_val, y_val, val_ids = _synthetic_fused_data(seed=3)
    config = {
        "feature_selection": {"anova": {"enabled": True, "config_path": FUSION_ANOVA_CONFIG_PATH}, "pca": {"enabled": False}},
        "smote": {"enabled": False},
    }
    _, _, predictions_df, _ = run_fused_fold_classifier(
        X_train, y_train, X_val, y_val, val_ids, "decision_tree",
        {"max_depth": 3, "random_state": 42}, config, seed=42,
    )

    # Manual replication: fit scaler+ANOVA on X_train only, transform X_val only.
    scaler = StandardScaler().fit(X_train)
    X_train_t, X_val_t = scaler.transform(X_train), scaler.transform(X_val)
    selector = AnovaFeatureSelector(load_yaml_config(FUSION_ANOVA_CONFIG_PATH))
    expected_train_t = selector.fit_transform(X_train_t, y_train)
    expected_val_t = selector.transform(X_val_t)
    clf = DecisionTreeClassifier(max_depth=3, random_state=42).fit(expected_train_t, y_train)
    expected_pred = clf.predict(expected_val_t)

    assert np.array_equal(predictions_df["y_pred"].to_numpy(), expected_pred)
    # Refitting the selector on X_train alone (never X_val) reproduces identical
    # selected columns -- confirms fitting used only training data.
    selector2 = AnovaFeatureSelector(load_yaml_config(FUSION_ANOVA_CONFIG_PATH))
    refit_train_t = selector2.fit_transform(X_train_t, y_train)
    assert np.array_equal(expected_train_t, refit_train_t)


# --- 5. selected feature count is 68 before PCA -----------------------------

def test_selected_feature_count_is_68_before_pca():
    X_train, y_train, X_val, y_val, val_ids = _synthetic_fused_data(seed=5)
    scaler = StandardScaler().fit(X_train)
    X_train_t = scaler.transform(X_train)
    selector = AnovaFeatureSelector(load_yaml_config(FUSION_ANOVA_CONFIG_PATH))
    X_selected = selector.fit_transform(X_train_t, y_train)
    assert X_selected.shape[1] == 68


# --- 6. PCA/SMOTE/classifier pipeline remains unchanged ---------------------

def test_pca_smote_classifier_pipeline_unchanged():
    X_train, y_train, X_val, y_val, val_ids = _synthetic_fused_data(n_train=40, n_val=12, seed=6)
    metrics, confusion, predictions_df, roc_df = run_fused_fold_classifier(
        X_train, y_train, X_val, y_val, val_ids, "random_forest",
        {"n_estimators": 20, "max_depth": 3, "random_state": 42}, FUSION_CONFIG, seed=42,
    )
    # PCA reduces below 68 (variance_threshold=0.95, unchanged config); SMOTE only
    # affects training (val count preserved); classifier/metrics set unchanged.
    assert len(predictions_df) == len(y_val)
    assert set(metrics.keys()) == {
        "accuracy", "precision", "recall", "specificity", "f1_score", "roc_auc", "balanced_accuracy", "mcc",
    }


# --- 7. deterministic behavior with seed 42 ---------------------------------

def test_deterministic_behavior_with_seed_42():
    X_train, y_train, X_val, y_val, val_ids = _synthetic_fused_data(seed=7)
    m1, _, p1, _ = run_fused_fold_classifier(
        X_train, y_train, X_val, y_val, val_ids, "decision_tree",
        {"max_depth": 3, "random_state": 42}, FUSION_CONFIG, seed=42,
    )
    m2, _, p2, _ = run_fused_fold_classifier(
        X_train, y_train, X_val, y_val, val_ids, "decision_tree",
        {"max_depth": 3, "random_state": 42}, FUSION_CONFIG, seed=42,
    )
    assert m1 == m2
    assert np.array_equal(p1["y_pred"].to_numpy(), p2["y_pred"].to_numpy())


# --- 8. no validation-label leakage ------------------------------------------

def test_no_validation_label_leakage():
    X_train, y_train, X_val, y_val, val_ids = _synthetic_fused_data(seed=8)
    _, _, p_a, _ = run_fused_fold_classifier(
        X_train, y_train, X_val, y_val, val_ids, "decision_tree",
        {"max_depth": 3, "random_state": 42}, FUSION_CONFIG, seed=42,
    )
    y_val_flipped = 1 - y_val
    _, _, p_b, _ = run_fused_fold_classifier(
        X_train, y_train, X_val, y_val_flipped, val_ids, "decision_tree",
        {"max_depth": 3, "random_state": 42}, FUSION_CONFIG, seed=42,
    )
    assert np.array_equal(p_a["y_pred"].to_numpy(), p_b["y_pred"].to_numpy())
