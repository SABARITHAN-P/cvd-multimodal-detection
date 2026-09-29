"""
Unit tests for the 136D fusion -> existing ANOVA/classifier evaluation
adapter (src/fusion/evaluation_adapter.py), per Decision 022B.

These tests verify the adapter correctly passes through to the EXISTING,
unmodified `run_single_fold_classifier` (src/evaluation/
fundus_evaluation_pipeline.py) -- they do not re-verify that function's own
internal correctness (already covered by the Fundus branch's own tests),
only that the fused 136D representation flows through it correctly and
that train/validation separation holds for this representation.

Synthetic 136D data only -- real Fundus fold data is unavailable in this
environment (datasets/processed/fundus/ contains only .gitkeep). No ANOVA
k value specific to 136D is asserted as a project decision anywhere in
this file: where ANOVA is exercised, the k used is a small, arbitrary,
test-local value chosen only to exercise the code path, not a claim about
the (currently unresolved) fused-representation ANOVA rule.
"""
import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.classifiers.classifier_factory import ALLOWED_CLASSIFIERS
from src.fusion.evaluation_adapter import run_fused_fold_classifier


def _synthetic_fused_data(n_train=30, n_val=10, seed=0):
    rng = np.random.default_rng(seed)
    d = 136
    centers = rng.normal(scale=3.0, size=(2, d))

    def _make(n, seed_offset):
        r = np.random.default_rng(seed + seed_offset)
        y = r.integers(0, 2, size=n)
        # ensure both classes present
        if len(np.unique(y)) < 2:
            y[0], y[1] = 0, 1
        X = np.stack([centers[label] for label in y]) + r.normal(scale=0.5, size=(n, d))
        return X, y

    X_train, y_train = _make(n_train, 1)
    X_val, y_val = _make(n_val, 2)
    val_ids = [f"P{i}" for i in range(n_val)]
    return X_train, y_train, X_val, y_val, val_ids


BASE_CONFIG = {
    "feature_selection": {"anova": {"enabled": False}, "pca": {"enabled": False}},
    "smote": {"enabled": False},
}


# --- 1. 136D input accepted -------------------------------------------------

def test_136d_input_accepted():
    X_train, y_train, X_val, y_val, val_ids = _synthetic_fused_data()
    assert X_train.shape[1] == 136 and X_val.shape[1] == 136
    metrics, confusion, predictions_df, roc_df = run_fused_fold_classifier(
        X_train, y_train, X_val, y_val, val_ids, "decision_tree",
        {"max_depth": 3, "random_state": 42}, BASE_CONFIG, seed=42,
    )
    assert isinstance(metrics, dict)
    assert confusion.shape == (2, 2)


# --- 2/3. training/validation separation + scaler fitted only on training --

def test_scaler_fitted_only_on_training_data():
    X_train, y_train, X_val, y_val, val_ids = _synthetic_fused_data(seed=5)
    _, _, predictions_df, _ = run_fused_fold_classifier(
        X_train, y_train, X_val, y_val, val_ids, "knn", {"n_neighbors": 3}, BASE_CONFIG, seed=42,
    )
    # Manually replicate: fit scaler on X_train only, predict same KNN model.
    scaler = StandardScaler().fit(X_train)
    X_train_t, X_val_t = scaler.transform(X_train), scaler.transform(X_val)
    from sklearn.neighbors import KNeighborsClassifier
    clf = KNeighborsClassifier(n_neighbors=3).fit(X_train_t, y_train)
    expected_pred = clf.predict(X_val_t)
    assert np.array_equal(predictions_df["y_pred"].to_numpy(), expected_pred)


# --- 4. ANOVA fitted only on training data ----------------------------------

def test_anova_fitted_only_on_training_data(tmp_path):
    X_train, y_train, X_val, y_val, val_ids = _synthetic_fused_data(seed=6)
    # Test-local ANOVA config with an arbitrary k=20 -- NOT a project decision
    # about the (currently unresolved) fused-representation ANOVA rule; this
    # only exercises that the adapter's ANOVA step is fit on training data only.
    anova_config_path = tmp_path / "anova_test_only.yaml"
    anova_config_path.write_text("method: anova\nselection_strategy: k_best\nk_features: 20\nscore_func: f_classif\n")
    config = {
        "feature_selection": {
            "anova": {"enabled": True, "config_path": str(anova_config_path)},
            "pca": {"enabled": False},
        },
        "smote": {"enabled": False},
    }
    _, _, predictions_df, _ = run_fused_fold_classifier(
        X_train, y_train, X_val, y_val, val_ids, "decision_tree",
        {"max_depth": 3, "random_state": 42}, config, seed=42,
    )

    from src.feature_selection.shared.anova_selector import AnovaFeatureSelector

    scaler = StandardScaler().fit(X_train)
    X_train_t, X_val_t = scaler.transform(X_train), scaler.transform(X_val)
    selector = AnovaFeatureSelector({"selection_strategy": "k_best", "k_features": 20, "score_func": "f_classif"})
    expected_train_t = selector.fit_transform(X_train_t, y_train)
    expected_val_t = selector.transform(X_val_t)
    clf = DecisionTreeClassifier(max_depth=3, random_state=42).fit(expected_train_t, y_train)
    expected_pred = clf.predict(expected_val_t)

    assert np.array_equal(predictions_df["y_pred"].to_numpy(), expected_pred)


# --- 5. PCA fitted only on training data ------------------------------------

def test_pca_fitted_only_on_training_data():
    X_train, y_train, X_val, y_val, val_ids = _synthetic_fused_data(seed=7)
    config = {
        "feature_selection": {"anova": {"enabled": False}, "pca": {"enabled": True, "config_path": "configs/optimization/pca.yaml"}},
        "smote": {"enabled": False},
    }
    metrics, confusion, predictions_df, roc_df = run_fused_fold_classifier(
        X_train, y_train, X_val, y_val, val_ids, "decision_tree",
        {"max_depth": 3, "random_state": 42}, config, seed=42,
    )
    from src.feature_selection.shared.pca_reducer import PcaFeatureReducer
    from src.utils.config_parser import load_yaml_config

    scaler = StandardScaler().fit(X_train)
    X_train_t, X_val_t = scaler.transform(X_train), scaler.transform(X_val)
    reducer = PcaFeatureReducer(load_yaml_config("configs/optimization/pca.yaml"))
    expected_train_t = reducer.fit_transform(X_train_t)
    expected_val_t = reducer.transform(X_val_t)
    clf = DecisionTreeClassifier(max_depth=3, random_state=42).fit(expected_train_t, y_train)
    expected_pred = clf.predict(expected_val_t)
    assert np.array_equal(predictions_df["y_pred"].to_numpy(), expected_pred)


# --- 6. SMOTE applied only to training data ---------------------------------

def test_smote_applied_only_to_training_data():
    X_train, y_train, X_val, y_val, val_ids = _synthetic_fused_data(n_train=40, n_val=10, seed=8)
    config = {
        "feature_selection": {"anova": {"enabled": False}, "pca": {"enabled": False}},
        "smote": {"enabled": True, "k_neighbors": 5, "random_state": 42},
    }
    metrics, confusion, predictions_df, roc_df = run_fused_fold_classifier(
        X_train, y_train, X_val, y_val, val_ids, "decision_tree",
        {"max_depth": 3, "random_state": 42}, config, seed=42,
    )
    # Validation set size in output must equal the ORIGINAL (pre-SMOTE) val size --
    # SMOTE must never have touched or resampled validation data.
    assert len(predictions_df) == len(y_val) == 10


# --- 7. classifier fitted only on training data (implied by 2/5 above) -----

def test_classifier_predictions_match_train_only_manual_pipeline():
    X_train, y_train, X_val, y_val, val_ids = _synthetic_fused_data(seed=9)
    _, _, predictions_df, _ = run_fused_fold_classifier(
        X_train, y_train, X_val, y_val, val_ids, "decision_tree",
        {"max_depth": 3, "random_state": 42}, BASE_CONFIG, seed=42,
    )
    scaler = StandardScaler().fit(X_train)
    clf = DecisionTreeClassifier(max_depth=3, random_state=42).fit(scaler.transform(X_train), y_train)
    expected = clf.predict(scaler.transform(X_val))
    assert np.array_equal(predictions_df["y_pred"].to_numpy(), expected)


# --- 8. validation labels used only for metric calculation -----------------

def test_validation_labels_do_not_affect_predictions():
    X_train, y_train, X_val, y_val, val_ids = _synthetic_fused_data(seed=10)
    _, _, predictions_df_a, _ = run_fused_fold_classifier(
        X_train, y_train, X_val, y_val, val_ids, "decision_tree",
        {"max_depth": 3, "random_state": 42}, BASE_CONFIG, seed=42,
    )
    y_val_flipped = 1 - y_val
    _, _, predictions_df_b, _ = run_fused_fold_classifier(
        X_train, y_train, X_val, y_val_flipped, val_ids, "decision_tree",
        {"max_depth": 3, "random_state": 42}, BASE_CONFIG, seed=42,
    )
    # y_pred must be identical regardless of y_val's content (predictions
    # depend only on X_val, not on the true labels supplied alongside it).
    assert np.array_equal(predictions_df_a["y_pred"].to_numpy(), predictions_df_b["y_pred"].to_numpy())


# --- 9. no NaN/Inf in valid pipeline output ---------------------------------

def test_no_nan_inf_in_valid_output():
    X_train, y_train, X_val, y_val, val_ids = _synthetic_fused_data(seed=11)
    metrics, confusion, predictions_df, roc_df = run_fused_fold_classifier(
        X_train, y_train, X_val, y_val, val_ids, "random_forest",
        {"n_estimators": 20, "max_depth": 3, "random_state": 42}, BASE_CONFIG, seed=42,
    )
    for v in metrics.values():
        assert np.isfinite(v)
    assert np.all(np.isfinite(predictions_df["y_pred"].to_numpy()))
    assert np.all(np.isfinite(predictions_df["y_score"].to_numpy()))


# --- 10. output prediction dimensions correct -------------------------------

def test_output_prediction_dimensions_correct():
    X_train, y_train, X_val, y_val, val_ids = _synthetic_fused_data(n_val=13, seed=12)
    metrics, confusion, predictions_df, roc_df = run_fused_fold_classifier(
        X_train, y_train, X_val, y_val, val_ids, "knn", {"n_neighbors": 3}, BASE_CONFIG, seed=42,
    )
    assert len(predictions_df) == 13
    assert list(predictions_df["patient_id"]) == val_ids
    assert confusion.shape == (2, 2)


# --- 11. deterministic seed behavior ----------------------------------------

def test_deterministic_seed_behavior():
    X_train, y_train, X_val, y_val, val_ids = _synthetic_fused_data(seed=13)
    config = {
        "feature_selection": {"anova": {"enabled": False}, "pca": {"enabled": False}},
        "smote": {"enabled": True, "k_neighbors": 5, "random_state": 42},
    }
    m1, _, p1, _ = run_fused_fold_classifier(
        X_train, y_train, X_val, y_val, val_ids, "random_forest",
        {"n_estimators": 20, "max_depth": 3, "random_state": 42}, config, seed=42,
    )
    m2, _, p2, _ = run_fused_fold_classifier(
        X_train, y_train, X_val, y_val, val_ids, "random_forest",
        {"n_estimators": 20, "max_depth": 3, "random_state": 42}, config, seed=42,
    )
    assert m1 == m2
    assert np.array_equal(p1["y_pred"].to_numpy(), p2["y_pred"].to_numpy())


# --- 12. existing classifier whitelist preserved ----------------------------

def test_existing_classifier_whitelist_preserved():
    assert set(ALLOWED_CLASSIFIERS.keys()) == {"decision_tree", "random_forest", "svm", "knn"}


def test_unsupported_classifier_still_rejected():
    X_train, y_train, X_val, y_val, val_ids = _synthetic_fused_data(seed=14)
    from src.core.exceptions import ConfigurationError
    with pytest.raises(ConfigurationError):
        run_fused_fold_classifier(
            X_train, y_train, X_val, y_val, val_ids, "logistic_regression", {}, BASE_CONFIG, seed=42,
        )


# --- 13. existing metrics preserved -----------------------------------------

def test_existing_metrics_preserved():
    X_train, y_train, X_val, y_val, val_ids = _synthetic_fused_data(seed=15)
    metrics, _, _, _ = run_fused_fold_classifier(
        X_train, y_train, X_val, y_val, val_ids, "svm",
        {"kernel": "rbf", "C": 1.0, "gamma": "scale", "probability": True, "random_state": 42},
        BASE_CONFIG, seed=42,
    )
    assert set(metrics.keys()) == {
        "accuracy", "precision", "recall", "specificity", "f1_score", "roc_auc", "balanced_accuracy", "mcc",
    }
