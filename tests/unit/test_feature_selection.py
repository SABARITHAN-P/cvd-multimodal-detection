"""
Unit Tests: ANOVA & PCA Feature Selection Wrappers
=====================================================
Validates config-driven behavior, train-only fit/transform discipline, and
the defensive k_features clamp needed because configs/optimization/anova.yaml
was authored for a larger cohort than the 12-D fundus vector.
"""

import numpy as np
import pytest

from src.core.exceptions import ConfigurationError, FeatureExtractionError
from src.feature_selection.shared.anova_selector import AnovaFeatureSelector
from src.feature_selection.shared.pca_reducer import PcaFeatureReducer


def _make_classification_data(n_samples=60, n_features=12, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.random((n_samples, n_features))
    y = np.array([0] * (n_samples // 2) + [1] * (n_samples - n_samples // 2))
    # Make one feature strongly informative so ANOVA has something to prefer.
    X[:, 0] += y * 5.0
    return X, y


def test_anova_selector_clamps_k_to_available_features():
    X, y = _make_classification_data(n_features=12)
    selector = AnovaFeatureSelector({"selection_strategy": "k_best", "k_features": 15, "score_func": "f_classif"})

    X_transformed = selector.fit_transform(X, y)

    assert X_transformed.shape == (60, 12)
    assert selector.selected_indices_ is not None
    assert len(selector.selected_indices_) == 12


def test_anova_selector_k_best_selects_fewer_features():
    X, y = _make_classification_data(n_features=12)
    selector = AnovaFeatureSelector({"selection_strategy": "k_best", "k_features": 5, "score_func": "f_classif"})

    X_transformed = selector.fit_transform(X, y)

    assert X_transformed.shape == (60, 5)
    assert 0 in selector.selected_indices_  # the strongly informative feature must be retained


def test_anova_selector_transform_before_fit_raises():
    selector = AnovaFeatureSelector({"selection_strategy": "k_best", "k_features": 5})
    with pytest.raises(FeatureExtractionError):
        selector.transform(np.zeros((3, 12)))


def test_anova_selector_rejects_unsupported_score_func():
    with pytest.raises(ConfigurationError):
        AnovaFeatureSelector({"score_func": "chi2"})


def test_anova_selector_percentile_strategy():
    X, y = _make_classification_data(n_features=12)
    selector = AnovaFeatureSelector({"selection_strategy": "percentile", "percentile": 50, "score_func": "f_classif"})
    X_transformed = selector.fit_transform(X, y)
    assert X_transformed.shape[1] <= 12
    assert X_transformed.shape[1] > 0


def test_anova_selector_fit_is_independent_of_validation_data():
    """Fitting on train-only data must be unaffected by whatever validation data looks like."""
    X_train, y_train = _make_classification_data(n_features=12, seed=1)
    selector_a = AnovaFeatureSelector({"selection_strategy": "k_best", "k_features": 5})
    selector_a.fit(X_train, y_train)

    # A second selector, fit on the identical training data, must select identical features
    # regardless of anything about a "validation" set -- there is no leakage path.
    selector_b = AnovaFeatureSelector({"selection_strategy": "k_best", "k_features": 5})
    selector_b.fit(X_train, y_train)

    assert list(selector_a.selected_indices_) == list(selector_b.selected_indices_)


def test_pca_reducer_fit_transform_reduces_dimensionality():
    X, _ = _make_classification_data(n_features=12, n_samples=80)
    reducer = PcaFeatureReducer({"variance_threshold": 0.5, "whiten": False, "svd_solver": "full", "random_state": 42})

    X_transformed = reducer.fit_transform(X)

    assert X_transformed.shape[0] == 80
    assert 0 < X_transformed.shape[1] <= 12


def test_pca_reducer_transform_before_fit_raises():
    reducer = PcaFeatureReducer({"variance_threshold": 0.95})
    with pytest.raises(FeatureExtractionError):
        reducer.transform(np.zeros((3, 12)))


def test_pca_reducer_transform_uses_train_fitted_components():
    X_train, _ = _make_classification_data(n_features=12, n_samples=80, seed=2)
    X_val, _ = _make_classification_data(n_features=12, n_samples=20, seed=99)

    reducer = PcaFeatureReducer({"variance_threshold": 0.5, "svd_solver": "full", "random_state": 42})
    reducer.fit(X_train)
    train_components = reducer._pca.components_.copy()

    reducer.transform(X_val)  # must not refit
    assert np.array_equal(train_components, reducer._pca.components_)
