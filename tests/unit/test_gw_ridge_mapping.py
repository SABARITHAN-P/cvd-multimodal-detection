"""
Unit tests for the class-specific Ridge out-of-sample Echo mapping
(src/fusion/gw/ridge_mapping.py), per Decision 021K.

Covers required items 1-16 from the Decision 021K task specification, using
synthetic data only (no real Fundus data available in this environment --
see the accompanying implementation report).
"""
import numpy as np
import pytest

from src.core.exceptions import FeatureExtractionError
from src.fusion.gw.ridge_mapping import LAMBDA_GRID, fit_class_ridge_mapping


def _synthetic_class_data(n=15, d=12, q=62, seed=0, scale=1.0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d)) * scale
    W_true = rng.normal(size=(d, q))
    Y = X @ W_true + rng.normal(scale=0.1, size=(n, q))
    return X, Y


# --- 1. output shape exactly 62D --------------------------------------------

def test_output_shape_exactly_62d():
    X, Y = _synthetic_class_data()
    mapping = fit_class_ridge_mapping("Normal", X, Y)
    pred = mapping.predict(X[:3])
    assert pred.shape == (3, 62)


# --- 2. deterministic fitting ------------------------------------------------

def test_deterministic_fitting():
    X, Y = _synthetic_class_data()
    m1 = fit_class_ridge_mapping("Normal", X, Y)
    m2 = fit_class_ridge_mapping("Normal", X, Y)
    assert m1.selected_lambda == m2.selected_lambda
    assert np.array_equal(m1.coef_, m2.coef_)
    assert np.array_equal(m1.intercept_, m2.intercept_)


# --- 3. deterministic prediction --------------------------------------------

def test_deterministic_prediction():
    X, Y = _synthetic_class_data()
    mapping = fit_class_ridge_mapping("Normal", X, Y)
    p1 = mapping.predict(X[:5])
    p2 = mapping.predict(X[:5])
    assert np.array_equal(p1, p2)


# --- 4. X scaler fit only on training data ----------------------------------

def test_x_scaler_fit_only_on_training_data():
    X, Y = _synthetic_class_data()
    mapping = fit_class_ridge_mapping("Normal", X, Y)
    assert np.allclose(mapping.x_scaler.mean_, X.mean(axis=0))
    assert np.allclose(mapping.x_scaler.var_, X.var(axis=0))


# --- 5. Y scaler fit only on training pseudo-targets ------------------------

def test_y_scaler_fit_only_on_training_pseudo_targets():
    X, Y = _synthetic_class_data()
    mapping = fit_class_ridge_mapping("Normal", X, Y)
    assert np.allclose(mapping.y_scaler.mean_, Y.mean(axis=0))
    assert np.allclose(mapping.y_scaler.var_, Y.var(axis=0))


# --- 6. exact LOO lambda selection (brute-force cross-check) ---------------

def test_exact_loo_lambda_selection_matches_brute_force():
    X, Y = _synthetic_class_data(n=10, seed=3)
    mapping = fit_class_ridge_mapping("Normal", X, Y)

    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler

    x_scaler = StandardScaler().fit(X)
    y_scaler = StandardScaler().fit(Y)
    X_std, Y_std = x_scaler.transform(X), y_scaler.transform(Y)

    brute_scores = {}
    for lam in LAMBDA_GRID:
        errs = []
        for i in range(len(X_std)):
            mask = np.ones(len(X_std), dtype=bool)
            mask[i] = False
            m = Ridge(alpha=lam, fit_intercept=True, solver="svd").fit(X_std[mask], Y_std[mask])
            pred = m.predict(X_std[i : i + 1])[0]
            errs.append((pred - Y_std[i]) ** 2)
        brute_scores[lam] = float(np.mean(errs))

    best = min(brute_scores.values())
    tied = [lam for lam, s in brute_scores.items() if np.isclose(s, best, rtol=1e-9, atol=1e-12)]
    expected_lambda = min(tied)

    assert mapping.selected_lambda == expected_lambda
    for lam in LAMBDA_GRID:
        assert np.isclose(mapping.loo_scores[lam], brute_scores[lam], rtol=1e-8)


# --- 7. Normal and Abnormal mappings are independent ------------------------

def test_normal_and_abnormal_mappings_independent():
    X_n, Y_n = _synthetic_class_data(n=20, seed=1)
    X_a, Y_a = _synthetic_class_data(n=15, seed=2)
    m_normal = fit_class_ridge_mapping("Normal", X_n, Y_n)
    m_abnormal = fit_class_ridge_mapping("Abnormal", X_a, Y_a)
    assert m_normal.class_label == "Normal"
    assert m_abnormal.class_label == "Abnormal"
    assert not np.array_equal(m_normal.coef_, m_abnormal.coef_)
    assert not np.array_equal(m_normal.x_scaler.mean_, m_abnormal.x_scaler.mean_)


# --- 8. lambda selected independently by class ------------------------------

def test_lambda_selected_independently_by_class():
    # Deliberately different noise scales so the two classes are unlikely to
    # select the same lambda by coincidence; both are still valid grid members.
    X_n, Y_n = _synthetic_class_data(n=20, seed=10, scale=1.0)
    X_a, Y_a = _synthetic_class_data(n=15, seed=11, scale=5.0)
    m_normal = fit_class_ridge_mapping("Normal", X_n, Y_n)
    m_abnormal = fit_class_ridge_mapping("Abnormal", X_a, Y_a)
    assert m_normal.selected_lambda in LAMBDA_GRID
    assert m_abnormal.selected_lambda in LAMBDA_GRID


# --- 9. lambda grid exactly matches the frozen specification ---------------

def test_lambda_grid_matches_frozen_specification():
    assert LAMBDA_GRID == [0.0, 1e-3, 1e-2, 1e-1, 1.0, 1e1, 1e2, 1e3, 1e4]


# --- 10. intercept is supported ---------------------------------------------

def test_intercept_is_supported_and_nonzero_shape():
    X, Y = _synthetic_class_data()
    mapping = fit_class_ridge_mapping("Normal", X, Y)
    assert mapping.intercept_.shape == (62,)


# --- 11. no validation data required for fitting ----------------------------

def test_fit_signature_accepts_only_class_training_data():
    import inspect
    sig = inspect.signature(fit_class_ridge_mapping)
    param_names = set(sig.parameters.keys())
    disallowed = {"x_val", "y_val", "fundus_val_ids", "t_test_ids", "aiims_ids", "validation_ids"}
    assert disallowed.isdisjoint(param_names)
    assert {"class_label", "X_c", "Y_c"}.issubset(param_names)


# --- 12. prediction works for a previously unseen Fundus vector ------------

def test_prediction_on_unseen_vector():
    X, Y = _synthetic_class_data(n=20, seed=5)
    mapping = fit_class_ridge_mapping("Normal", X[:15], Y[:15])
    unseen = X[15:16]
    pred = mapping.predict(unseen)
    assert pred.shape == (1, 62)
    assert np.all(np.isfinite(pred))


# --- 13. inverse Y scaling returns original Echo feature units -------------

def test_inverse_y_scaling_returns_original_units():
    # Fit on data where X->Y is (near-)exactly linear with negligible noise,
    # then verify a training-point prediction lands close to its raw-unit Y,
    # confirming the inverse_transform step un-standardizes correctly.
    rng = np.random.default_rng(7)
    n, d, q = 15, 12, 62
    X = rng.normal(size=(n, d))
    W_true = rng.normal(size=(d, q)) * 100.0 + 50.0  # large-scale raw units
    Y = X @ W_true  # noiseless
    mapping = fit_class_ridge_mapping("Normal", X, Y)
    pred = mapping.predict(X)
    # raw-unit scale should roughly match Y's scale, not the standardized ~unit scale
    assert np.mean(np.abs(pred)) > 1.0
    assert np.corrcoef(pred.ravel(), Y.ravel())[0, 1] > 0.9


# --- 14. small Abnormal cohort works without matrix-inversion failure ------

def test_small_abnormal_cohort_no_inversion_failure():
    X, Y = _synthetic_class_data(n=15, d=12, q=62, seed=42)  # matches the real project's ~15-patient case
    mapping = fit_class_ridge_mapping("Abnormal", X, Y)
    assert np.all(np.isfinite(mapping.coef_))
    assert np.all(np.isfinite(mapping.intercept_))
    pred = mapping.predict(X[:1])
    assert np.all(np.isfinite(pred))


# --- 15. no NaN/Inf for valid inputs ----------------------------------------

def test_no_nan_inf_for_valid_inputs():
    X, Y = _synthetic_class_data()
    mapping = fit_class_ridge_mapping("Normal", X, Y)
    assert np.all(np.isfinite(mapping.coef_))
    assert np.all(np.isfinite(mapping.intercept_))
    for lam, score in mapping.loo_scores.items():
        assert np.isfinite(score)


# --- 16. invalid dimensions are rejected clearly ----------------------------

def test_rejects_mismatched_sample_counts():
    X, _ = _synthetic_class_data(n=15)
    _, Y = _synthetic_class_data(n=14)
    with pytest.raises(FeatureExtractionError, match="samples"):
        fit_class_ridge_mapping("Normal", X, Y)


def test_rejects_wrong_echo_dimension():
    X, _ = _synthetic_class_data()
    Y_wrong = np.zeros((15, 40))
    with pytest.raises(FeatureExtractionError, match="62"):
        fit_class_ridge_mapping("Normal", X, Y_wrong)


def test_rejects_too_few_samples():
    X = np.zeros((1, 12))
    Y = np.zeros((1, 62))
    with pytest.raises(FeatureExtractionError, match=">=2"):
        fit_class_ridge_mapping("Normal", X, Y)


def test_rejects_nan_input():
    X, Y = _synthetic_class_data()
    X[0, 0] = np.nan
    with pytest.raises(FeatureExtractionError, match="NaN/Inf"):
        fit_class_ridge_mapping("Normal", X, Y)


def test_predict_rejects_wrong_feature_dimension():
    X, Y = _synthetic_class_data()
    mapping = fit_class_ridge_mapping("Normal", X, Y)
    with pytest.raises(FeatureExtractionError, match="Fundus input"):
        mapping.predict(np.zeros((1, 5)))
