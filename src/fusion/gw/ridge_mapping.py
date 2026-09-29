"""
Class-Specific Ridge Out-of-Sample Echo Mapping (Decision 021K)
=============================================================================
Maps Fundus 12D Baseline features to the 62D Echo barycentric pseudo-targets
produced by Decision 021J's class-conditional GW stage, via two independent
class-specific Ridge models (Normal, Abnormal), so that an unseen Fundus
validation patient can be given BOTH an estimated Normal-mapping and an
estimated Abnormal-mapping Echo vector without ever using its true label.

Does NOT implement GW, pseudo-targets, fusion, or label selection -- see
class_conditional.py for the upstream stage and the module docstring below
for the exact leakage boundary this module enforces.

FROZEN SPEC (Decision 021K):
    X_std = StandardScaler().fit(X_c)         -- fit ONCE on the full
    Y_std = StandardScaler().fit(Y_c)            class-specific outer-training
                                                   set, never refit per LOO split.
    min_{W,b} ||Y_std - X_std W - b||_F^2 + lambda ||W||_F^2   (intercept unpenalized)
    lambda in {0, 1e-3, 1e-2, 1e-1, 1, 1e1, 1e2, 1e3, 1e4}, selected independently
        per class via EXACT leave-one-out refit, scored as standardized
        multi-output MSE averaged over held-out samples and all 62 dimensions;
        ties broken by choosing the smaller lambda.

LEAKAGE BOUNDARY: this module accepts only the class-specific outer-training
Fundus features (X_c) and GW-derived pseudo-targets (Y_c) as inputs to
`fit_class_ridge_mapping`. It has no parameter through which a Fundus
validation patient, Echo T_test, or AIIMS patient could enter -- exactly the
same caller-supplies-only-permitted-data discipline as class_conditional.py.
"""
from dataclasses import dataclass
from typing import Dict, List

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from src.core.exceptions import FeatureExtractionError

LAMBDA_GRID: List[float] = [0.0, 1e-3, 1e-2, 1e-1, 1.0, 1e1, 1e2, 1e3, 1e4]


@dataclass(frozen=True)
class ClassRidgeMapping:
    class_label: str
    x_scaler: StandardScaler
    y_scaler: StandardScaler
    selected_lambda: float
    coef_: np.ndarray          # (n_features, n_targets), standardized space
    intercept_: np.ndarray     # (n_targets,), standardized space
    loo_scores: Dict[float, float]  # lambda -> mean standardized LOO-MSE

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Maps raw Fundus feature vector(s) to estimated raw-unit 62D Echo vector(s)."""
        X = np.atleast_2d(np.asarray(X, dtype=np.float64))
        if X.shape[1] != self.coef_.shape[0]:
            raise FeatureExtractionError(
                f"class '{self.class_label}': expected {self.coef_.shape[0]}-D Fundus input, "
                f"got shape {X.shape}"
            )
        X_std = self.x_scaler.transform(X)
        Y_std = X_std @ self.coef_ + self.intercept_
        return self.y_scaler.inverse_transform(Y_std)


def _fit_ridge_standardized(X_std: np.ndarray, Y_std: np.ndarray, lam: float) -> Ridge:
    # sklearn's Ridge uses SVD-based (lsqr/svd) solvers, never an explicit
    # matrix inverse, and fit_intercept=True fits an unpenalized intercept
    # by centering -- matching the frozen "do not penalize the intercept" spec.
    model = Ridge(alpha=lam, fit_intercept=True, solver="svd")
    model.fit(X_std, Y_std)
    return model


def _exact_loo_mse(X_std: np.ndarray, Y_std: np.ndarray, lam: float) -> float:
    """Exact leave-one-out: for each sample, refit on the rest and predict
    the held-out sample; score is standardized multi-output MSE averaged
    over all held-out samples and all target dimensions."""
    n = X_std.shape[0]
    sq_errors = []
    for i in range(n):
        mask = np.ones(n, dtype=bool)
        mask[i] = False
        model = _fit_ridge_standardized(X_std[mask], Y_std[mask], lam)
        pred_i = model.predict(X_std[i : i + 1])
        sq_errors.append((pred_i[0] - Y_std[i]) ** 2)
    return float(np.mean(sq_errors))


def _select_lambda(X_std: np.ndarray, Y_std: np.ndarray) -> (float, Dict[float, float]):
    scores = {lam: _exact_loo_mse(X_std, Y_std, lam) for lam in LAMBDA_GRID}
    best_score = min(scores.values())
    # tie-breaking: among effectively-tied scores, choose the smallest lambda.
    tied = [lam for lam, s in scores.items() if np.isclose(s, best_score, rtol=1e-9, atol=1e-12)]
    return min(tied), scores


def fit_class_ridge_mapping(class_label: str, X_c: np.ndarray, Y_c: np.ndarray) -> ClassRidgeMapping:
    """
    Fits the class-specific Ridge mapping X_c (Fundus 12D outer-training
    features) -> Y_c (GW-derived 62D barycentric pseudo-targets), selecting
    lambda via exact LOO on this class's training set only.

    Raises FeatureExtractionError for shape/size problems. Never accepts
    validation, T_test, or AIIMS data -- the caller is responsible for
    passing only this fold's class-specific outer-training set, exactly as
    class_conditional.run_class_conditional_gw already requires of its own
    caller.
    """
    X_c = np.asarray(X_c, dtype=np.float64)
    Y_c = np.asarray(Y_c, dtype=np.float64)

    if X_c.ndim != 2:
        raise FeatureExtractionError(f"class '{class_label}': X_c must be 2-D, got shape {X_c.shape}")
    if Y_c.ndim != 2:
        raise FeatureExtractionError(f"class '{class_label}': Y_c must be 2-D, got shape {Y_c.shape}")
    if X_c.shape[0] != Y_c.shape[0]:
        raise FeatureExtractionError(
            f"class '{class_label}': X_c has {X_c.shape[0]} samples but Y_c has {Y_c.shape[0]}"
        )
    if X_c.shape[0] < 2:
        raise FeatureExtractionError(f"class '{class_label}': need >=2 training samples for LOO, got {X_c.shape[0]}")
    if Y_c.shape[1] != 62:
        raise FeatureExtractionError(f"class '{class_label}': Y_c must be 62-D, got {Y_c.shape[1]}")
    if not np.all(np.isfinite(X_c)) or not np.all(np.isfinite(Y_c)):
        raise FeatureExtractionError(f"class '{class_label}': X_c/Y_c contain NaN/Inf")

    x_scaler = StandardScaler().fit(X_c)
    y_scaler = StandardScaler().fit(Y_c)
    X_std = x_scaler.transform(X_c)
    Y_std = y_scaler.transform(Y_c)

    selected_lambda, loo_scores = _select_lambda(X_std, Y_std)

    final_model = _fit_ridge_standardized(X_std, Y_std, selected_lambda)

    return ClassRidgeMapping(
        class_label=class_label,
        x_scaler=x_scaler,
        y_scaler=y_scaler,
        selected_lambda=selected_lambda,
        coef_=final_model.coef_.T,  # sklearn gives (n_targets, n_features); store as (n_features, n_targets)
        intercept_=final_model.intercept_,
        loo_scores=loo_scores,
    )
