"""
Class-Conditional GW + Ridge Echo-Space Mapping for the Topology Representation
=====================================================================================
New orchestration (parallel to src/fusion/gw/class_conditional.py, which is tied to
the frozen 12-D/62-D representations) for this experiment's rgb_combined /
topology-feature representations. Reuses, UNMODIFIED:
    - src.fusion.gw.solver.entropic_gw (the actual GW optimization)
    - src.fusion.gw.ridge_mapping.fit_class_ridge_mapping (the Ridge out-of-sample
      extension, including its internal StandardScaler -- part of the frozen
      Decision 021K GW/Ridge spec, not the classifier-stage "no scaling" constraint
      this experiment applies only to Classifier-A/B, see __init__.py)
Only new: cost_matrices.compute_euclidean_cost_matrix (the new C_X/C_Y for these
representations) and the barycentric pseudo-target formula generalized to 66-D
inline (the frozen pseudo_targets.py hardcodes Y.shape[1]==62).

COST NORMALIZATION: raw Euclidean costs in rgb_combined/topology feature space have
no guaranteed [0,1] scale (unlike the frozen EMD/HIM costs, which are naturally
bounded). Each cost matrix is divided by its own max before the GW solve, so the
solver's default eps (tuned against roughly-[0,1]-scaled costs) remains meaningful.
This is a standard OT preprocessing step, not a redefinition of the GW objective.
"""

from dataclasses import dataclass
from typing import Dict, List, Sequence

import numpy as np

from sklearn.preprocessing import StandardScaler

from src.core.exceptions import FeatureExtractionError
from src.fusion.gw.ridge_mapping import ClassRidgeMapping, _fit_ridge_standardized, _select_lambda
from src.fusion.gw.solver import GWResult, entropic_gw

from scripts.multimodal_fusion_experiment.cost_matrices import compute_euclidean_cost_matrix


def _fit_class_ridge_mapping_generic(class_label: str, X_c: np.ndarray, Y_c: np.ndarray) -> ClassRidgeMapping:
    """
    Same frozen Decision 021K math as src.fusion.gw.ridge_mapping
    .fit_class_ridge_mapping (identical StandardScaler -> exact-LOO
    lambda-grid selection -> final Ridge refit, reusing that module's own
    private helpers UNCHANGED), generalized only in that it does not assert
    Y_c.shape[1] == 62 -- that module's sole 66-D-incompatible check (every
    other line of its logic is already dimension-generic).
    """
    X_c = np.asarray(X_c, dtype=np.float64)
    Y_c = np.asarray(Y_c, dtype=np.float64)
    if X_c.ndim != 2 or Y_c.ndim != 2:
        raise FeatureExtractionError(f"class '{class_label}': X_c/Y_c must be 2-D; got {X_c.shape}, {Y_c.shape}")
    if X_c.shape[0] != Y_c.shape[0]:
        raise FeatureExtractionError(f"class '{class_label}': X_c has {X_c.shape[0]} samples but Y_c has {Y_c.shape[0]}")
    if X_c.shape[0] < 2:
        raise FeatureExtractionError(f"class '{class_label}': need >=2 training samples for LOO, got {X_c.shape[0]}")
    if not np.all(np.isfinite(X_c)) or not np.all(np.isfinite(Y_c)):
        raise FeatureExtractionError(f"class '{class_label}': X_c/Y_c contain NaN/Inf")

    x_scaler = StandardScaler().fit(X_c)
    y_scaler = StandardScaler().fit(Y_c)
    X_std = x_scaler.transform(X_c)
    Y_std = y_scaler.transform(Y_c)

    selected_lambda, loo_scores = _select_lambda(X_std, Y_std)
    final_model = _fit_ridge_standardized(X_std, Y_std, selected_lambda)

    return ClassRidgeMapping(
        class_label=class_label, x_scaler=x_scaler, y_scaler=y_scaler,
        selected_lambda=selected_lambda, coef_=final_model.coef_.T, intercept_=final_model.intercept_,
        loo_scores=loo_scores,
    )


def _normalize_cost(C: np.ndarray) -> np.ndarray:
    max_val = C.max()
    if max_val <= 0:
        raise FeatureExtractionError("Cost matrix has non-positive max; cannot normalize.")
    return C / max_val


def _barycentric_pseudo_targets(P: np.ndarray, Y: np.ndarray, mu: np.ndarray) -> np.ndarray:
    """Generic version of pseudo_targets.py's formula (that module hardcodes 62-D);
    identical math: y_hat_i = (1/mu_i) * sum_j P_ij * Y_j."""
    row_mass = P.sum(axis=1)
    if np.any(row_mass < 1e-12):
        raise FeatureExtractionError("Coupling has (near-)zero-mass row(s); cannot normalize.")
    if not np.allclose(row_mass, mu, atol=1e-4):
        raise FeatureExtractionError(
            f"Coupling row masses do not match mu (max dev {np.max(np.abs(row_mass - mu)):.3e})."
        )
    return (P / mu[:, None]) @ Y


@dataclass(frozen=True)
class ClassGWMappingOutput:
    class_label: str
    gw_result: GWResult
    ridge_mapping: ClassRidgeMapping


def fit_class_conditional_gw_mapping(
    class_label: str,
    fundus_train_ids: Sequence[str],
    fundus_train_X: np.ndarray,
    echo_target_ids: Sequence[str],
    echo_target_vectors: Dict[str, np.ndarray],
    eps: float = 0.01,
    outer_iters: int = 50,
    sinkhorn_iters: int = 200,
    marginal_tol: float = 1e-6,
) -> ClassGWMappingOutput:
    """
    Fits ONE class's GW coupling (Fundus training patients of this class vs
    the fixed Echo roster subset for this class) and the resulting Ridge
    out-of-sample mapping (Fundus rgb_combined -> estimated 66-D Echo
    topology space). `fundus_train_X` must be row-aligned with
    `fundus_train_ids` (this class's training patients only); no validation-
    fold or other-class patient may be passed in.
    """
    n = len(fundus_train_ids)
    m = len(echo_target_ids)
    if n < 2 or m < 2:
        raise FeatureExtractionError(f"class '{class_label}': need >=2 Fundus and >=2 Echo patients (got {n}, {m})")
    if fundus_train_X.shape[0] != n:
        raise FeatureExtractionError(f"fundus_train_X row count ({fundus_train_X.shape[0]}) != len(fundus_train_ids) ({n})")

    Y = np.stack([echo_target_vectors[pid] for pid in echo_target_ids])

    C_X = _normalize_cost(compute_euclidean_cost_matrix(fundus_train_X))
    C_Y = _normalize_cost(compute_euclidean_cost_matrix(Y))

    gw_result = entropic_gw(C_X, C_Y, eps=eps, outer_iters=outer_iters, sinkhorn_iters=sinkhorn_iters, marginal_tol=marginal_tol)
    if not gw_result.converged:
        raise FeatureExtractionError(
            f"class '{class_label}': GW did not converge (row_err={gw_result.row_marginal_error:.3e}, "
            f"col_err={gw_result.col_marginal_error:.3e}, degenerate={gw_result.degenerate})"
        )

    mu = np.full(n, 1.0 / n)
    pseudo_targets = _barycentric_pseudo_targets(gw_result.P, Y, mu)  # (n_train, 66)

    ridge_mapping = _fit_class_ridge_mapping_generic(class_label, fundus_train_X, pseudo_targets)
    return ClassGWMappingOutput(class_label=class_label, gw_result=gw_result, ridge_mapping=ridge_mapping)


def estimate_echo_vectors(
    normal_mapping: ClassGWMappingOutput, abnormal_mapping: ClassGWMappingOutput, fundus_X: np.ndarray,
) -> np.ndarray:
    """
    Returns the 132-D [Normal-mapped 66D, Abnormal-mapped 66D] concatenated
    estimated Echo-space representation for every row of `fundus_X` (mirrors
    Decision 022's "always include both class-conditional estimates" rule --
    the true label is never used to pick one).
    """
    y_normal = normal_mapping.ridge_mapping.predict(fundus_X)
    y_abnormal = abnormal_mapping.ridge_mapping.predict(fundus_X)
    return np.concatenate([y_normal, y_abnormal], axis=1)
