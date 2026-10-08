"""
Six OT diagnostic metrics, computed from a single pool-vs-pool entropic OT solve.

Reuses src.fusion.gw.solver._sinkhorn_log (the project's existing, unmodified log-domain
Sinkhorn solver for an arbitrary cost matrix and marginals) as the OT engine -- this is
plain entropic Optimal Transport between two point clouds, not Gromov-Wasserstein (no
cross-domain-cost-free constraint is needed here, since both pools live in the SAME
feature space already).

Every metric below operates on one POOL-vs-POOL comparison (e.g. Normal patients vs
Abnormal patients, within one modality). None of these are a single universally-fixed
formula from one specific paper except where noted; each is this experiment's own
concrete, documented operationalization of the named concept, per this project's
standing convention of flagging project-specific design choices explicitly.
"""
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict

import numpy as np
import ot as pot
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from src.fusion.gw.solver import _sinkhorn_log

DEFAULT_EPS = 0.05
MAX_ITER = 500
TOL = 1e-9

# Unbalanced-OT defaults, found by sweeping reg_m on the AIIMS joint pools: entropy
# keeps dropping as reg_m shrinks, but the per-patient separation signal collapses to
# exactly zero below ~0.2 (OT stops transporting meaningful mass at all -- a
# degenerate, not a genuinely confident, solution). reg_m=0.5 sits where entropy is
# already deep in the "good" range (<50% of its theoretical max) while the signal is
# still clearly alive.
UNBALANCED_DEFAULT_REG_M = 0.5


@dataclass(frozen=True)
class OTMetrics:
    marginal_error: float
    modality_mixing_score: float
    sinkhorn_divergence: float
    structure_score: float
    silhouette_score: float
    plan_entropy: float

    def as_dict(self) -> Dict[str, float]:
        return {
            "marginal_error": self.marginal_error,
            "modality_mixing_score": self.modality_mixing_score,
            "sinkhorn_divergence": self.sinkhorn_divergence,
            "structure_score": self.structure_score,
            "silhouette_score": self.silhouette_score,
            "plan_entropy": self.plan_entropy,
        }


def _solve_ot(pool_a: np.ndarray, pool_b: np.ndarray, eps: float = DEFAULT_EPS, max_iter: int = MAX_ITER):
    """Plain entropic OT between two point clouds (uniform marginals). Returns
    (P, C, row_marginal_error, col_marginal_error, ot_cost, converged)."""
    n, m = pool_a.shape[0], pool_b.shape[0]
    C = cdist(pool_a, pool_b, metric="euclidean")
    mu = np.full(n, 1.0 / n)
    nu = np.full(m, 1.0 / m)
    P, _n_iter, converged = _sinkhorn_log(C, mu, nu, eps, max_iter, TOL)

    row_err = float(np.max(np.abs(P.sum(axis=1) - mu)))
    col_err = float(np.max(np.abs(P.sum(axis=0) - nu)))
    ot_cost = float(np.sum(P * C))
    return P, C, row_err, col_err, ot_cost, converged


def _plan_entropy(P: np.ndarray) -> float:
    """H(P) = -sum P_ij log(P_ij), over strictly-positive entries only."""
    p = P[P > 1e-300]
    return float(-np.sum(p * np.log(p)))


def _sinkhorn_divergence(pool_a: np.ndarray, pool_b: np.ndarray, eps: float, max_iter: int = MAX_ITER) -> float:
    """Debiased Sinkhorn divergence (Genevay et al.): S(a,b) = OT(a,b) - 0.5*OT(a,a) -
    0.5*OT(b,b). Non-negative, zero iff the two point clouds are identical in
    distribution. Requires two extra self-comparison OT solves (each pool against
    itself, excluding the diagonal is not needed since this is a different sampling of
    the same empirical distribution, matching the standard definition)."""
    _, _, _, _, cost_ab, _c1 = _solve_ot(pool_a, pool_b, eps, max_iter)
    _, _, _, _, cost_aa, _c2 = _solve_ot(pool_a, pool_a, eps, max_iter)
    _, _, _, _, cost_bb, _c3 = _solve_ot(pool_b, pool_b, eps, max_iter)
    return float(cost_ab - 0.5 * cost_aa - 0.5 * cost_bb)


def _structure_score(C: np.ndarray, P: np.ndarray) -> float:
    """Whether the coupling respects the cost structure: Spearman correlation between
    flattened cost values and flattened coupling weights, negated (a good coupling
    assigns HIGH weight to LOW-cost pairs, so cost and weight should be anti-correlated;
    this score is defined so that higher = better structural agreement, in [-1, 1])."""
    rho, _p = spearmanr(C.flatten(), P.flatten())
    if np.isnan(rho):
        return 0.0
    return float(-rho)


def _modality_mixing_score(pool_a: np.ndarray, pool_b: np.ndarray, k: int = 5) -> float:
    """Neighbor-based mixing score (standard technique from single-cell/domain-adaptation
    batch-mixing diagnostics): for every point in the combined pool, what fraction of its
    k nearest neighbours belong to the OTHER group. 0 = perfectly separated groups
    (no mixing), 0.5 = fully intermixed groups (indistinguishable)."""
    combined = np.vstack([pool_a, pool_b])
    group = np.array([0] * len(pool_a) + [1] * len(pool_b))
    k_eff = min(k, len(combined) - 1)
    if k_eff < 1:
        return 0.0
    nbrs = NearestNeighbors(n_neighbors=k_eff + 1).fit(combined)
    _dist, idx = nbrs.kneighbors(combined)
    other_frac = []
    for i in range(len(combined)):
        neighbor_idx = idx[i, 1:]  # exclude self (first neighbor)
        other = np.mean(group[neighbor_idx] != group[i])
        other_frac.append(other)
    return float(np.mean(other_frac))


def _silhouette(pool_a: np.ndarray, pool_b: np.ndarray) -> float:
    """Standard scikit-learn silhouette score, using group identity (pool_a vs pool_b)
    as the cluster label. In [-1, 1]; higher = the two groups are more cleanly
    separated in this feature space."""
    combined = np.vstack([pool_a, pool_b])
    labels = np.array([0] * len(pool_a) + [1] * len(pool_b))
    if len(pool_a) < 2 or len(pool_b) < 2:
        return 0.0
    return float(silhouette_score(combined, labels))


def compute_all_metrics(pool_a: np.ndarray, pool_b: np.ndarray, eps: float = DEFAULT_EPS, max_iter: int = MAX_ITER) -> OTMetrics:
    """All six diagnostic metrics for ONE pool-vs-pool entropic OT comparison
    (e.g. Normal patients vs Abnormal patients, within one modality or, for the
    both-modality case, Fundus-side vs Echo-side)."""
    P, C, row_err, col_err, _cost, _converged = _solve_ot(pool_a, pool_b, eps, max_iter)
    return OTMetrics(
        marginal_error=max(row_err, col_err),
        modality_mixing_score=_modality_mixing_score(pool_a, pool_b),
        sinkhorn_divergence=_sinkhorn_divergence(pool_a, pool_b, eps, max_iter),
        structure_score=_structure_score(C, P),
        silhouette_score=_silhouette(pool_a, pool_b),
        plan_entropy=_plan_entropy(P),
    )


def _solve_unbalanced_ot(pool_a: np.ndarray, pool_b: np.ndarray, eps: float, reg_m: float):
    n, m = len(pool_a), len(pool_b)
    C = cdist(pool_a, pool_b, metric="euclidean")
    mu, nu = np.full(n, 1.0 / n), np.full(m, 1.0 / m)
    P = pot.unbalanced.sinkhorn_unbalanced(mu, nu, C, reg=eps, reg_m=reg_m)
    return P, C


def compute_all_metrics_unbalanced(
    pool_a: np.ndarray, pool_b: np.ndarray, eps: float = DEFAULT_EPS, reg_m: float = UNBALANCED_DEFAULT_REG_M,
) -> OTMetrics:
    """Same six diagnostics as compute_all_metrics, but from an UNBALANCED entropic OT
    solve (pot.unbalanced.sinkhorn_unbalanced) instead of the plain balanced Sinkhorn.
    Unbalanced OT relaxes the hard requirement that both pools' total mass match
    exactly (a KL penalty on the marginals, strength reg_m, instead) -- found
    empirically (AIIMS joint-pool reg_m sweep) to reach much lower, still-meaningful
    plan_entropy than balanced OT at any eps/iteration setting. marginal_error is
    naturally large here (unbalanced OT is not trying to satisfy the marginals
    exactly) -- that is expected, not a bug, and is itself a measure of how much mass
    the solve chose not to transport."""
    P, C = _solve_unbalanced_ot(pool_a, pool_b, eps, reg_m)
    row_err = float(np.max(np.abs(P.sum(axis=1) - 1.0 / len(pool_a))))
    col_err = float(np.max(np.abs(P.sum(axis=0) - 1.0 / len(pool_b))))

    def _unbalanced_cost(a, b):
        Pab, Cab = _solve_unbalanced_ot(a, b, eps, reg_m)
        return float(np.sum(Pab * Cab))

    cost_ab = float(np.sum(P * C))
    sinkhorn_div = cost_ab - 0.5 * _unbalanced_cost(pool_a, pool_a) - 0.5 * _unbalanced_cost(pool_b, pool_b)

    return OTMetrics(
        marginal_error=max(row_err, col_err),
        modality_mixing_score=_modality_mixing_score(pool_a, pool_b),
        sinkhorn_divergence=float(sinkhorn_div),
        structure_score=_structure_score(C, P),
        silhouette_score=_silhouette(pool_a, pool_b),
        plan_entropy=_plan_entropy(P),
    )
