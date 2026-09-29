"""
Classical Entropic Gromov-Wasserstein Solver (log-domain Sinkhorn)
=====================================================================
Production implementation of the solver validated, on synthetic data only,
by the Decision 021I.1 and 021I.2 numerical proof-of-concept audits. NumPy
only -- no PyTorch/JAX/TensorFlow/POT/OTT, consistent with the project's
global no-deep-learning constraint (CLAUDE.md Section 2, "Constraint
Compliance").

Mathematical problem (entropic discrete Gromov-Wasserstein, squared loss):

    min_P  sum_{i,k,j,l} |C_X[i,k] - C_Y[j,l]|^2 * P[i,j] * P[k,l]
           + eps * KL(P || mu nu^T)
    s.t.   P >= 0, P @ 1_m = mu, P^T @ 1_n = nu

C_X is n x n, C_Y is m x m, P is n x m, mu in R^n / nu in R^m are
probability vectors.

GW gradient (Peyre, Cuturi & Solomon, "Gromov-Wasserstein Averaging of
Kernel and Distance Matrices", ICML 2016, Prop. 1 -- the same discrete
solver structure GENOT's own paper cites for its (QEOT) sub-problem):

    G(P) = c1 - 2 * C_X @ P @ C_Y^T
    c1   = (C_X**2 @ mu) outer 1_m  +  1_n outer (C_Y**2 @ nu)

Each outer iteration solves the linear entropic-OT sub-problem with cost
G(P) via a log-domain (dual-potential) Sinkhorn solver -- NOT the plain
scaling-vector form, which Decision 021I.1 showed can silently collapse to
a degenerate all-zero coupling at large cost scales while falsely reporting
convergence. The log-domain solver never exhibited that failure mode in
021I.1/021I.2 at any tested scale.

CRITICAL, project-mandated discipline (Decision 021J): this module does
NOT trust any inner or outer solver's own self-reported convergence flag.
`entropic_gw` always independently recomputes and returns the actual row/
column marginal errors, total mass, finiteness, non-negativity, and a
degeneracy check on the FINAL coupling, and reports a strict `converged`
verdict computed from those checks against the caller-supplied tolerance --
never from the solver's internal stopping criterion alone.
"""
from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from src.core.exceptions import FeatureExtractionError

DEFAULT_EPS = 0.01  # project value, Decision 021I -- NOT re-derived here
DEFAULT_MAX_SINKHORN_ITERS = 200  # verified sufficient at the realistic (~[0,1]) cost
                                    # scale for both Normal (62x40) and Abnormal
                                    # (15x64) production-sized regimes, Decision 021I.2
DEFAULT_OUTER_ITERS = 30
DEFAULT_MARGINAL_TOL = 1e-6  # project test convention established in Decision 021I.2


def _validate_cost(name: str, C: np.ndarray) -> np.ndarray:
    C = np.asarray(C, dtype=np.float64)
    if C.ndim != 2 or C.shape[0] != C.shape[1]:
        raise FeatureExtractionError(f"{name} must be square 2D; got shape {C.shape}")
    if not np.all(np.isfinite(C)):
        raise FeatureExtractionError(f"{name} contains NaN/Inf")
    if not np.allclose(C, C.T):
        raise FeatureExtractionError(f"{name} must be symmetric")
    if np.any(C < 0):
        raise FeatureExtractionError(f"{name} must be non-negative")
    return C


def _validate_marginal(name: str, w: Optional[np.ndarray], n: int) -> np.ndarray:
    if w is None:
        return np.full(n, 1.0 / n)
    w = np.asarray(w, dtype=np.float64)
    if w.shape != (n,):
        raise FeatureExtractionError(f"{name} must have shape ({n},); got {w.shape}")
    if not np.all(np.isfinite(w)) or np.any(w < 0):
        raise FeatureExtractionError(f"{name} must be finite and non-negative")
    if not np.isclose(w.sum(), 1.0, atol=1e-8):
        raise FeatureExtractionError(f"{name} must sum to 1; got {w.sum()}")
    return w


def _logsumexp(x: np.ndarray, axis: int) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    m_safe = np.where(np.isfinite(m), m, 0.0)
    s = np.sum(np.exp(x - m_safe), axis=axis, keepdims=True)
    return np.squeeze(m_safe + np.log(s), axis=axis)


def _sinkhorn_log(G: np.ndarray, mu: np.ndarray, nu: np.ndarray, eps: float,
                   max_iter: int, tol: float):
    n, m = G.shape
    log_mu, log_nu = np.log(mu), np.log(nu)
    f, g = np.zeros(n), np.zeros(m)
    n_iter, converged = 0, False
    for it in range(max_iter):
        n_iter = it + 1
        f_prev = f
        f = eps * log_mu - eps * _logsumexp((g[None, :] - G) / eps, axis=1)
        g = eps * log_nu - eps * _logsumexp((f[:, None] - G) / eps, axis=0)
        if np.max(np.abs(f - f_prev)) < tol * max(1.0, np.max(np.abs(f_prev))):
            converged = True
            break
    P = np.exp((f[:, None] + g[None, :] - G) / eps)
    return P, n_iter, converged


def _is_degenerate(P: np.ndarray) -> bool:
    """A coupling is degenerate if its total mass is ~0/non-finite or every
    entry is non-positive (the plain-Sinkhorn collapse mode found in
    Decision 021I.1)."""
    total = P.sum()
    if not np.isfinite(total) or total < 1e-12:
        return True
    if P.max() <= 0:
        return True
    return False


@dataclass(frozen=True)
class GWResult:
    """Result of one class-specific entropic GW solve.

    `converged` is the STRICT, independently-verified verdict (row/col
    marginal error <= tol, finite, non-negative, correct total mass,
    non-degenerate) -- it does NOT merely reflect an inner/outer solver's
    own self-reported flag (Decision 021J's explicit requirement).
    """

    P: np.ndarray
    row_marginal_error: float
    col_marginal_error: float
    total_mass: float
    min_P: float
    max_P: float
    finite: bool
    nonnegative: bool
    degenerate: bool
    converged: bool
    outer_iters_used: int
    gw_value: float
    eps: float
    marginal_tol: float


def entropic_gw(
    C_X: np.ndarray,
    C_Y: np.ndarray,
    mu: Optional[np.ndarray] = None,
    nu: Optional[np.ndarray] = None,
    eps: float = DEFAULT_EPS,
    outer_iters: int = DEFAULT_OUTER_ITERS,
    sinkhorn_iters: int = DEFAULT_MAX_SINKHORN_ITERS,
    sinkhorn_tol: float = 1e-9,
    marginal_tol: float = DEFAULT_MARGINAL_TOL,
) -> GWResult:
    """
    Solves the class-specific entropic GW problem for intra-domain costs
    C_X (n x n, Fundus side) and C_Y (m x m, Echo side), using uniform
    marginals unless explicitly overridden. Returns a GWResult whose
    `converged` field is computed by this function's own independent
    checks, never by trusting the inner Sinkhorn solver's self-reported
    flag (see module docstring).

    Raises FeatureExtractionError for any invalid C_X/C_Y/mu/nu input
    (non-square, asymmetric, negative, non-finite, or a marginal that does
    not sum to 1) -- never silently coerces or proceeds with an invalid
    coupling.
    """
    C_X = _validate_cost("C_X", C_X)
    C_Y = _validate_cost("C_Y", C_Y)
    n, m = C_X.shape[0], C_Y.shape[0]
    mu = _validate_marginal("mu", mu, n)
    nu = _validate_marginal("nu", nu, m)

    Cx2mu = (C_X ** 2) @ mu
    Cy2nu = (C_Y ** 2) @ nu
    c1 = np.outer(Cx2mu, np.ones(m)) + np.outer(np.ones(n), Cy2nu)

    P = np.outer(mu, nu)
    outer_iters_used = 0
    for it in range(outer_iters):
        outer_iters_used = it + 1
        G = c1 - 2.0 * (C_X @ P @ C_Y.T)
        P_new, _sink_iters, _sink_converged = _sinkhorn_log(
            G, mu, nu, eps, sinkhorn_iters, sinkhorn_tol
        )
        dP = float(np.max(np.abs(P_new - P)))
        P = P_new
        if dP < sinkhorn_tol:
            break

    row_err = float(np.max(np.abs(P.sum(axis=1) - mu)))
    col_err = float(np.max(np.abs(P.sum(axis=0) - nu)))
    total_mass = float(P.sum())
    finite = bool(np.all(np.isfinite(P)))
    nonneg = bool(P.min() >= -1e-12)
    degenerate = _is_degenerate(P)
    mass_ok = abs(total_mass - 1.0) <= 1e-8
    strict_converged = (
        finite and nonneg and mass_ok and (not degenerate)
        and row_err <= marginal_tol and col_err <= marginal_tol
    )
    gw_value = float(np.sum((c1 - 2.0 * (C_X @ P @ C_Y.T)) * P))

    return GWResult(
        P=P, row_marginal_error=row_err, col_marginal_error=col_err,
        total_mass=total_mass, min_P=float(P.min()), max_P=float(P.max()),
        finite=finite, nonnegative=nonneg, degenerate=degenerate,
        converged=strict_converged, outer_iters_used=outer_iters_used,
        gw_value=gw_value, eps=eps, marginal_tol=marginal_tol,
    )
