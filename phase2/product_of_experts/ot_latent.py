"""
Per-modality unbalanced OT -> shared 2-D "transport-evidence" latent space.

Each modality is handled SEPARATELY (no cross-modal matching, no Gromov-Wasserstein).
For a patient x of modality m, with that modality's own Normal pool N and Abnormal pool A
(training fold only):

    c_N(x) = transport cost of x when x is placed in the Normal pool and the pool is
             transported onto the Abnormal pool            (cost of "being normal")
    c_A(x) = transport cost of x when x is placed in the Abnormal pool and that pool is
             transported onto the Normal pool              (cost of "being abnormal")

The latent code is z_m(x) = (c_N, c_A).  Both modalities map into the same 2-D space whose
axes have the same meaning (cost under each class hypothesis), so experts from different
modalities can be fused there.  Costs are standardised per modality with training-fold
statistics only.

Solver: unbalanced entropic Sinkhorn (eps=0.01, reg_m=0.5, Euclidean cost, uniform mass),
the same setting as the Phase-1 per-modality experiments.  A plain numpy implementation is
used so that the code does not depend on the POT compiled extension.
"""
from typing import Tuple

import numpy as np
from scipy.spatial.distance import cdist

EPS = 0.01
REG_M = 0.5


def sinkhorn_unbalanced(a: np.ndarray, b: np.ndarray, M: np.ndarray, reg: float = EPS,
                        reg_m: float = REG_M, n_iter: int = 1000, tol: float = 1e-6) -> np.ndarray:
    """Scaling-form unbalanced Sinkhorn (KL-relaxed marginals), same as POT's sinkhorn_unbalanced."""
    K = np.exp(-M / reg) * (a[:, None] * b[None, :])
    fi = reg_m / (reg_m + reg)
    u = np.ones(M.shape[0])
    v = np.ones(M.shape[1])
    for _ in range(n_iter):
        u_prev, v_prev = u, v
        u = (a / (K @ v)) ** fi
        v = (b / (K.T @ u)) ** fi
        err_u = np.max(np.abs(u - u_prev)) / max(np.max(np.abs(u)), np.max(np.abs(u_prev)), 1.0)
        err_v = np.max(np.abs(v - v_prev)) / max(np.max(np.abs(v)), np.max(np.abs(v_prev)), 1.0)
        if 0.5 * (err_u + err_v) < tol:
            break
    return u[:, None] * K * v[None, :]


def _inserted_cost(point: np.ndarray, own_pool: np.ndarray, other_pool: np.ndarray) -> float:
    """Transport cost carried by `point` once it is appended to own_pool and own_pool -> other_pool."""
    pool = np.vstack([own_pool, point[None, :]])
    n, m = len(pool), len(other_pool)
    C = cdist(pool, other_pool, metric="euclidean")
    P = sinkhorn_unbalanced(np.full(n, 1.0 / n), np.full(m, 1.0 / m), C)
    return float(np.sum(P[-1] * C[-1]))


def evidence(point: np.ndarray, pool_n: np.ndarray, pool_a: np.ndarray) -> Tuple[float, float]:
    """(c_N, c_A) for one point against fixed Normal / Abnormal pools."""
    return _inserted_cost(point, pool_n, pool_a), _inserted_cost(point, pool_a, pool_n)


def latent_codes(X_train: np.ndarray, y_train: np.ndarray, X_eval: np.ndarray
                 ) -> Tuple[np.ndarray, np.ndarray]:
    """Latent codes for training patients (leave-one-out: a patient is removed from its own
    pool before being re-inserted, so it never transports against itself) and for evaluation
    patients.  Returns (Z_train, Z_eval), each (n, 2), standardised with training statistics.
    """
    idx_n = np.where(y_train == 0)[0]
    idx_a = np.where(y_train == 1)[0]
    pool_n, pool_a = X_train[idx_n], X_train[idx_a]

    Z_train = np.zeros((len(X_train), 2))
    for i, x in enumerate(X_train):
        if y_train[i] == 0:
            pn = X_train[idx_n[idx_n != i]]
            pa = pool_a
        else:
            pn = pool_n
            pa = X_train[idx_a[idx_a != i]]
        Z_train[i] = evidence(x, pn, pa)

    Z_eval = np.array([evidence(x, pool_n, pool_a) for x in X_eval]).reshape(len(X_eval), 2)

    mu, sd = Z_train.mean(axis=0), Z_train.std(axis=0) + 1e-12
    return (Z_train - mu) / sd, (Z_eval - mu) / sd
