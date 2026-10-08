"""
Trying OTHER OT formulations (not just epsilon/iteration tuning) to see if any gives a
genuinely lower, reliable entropy + stronger separation on the augmented AIIMS pools:

  A) Exact (unregularized) OT -- ot.emd. No entropic smoothing at all, so plan entropy
     should be close to its theoretical minimum by construction (a sparse/vertex
     solution). Tests whether abandoning the entropic formulation entirely satisfies
     the "low entropy = good OT" criterion directly.
  B) Unbalanced Sinkhorn OT -- ot.unbalanced.sinkhorn_unbalanced. Relaxes the hard
     requirement that both pools' total mass match exactly (a KL penalty on the
     marginals instead), which can let the coupling concentrate more confidently on
     genuinely close pairs instead of being forced to spread mass to satisfy an exact
     marginal constraint.
  C) Squared Euclidean cost instead of plain Euclidean, at the already-reliable
     eps=0.01 (changes the coupling's geometry -- quadratic cost is the standard
     choice for Wasserstein-2, plain Euclidean is Wasserstein-1-like).
  D) A much larger synthetic background pool (5x more same-label draws per class),
     to see whether a bigger, more populated background changes the SAME-eps entropy
     reading (since plan_entropy's own ceiling is ln(pool_a_size * pool_b_size) --
     testing whether a larger pool, properly balanced by sampling rather than just a
     single assignment, changes the relative entropy level, not just the ceiling).

Uses the installed POT library (pip install POT) for (A) and (B); (C) and (D) reuse
this project's own ot_metrics.py machinery.
"""
import sys
from pathlib import Path

import numpy as np
import ot as pot

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))

from scipy.spatial.distance import cdist

from scripts.ot_metrics_naive_bayes.ot_metrics import _plan_entropy, _structure_score, compute_all_metrics
from scripts.ot_metrics_naive_bayes.aiims_paired.feature_scaling import standardize_and_balance
from scripts.ot_metrics_naive_bayes.aiims_paired.scaled_eps_sweep_fog import build_real_joint_vectors, build_synthetic_pool

BEST_EPS = 0.01


def build_pools(n_synthetic_draws: int = 1):
    real_joint, label_by_id = build_real_joint_vectors()
    real_normal_ids = [p for p in real_joint if label_by_id[p] == 0]
    real_abnormal_ids = [p for p in real_joint if label_by_id[p] == 1]

    synthetic_normal_parts, synthetic_abnormal_parts = [], []
    for draw in range(n_synthetic_draws):
        rng = np.random.RandomState(42 + draw)
        synthetic_normal_parts.append(build_synthetic_pool(0, rng))
        synthetic_abnormal_parts.append(build_synthetic_pool(1, rng))
    synthetic_normal = np.vstack(synthetic_normal_parts)
    synthetic_abnormal = np.vstack(synthetic_abnormal_parts)

    real_normal_matrix = np.stack([real_joint[p] for p in real_normal_ids])
    real_abnormal_matrix = np.stack([real_joint[p] for p in real_abnormal_ids])
    pool_normal_raw = np.vstack([synthetic_normal, real_normal_matrix])
    pool_abnormal_raw = np.vstack([synthetic_abnormal, real_abnormal_matrix])
    pool_normal_full, pool_abnormal_full = standardize_and_balance(pool_normal_raw, pool_abnormal_raw)
    normal_vec = pool_normal_full[len(synthetic_normal)]
    real_abnormal_rows = {p: pool_abnormal_full[len(synthetic_abnormal) + i] for i, p in enumerate(real_abnormal_ids)}
    return pool_normal_full, pool_abnormal_full, normal_vec, real_abnormal_ids, real_abnormal_rows


def report(label, pool_normal, pool_abnormal, normal_vec, real_abnormal_ids, real_abnormal_rows, metric_fn):
    """metric_fn(pool_a, pool_b) -> (P, cost_matrix) for any OT variant."""
    max_entropy = float(np.log(len(pool_normal) * len(pool_abnormal)))
    P, C = metric_fn(pool_normal, pool_abnormal)
    baseline_entropy = _plan_entropy(P)
    baseline_structure = _structure_score(C, P)

    mask = ~np.all(np.isclose(pool_normal, normal_vec[None, :]), axis=1)
    pool_normal_moved = pool_normal[mask]
    pool_abnormal_moved = np.vstack([pool_abnormal, normal_vec[None, :]])
    P2, _C2 = metric_fn(pool_normal_moved, pool_abnormal_moved)
    normal_delta = _plan_entropy(P2) - baseline_entropy

    deltas = []
    for pid in real_abnormal_ids:
        vec = real_abnormal_rows[pid]
        mask_a = ~np.all(np.isclose(pool_abnormal, vec[None, :]), axis=1)
        Pa, _Ca = metric_fn(np.vstack([pool_normal, vec[None, :]]), pool_abnormal[mask_a])
        deltas.append(_plan_entropy(Pa) - baseline_entropy)

    print(f"[{label}] entropy={baseline_entropy:.4f} ({100*baseline_entropy/max_entropy:.1f}% of max={max_entropy:.4f}), "
          f"structure={baseline_structure:.4f}, normal_moved_delta={normal_delta:+.4f}, mean_abnormal_moved_delta={np.mean(deltas):+.4f}")


def exact_ot(pool_a, pool_b):
    n, m = len(pool_a), len(pool_b)
    C = cdist(pool_a, pool_b, metric="euclidean")
    mu, nu = np.full(n, 1.0 / n), np.full(m, 1.0 / m)
    P = pot.emd(mu, nu, C)
    return P, C


def unbalanced_ot(reg_m: float):
    def fn(pool_a, pool_b):
        n, m = len(pool_a), len(pool_b)
        C = cdist(pool_a, pool_b, metric="euclidean")
        mu, nu = np.full(n, 1.0 / n), np.full(m, 1.0 / m)
        P = pot.unbalanced.sinkhorn_unbalanced(mu, nu, C, reg=BEST_EPS, reg_m=reg_m)
        return P, C
    return fn


def squared_euclidean_entropic(eps: float):
    def fn(pool_a, pool_b):
        n, m = len(pool_a), len(pool_b)
        C = cdist(pool_a, pool_b, metric="sqeuclidean")
        mu, nu = np.full(n, 1.0 / n), np.full(m, 1.0 / m)
        P = pot.sinkhorn(mu, nu, C, reg=eps, numItermax=2000)
        return P, C
    return fn


def main():
    print("=== (A) Exact OT (no entropic regularization) ===")
    pool_normal, pool_abnormal, normal_vec, real_abnormal_ids, real_abnormal_rows = build_pools(n_synthetic_draws=1)
    report("exact_ot", pool_normal, pool_abnormal, normal_vec, real_abnormal_ids, real_abnormal_rows, exact_ot)

    print("\n=== (B) Unbalanced Sinkhorn OT, varying reg_m (marginal relaxation) ===")
    for reg_m in [10.0, 1.0, 0.1, 0.01]:
        report(f"unbalanced_reg_m={reg_m}", pool_normal, pool_abnormal, normal_vec, real_abnormal_ids, real_abnormal_rows, unbalanced_ot(reg_m))

    print("\n=== (C) Squared Euclidean cost, entropic Sinkhorn (POT), eps=0.01 ===")
    report("sqeuclidean_eps=0.01", pool_normal, pool_abnormal, normal_vec, real_abnormal_ids, real_abnormal_rows, squared_euclidean_entropic(0.01))
    for eps in [0.1, 0.5, 1.0]:
        report(f"sqeuclidean_eps={eps}", pool_normal, pool_abnormal, normal_vec, real_abnormal_ids, real_abnormal_rows, squared_euclidean_entropic(eps))

    print("\n=== (D) 5x larger synthetic background pool, same eps=0.01 entropic Sinkhorn ===")
    pool_normal_big, pool_abnormal_big, normal_vec_big, real_abnormal_ids_big, real_abnormal_rows_big = build_pools(n_synthetic_draws=5)

    def entropic_eps01(pool_a, pool_b):
        n, m = len(pool_a), len(pool_b)
        C = cdist(pool_a, pool_b, metric="euclidean")
        mu, nu = np.full(n, 1.0 / n), np.full(m, 1.0 / m)
        P = pot.sinkhorn(mu, nu, C, reg=0.01, numItermax=2000)
        return P, C

    report("5x_pool_eps=0.01", pool_normal_big, pool_abnormal_big, normal_vec_big, real_abnormal_ids_big, real_abnormal_rows_big, entropic_eps01)


if __name__ == "__main__":
    main()
