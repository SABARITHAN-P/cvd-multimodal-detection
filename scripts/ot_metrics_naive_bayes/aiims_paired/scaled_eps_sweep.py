"""
Epsilon sweep on the augmented-pool AIIMS joint OT computation, AFTER fixing the
Fundus/Echo scale+dimensionality imbalance (feature_scaling.standardize_and_balance).

Rationale: raw Fundus values (~1e-4) and Echo HIM values (~1e-1) differ ~100x in scale,
and Fundus's 108 dims vs Echo's 6 dims means Fundus would dominate the Euclidean cost
~18x from dimensionality alone even after fixing the scale. Both are fixed here by
z-scoring every feature over the combined pool, then dividing each modality's block by
sqrt(its own dimensionality) so each contributes equally in expectation. Once the
distances change scale this much, the old eps range (0.001-0.05, tuned for the RAW
feature scale) is no longer the right search range -- this sweep searches a much wider
range appropriate for standardized data.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))

from src.utils.logger import get_logger

from scripts.ot_metrics_naive_bayes.ot_metrics import compute_all_metrics
from scripts.ot_metrics_naive_bayes.aiims_paired.feature_scaling import standardize_and_balance
from scripts.ot_metrics_naive_bayes.aiims_paired.run_joint_experiment_augmented import (
    build_augmented_pools, build_real_joint_vectors,
)

logger = get_logger("ot_metrics_naive_bayes.scaled_eps_sweep")

EPS_VALUES = [2.0, 1.0, 0.5, 0.2, 0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001]


def main():
    real_joint, label_by_id = build_real_joint_vectors()
    real_normal_ids = [pid for pid in real_joint if label_by_id[pid] == 0]
    real_abnormal_ids = [pid for pid in real_joint if label_by_id[pid] == 1]
    synthetic_normal, synthetic_abnormal = build_augmented_pools()

    real_normal_matrix = np.stack([real_joint[pid] for pid in real_normal_ids])
    real_abnormal_matrix = np.stack([real_joint[pid] for pid in real_abnormal_ids])
    pool_normal_raw = np.vstack([synthetic_normal, real_normal_matrix])
    pool_abnormal_raw = np.vstack([synthetic_abnormal, real_abnormal_matrix])

    pool_normal_full, pool_abnormal_full = standardize_and_balance(pool_normal_raw, pool_abnormal_raw)
    normal_vec = pool_normal_full[len(synthetic_normal)]  # the real patient's row, post-scaling

    max_possible_entropy = float(np.log(len(pool_normal_full) * len(pool_abnormal_full)))
    logger.info(f"Pool sizes: Normal={len(pool_normal_full)}, Abnormal={len(pool_abnormal_full)}; "
                f"max possible plan_entropy = {max_possible_entropy:.4f}")
    typical_cost = float(np.median(np.linalg.norm(pool_normal_full[:, None, :] - pool_abnormal_full[None, :, :], axis=2)))
    logger.info(f"Median pairwise cost after scaling/balancing = {typical_cost:.4f} (for reference)")

    real_abnormal_rows = {pid: pool_abnormal_full[len(synthetic_abnormal) + i] for i, pid in enumerate(real_abnormal_ids)}

    rows = []
    for eps in EPS_VALUES:
        baseline = compute_all_metrics(pool_normal_full, pool_abnormal_full, eps=eps)

        mask = ~np.all(np.isclose(pool_normal_full, normal_vec[None, :]), axis=1)
        normal_moved_to_abnormal = compute_all_metrics(
            pool_normal_full[mask], np.vstack([pool_abnormal_full, normal_vec[None, :]]), eps=eps
        )

        abnormal_deltas = []
        for pid in real_abnormal_ids:
            vec = real_abnormal_rows[pid]
            mask_a = ~np.all(np.isclose(pool_abnormal_full, vec[None, :]), axis=1)
            moved = compute_all_metrics(np.vstack([pool_normal_full, vec[None, :]]), pool_abnormal_full[mask_a], eps=eps)
            abnormal_deltas.append(moved.plan_entropy - baseline.plan_entropy)

        rows.append({
            "eps": eps,
            "baseline_plan_entropy": baseline.plan_entropy,
            "pct_of_max_entropy": 100.0 * baseline.plan_entropy / max_possible_entropy,
            "normal_moved_to_abnormal_delta_entropy": normal_moved_to_abnormal.plan_entropy - baseline.plan_entropy,
            "mean_abnormal_moved_to_normal_delta_entropy": float(np.mean(abnormal_deltas)),
            "baseline_structure_score": baseline.structure_score,
        })
        logger.info(f"eps={eps}: {rows[-1]}")

    df = pd.DataFrame(rows)
    out_path = REPO_ROOT / "outputs/evaluation/ot_metrics_naive_bayes_aiims_joint_augmented/scaled_eps_sweep.csv"
    df.to_csv(out_path, index=False)
    logger.info("\n" + df.to_string(index=False))
    logger.info(f"Written to {out_path}")


if __name__ == "__main__":
    main()
