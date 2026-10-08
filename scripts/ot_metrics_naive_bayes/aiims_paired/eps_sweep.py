"""
Epsilon sweep on the augmented-pool AIIMS joint OT computation.

Per the supervisor's framing: plan_entropy measures how confident/sharp the OT
coupling is -- low entropy means OT found a clear Normal-vs-Abnormal match, high
entropy means the match is fuzzy/uninformative. The eps=0.05 default used everywhere
else in this project turned out to put plan_entropy almost exactly at its mathematical
maximum (ln(pool_normal_size * pool_abnormal_size)) for these pool sizes -- i.e. the
coupling is close to uniform, the least confident it could possibly be. This script
re-runs the SAME augmented pools (built once, reused) at several smaller eps values to
see whether a sharper (lower-entropy) OT solve also makes the Normal/Abnormal
separation found in run_joint_experiment_augmented.py clearer or not.

Reuses run_joint_experiment_augmented.build_real_joint_vectors / build_augmented_pools
unmodified; only the eps value passed into compute_all_metrics varies.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))

from src.utils.logger import get_logger

from scripts.ot_metrics_naive_bayes.ot_metrics import compute_all_metrics
from scripts.ot_metrics_naive_bayes.aiims_paired.run_joint_experiment_augmented import (
    build_augmented_pools, build_real_joint_vectors,
)

logger = get_logger("ot_metrics_naive_bayes.eps_sweep")

EPS_VALUES = [0.01, 0.009, 0.008, 0.007, 0.006, 0.005, 0.004, 0.003, 0.002]


def main():
    real_joint, label_by_id = build_real_joint_vectors()
    real_normal_ids = [pid for pid in real_joint if label_by_id[pid] == 0]
    real_abnormal_ids = [pid for pid in real_joint if label_by_id[pid] == 1]
    synthetic_normal, synthetic_abnormal = build_augmented_pools()

    real_normal_matrix = np.stack([real_joint[pid] for pid in real_normal_ids])
    real_abnormal_matrix = np.stack([real_joint[pid] for pid in real_abnormal_ids])
    pool_normal_full = np.vstack([synthetic_normal, real_normal_matrix])
    pool_abnormal_full = np.vstack([synthetic_abnormal, real_abnormal_matrix])
    max_possible_entropy = float(np.log(len(pool_normal_full) * len(pool_abnormal_full)))
    logger.info(f"Pool sizes: Normal={len(pool_normal_full)}, Abnormal={len(pool_abnormal_full)}; "
                f"max possible plan_entropy = ln(Normal*Abnormal) = {max_possible_entropy:.4f}")

    rows = []
    for eps in EPS_VALUES:
        baseline = compute_all_metrics(pool_normal_full, pool_abnormal_full, eps=eps)

        normal_vec = real_normal_matrix[0]
        mask = ~np.all(np.isclose(pool_normal_full, normal_vec[None, :]), axis=1)
        normal_moved_to_abnormal = compute_all_metrics(
            pool_normal_full[mask], np.vstack([pool_abnormal_full, normal_vec[None, :]]), eps=eps
        )

        abnormal_deltas = []
        for pid in real_abnormal_ids:
            vec = real_joint[pid]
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
    out_path = REPO_ROOT / "outputs/evaluation/ot_metrics_naive_bayes_aiims_joint_augmented/eps_sweep.csv"
    df.to_csv(out_path, index=False)
    logger.info("\n" + df.to_string(index=False))
    logger.info(f"Written to {out_path}")


if __name__ == "__main__":
    main()
