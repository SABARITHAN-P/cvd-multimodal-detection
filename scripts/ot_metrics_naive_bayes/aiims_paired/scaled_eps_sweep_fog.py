"""
Epsilon sweep on the augmented-pool AIIMS joint OT computation, using the richer 62-D
first-order+GLCM Echo representation (echo_firstorder_glcm_lookup / echo_features_
firstorder_glcm) instead of the earlier 6-D HIM vector, per explicit request to use
"all important first order statistics and GLCM" for Echo. Fundus stays the same
108-D raw rgb_combined vector. Both sides are standardized+balanced by dimensionality
exactly as in scaled_eps_sweep.py (feature_scaling.standardize_and_balance, now with
ECHO_DIM=62).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))

from src.utils.logger import get_logger

import scripts.fundus_feature_search as fundus_search
from scripts.echo_temporal_signal_experiment.patient_cohorts import load_two_view_cohort
from scripts.multimodal_fusion_experiment.fundus_rgb_combined import build_rgb_combined_raw
from scripts.ot_metrics_naive_bayes.echo_firstorder_glcm_lookup import load_fixed_echo_firstorder_glcm_vectors
from scripts.ot_metrics_naive_bayes.ot_metrics import compute_all_metrics
from scripts.ot_metrics_naive_bayes.aiims_paired.echo_features_firstorder_glcm import build_all_aiims_echo_vectors_fog
from scripts.ot_metrics_naive_bayes.aiims_paired.feature_scaling import standardize_and_balance
from scripts.ot_metrics_naive_bayes.aiims_paired.fundus_features import build_all_aiims_fundus_vectors
from scripts.ot_metrics_naive_bayes.aiims_paired.patient_crosswalk import MATCHED_PATIENTS

logger = get_logger("ot_metrics_naive_bayes.scaled_eps_sweep_fog")

SEED = 42
EPS_VALUES = [2.0, 1.0, 0.5, 0.2, 0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001]


def build_real_joint_vectors():
    echo_vectors = build_all_aiims_echo_vectors_fog()
    fundus_vectors, _names = build_all_aiims_fundus_vectors()
    label_by_id = {p.srm_id: p.label for p in MATCHED_PATIENTS}
    joint = {}
    for srm_id, echo_vec in echo_vectors.items():
        if srm_id not in fundus_vectors:
            continue
        joint[srm_id] = np.concatenate([fundus_vectors[srm_id], echo_vec])
    return joint, label_by_id


def build_synthetic_pool(label: int, rng: np.random.RandomState) -> np.ndarray:
    all_fundus_ids, _val, y_all, _y_val = fundus_search.load_fold_split(0, 0)
    all_fundus_ids = list(all_fundus_ids)
    id_to_label = dict(zip(all_fundus_ids, y_all))
    normal_fundus_ids = [p for p in all_fundus_ids if id_to_label[p] == 0]
    abnormal_fundus_ids = [p for p in all_fundus_ids if id_to_label[p] == 1]
    fundus_label_ids = normal_fundus_ids if label == 0 else abnormal_fundus_ids

    X_fundus, _val, _ids = build_rgb_combined_raw(all_fundus_ids, [], normal_fundus_ids, abnormal_fundus_ids)
    id_to_row = {p: i for i, p in enumerate(all_fundus_ids)}

    echo_vectors, _names = load_fixed_echo_firstorder_glcm_vectors()
    cohort = load_two_view_cohort()
    echo_label_ids = cohort.loc[cohort["label"] == label, "patient_id"].tolist()

    rows = []
    for fid in fundus_label_ids:
        echo_pick = echo_label_ids[rng.randint(len(echo_label_ids))]
        rows.append(np.concatenate([X_fundus[id_to_row[fid]], echo_vectors[echo_pick]]))
    return np.stack(rows)


def main():
    real_joint, label_by_id = build_real_joint_vectors()
    real_normal_ids = [p for p in real_joint if label_by_id[p] == 0]
    real_abnormal_ids = [p for p in real_joint if label_by_id[p] == 1]
    logger.info(f"Real AIIMS joint patients (62-D echo): {len(real_normal_ids)} Normal, {len(real_abnormal_ids)} Abnormal")

    rng = np.random.RandomState(SEED)
    synthetic_normal = build_synthetic_pool(0, rng)
    synthetic_abnormal = build_synthetic_pool(1, rng)
    logger.info(f"Synthetic pool sizes: Normal={len(synthetic_normal)}, Abnormal={len(synthetic_abnormal)}")

    real_normal_matrix = np.stack([real_joint[p] for p in real_normal_ids])
    real_abnormal_matrix = np.stack([real_joint[p] for p in real_abnormal_ids])
    pool_normal_raw = np.vstack([synthetic_normal, real_normal_matrix])
    pool_abnormal_raw = np.vstack([synthetic_abnormal, real_abnormal_matrix])

    pool_normal_full, pool_abnormal_full = standardize_and_balance(pool_normal_raw, pool_abnormal_raw)
    normal_vec = pool_normal_full[len(synthetic_normal)]
    real_abnormal_rows = {p: pool_abnormal_full[len(synthetic_abnormal) + i] for i, p in enumerate(real_abnormal_ids)}

    max_possible_entropy = float(np.log(len(pool_normal_full) * len(pool_abnormal_full)))
    logger.info(f"Pool sizes: Normal={len(pool_normal_full)}, Abnormal={len(pool_abnormal_full)}; max entropy={max_possible_entropy:.4f}")

    rows = []
    for eps in EPS_VALUES:
        baseline = compute_all_metrics(pool_normal_full, pool_abnormal_full, eps=eps)

        mask = ~np.all(np.isclose(pool_normal_full, normal_vec[None, :]), axis=1)
        normal_moved = compute_all_metrics(pool_normal_full[mask], np.vstack([pool_abnormal_full, normal_vec[None, :]]), eps=eps)

        deltas = []
        for pid in real_abnormal_ids:
            vec = real_abnormal_rows[pid]
            mask_a = ~np.all(np.isclose(pool_abnormal_full, vec[None, :]), axis=1)
            moved = compute_all_metrics(np.vstack([pool_normal_full, vec[None, :]]), pool_abnormal_full[mask_a], eps=eps)
            deltas.append(moved.plan_entropy - baseline.plan_entropy)

        rows.append({
            "eps": eps,
            "baseline_plan_entropy": baseline.plan_entropy,
            "pct_of_max_entropy": 100.0 * baseline.plan_entropy / max_possible_entropy,
            "normal_moved_to_abnormal_delta_entropy": normal_moved.plan_entropy - baseline.plan_entropy,
            "mean_abnormal_moved_to_normal_delta_entropy": float(np.mean(deltas)),
            "baseline_structure_score": baseline.structure_score,
        })
        logger.info(f"eps={eps}: {rows[-1]}")

    df = pd.DataFrame(rows)
    out_path = REPO_ROOT / "outputs/evaluation/ot_metrics_naive_bayes_aiims_joint_augmented/scaled_eps_sweep_fog.csv"
    df.to_csv(out_path, index=False)
    logger.info("\n" + df.to_string(index=False))
    logger.info(f"Written to {out_path}")


if __name__ == "__main__":
    main()
