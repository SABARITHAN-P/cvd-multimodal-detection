"""
Full six-metric OT confidence check for the per-modality combined-value method
(the one being presented in the review), averaged over all 25 folds.

Computes marginal_error, modality_mixing_score, sinkhorn_divergence, structure_score,
silhouette_score, plan_entropy on the baseline (no patient inserted) Fundus
Normal-vs-Abnormal OT solve, and separately on the Echo Normal-vs-Abnormal OT solve,
using the SAME unbalanced-OT settings (eps=0.01, reg_m=0.5) the actual classification
result (Accuracy 0.804, MCC 0.284) was computed with.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

import scripts.fundus_feature_search as fundus_search
from scripts.multimodal_fusion_experiment.fundus_rgb_combined import build_rgb_combined_raw
from src.utils.logger import get_logger

from scripts.ot_metrics_naive_bayes.gw_single_value_experiment import _load_echo_cohort
from scripts.ot_metrics_naive_bayes.ot_metrics import compute_all_metrics_unbalanced
from scripts.ot_metrics_naive_bayes.per_modality_combined_value_experiment import EPS, REG_M

logger = get_logger("ot_metrics_naive_bayes.per_modality_full_confidence")

N_REPEATS, N_FOLDS = 5, 5
OUT_PATH = REPO_ROOT / "outputs/evaluation/ot_metrics_naive_bayes_per_modality_combined/full_confidence_checks.csv"


def main():
    echo_normal, echo_abnormal = _load_echo_cohort()
    rows = []

    for repeat in range(N_REPEATS):
        for fold in range(N_FOLDS):
            train_ids, val_ids, y_train, y_val = fundus_search.load_fold_split(repeat, fold)
            id_to_label = dict(zip(train_ids, y_train))
            normal_train_ids = [p for p in train_ids if id_to_label[p] == 0]
            abnormal_train_ids = [p for p in train_ids if id_to_label[p] == 1]

            X_train, X_val, _ids = build_rgb_combined_raw(train_ids, val_ids, normal_train_ids, abnormal_train_ids)
            id_to_row = {p: i for i, p in enumerate(train_ids)}
            fundus_normal = X_train[[id_to_row[p] for p in normal_train_ids]]
            fundus_abnormal = X_train[[id_to_row[p] for p in abnormal_train_ids]]

            fundus_metrics = compute_all_metrics_unbalanced(fundus_normal, fundus_abnormal, eps=EPS, reg_m=REG_M).as_dict()
            echo_metrics = compute_all_metrics_unbalanced(echo_normal, echo_abnormal, eps=EPS, reg_m=REG_M).as_dict()

            row = {"repeat": repeat, "fold": fold}
            row.update({f"fundus_{k}": v for k, v in fundus_metrics.items()})
            row.update({f"echo_{k}": v for k, v in echo_metrics.items()})
            rows.append(row)
            logger.info(f"repeat={repeat} fold={fold} done")

    df = pd.DataFrame(rows)
    df.to_csv(OUT_PATH, index=False)

    metric_names = ["marginal_error", "modality_mixing_score", "sinkhorn_divergence", "structure_score", "silhouette_score", "plan_entropy"]
    logger.info("\n=== Fundus confidence check (mean over 25 folds) ===")
    for m in metric_names:
        logger.info(f"  {m}: {df[f'fundus_{m}'].mean():.4f}")
    logger.info("\n=== Echo confidence check (mean over 25 folds) ===")
    for m in metric_names:
        logger.info(f"  {m}: {df[f'echo_{m}'].mean():.4f}")
    logger.info(f"\nWritten to {OUT_PATH}")


if __name__ == "__main__":
    main()
