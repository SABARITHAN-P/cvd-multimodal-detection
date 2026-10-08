"""
Own-transport-cost + Naive Bayes, WITHOUT the shared-latent-space (PCA) step.

Isolates one variable: every "own transport cost" attempt so far used the shared
PCA latent space and was degenerate (plain OT: always Healthy; unbalanced OT +
patient up-weighting: always CVD, across weight 0.01-0.1). The one result that
DID work (silhouette_score, MCC 0.351) used raw, standardized+balanced concatenated
Fundus+Echo features with NO latent-space compression. This script tests whether
"own transport cost" specifically -- not the six confidence-check metrics -- behaves
differently once the latent-space step is removed, reusing full_unpaired_joint_
experiment's pool construction (cross-product background pools, mean-Echo-profile
per-patient vectors, standardize_and_balance) unmodified, swapping only the per-
patient value extracted from the OT solve.
"""
import sys
import warnings
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import ot as pot
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.naive_bayes import GaussianNB

warnings.filterwarnings("ignore")

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

import scripts.fundus_feature_search as fundus_search
from scripts.multimodal_fusion_experiment.fundus_rgb_combined import build_rgb_combined_raw
from src.evaluation.metrics import compute_fold_metrics
from src.evaluation.report import aggregate_metrics
from src.utils.logger import get_logger

from scripts.ot_metrics_naive_bayes.aiims_paired.feature_scaling import standardize_and_balance
from scripts.ot_metrics_naive_bayes.full_unpaired_joint_experiment import _cross_product_pool, _load_echo_cohort

logger = get_logger("ot_metrics_naive_bayes.own_cost_no_latent")

EPS = 0.01
REG_M = 0.5
N_REPEATS, N_FOLDS = 5, 5
RESULTS_DIR = REPO_ROOT / "outputs/evaluation/ot_metrics_naive_bayes_own_cost_no_latent"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
PER_FOLD_PATH = RESULTS_DIR / "per_fold_metrics.csv"
SUMMARY_PATH = RESULTS_DIR / "summary_metrics.csv"


def _own_transport_cost(point: np.ndarray, own_pool: np.ndarray, other_pool: np.ndarray) -> float:
    pool_plus = np.vstack([own_pool, point[None, :]])
    n, m = len(pool_plus), len(other_pool)
    mu, nu = np.full(n, 1.0 / n), np.full(m, 1.0 / m)
    C = cdist(pool_plus, other_pool, metric="euclidean")
    P = pot.unbalanced.sinkhorn_unbalanced(mu, nu, C, reg=EPS, reg_m=REG_M)
    i = n - 1
    return float(np.sum(P[i, :] * C[i, :]))


def run_one_fold(repeat: int, fold: int, echo_normal: np.ndarray, echo_abnormal: np.ndarray,
                  mean_echo_normal: np.ndarray, mean_echo_abnormal: np.ndarray) -> List[Dict[str, Any]]:
    train_ids, val_ids, y_train, y_val = fundus_search.load_fold_split(repeat, fold)
    id_to_label = dict(zip(train_ids, y_train))
    normal_train_ids = [p for p in train_ids if id_to_label[p] == 0]
    abnormal_train_ids = [p for p in train_ids if id_to_label[p] == 1]

    X_train, X_val, _ids = build_rgb_combined_raw(train_ids, val_ids, normal_train_ids, abnormal_train_ids)
    id_to_row = {p: i for i, p in enumerate(train_ids)}

    rng = np.random.RandomState(1000 * repeat + fold)
    fundus_normal_matrix = X_train[[id_to_row[p] for p in normal_train_ids]]
    fundus_abnormal_matrix = X_train[[id_to_row[p] for p in abnormal_train_ids]]
    pool_normal_raw = _cross_product_pool(fundus_normal_matrix, echo_normal, rng)
    pool_abnormal_raw = _cross_product_pool(fundus_abnormal_matrix, echo_abnormal, rng)

    rows_train, rows_val = [], []
    for pid, vec in list(zip(train_ids, X_train)) + list(zip(val_ids, X_val)):
        label = id_to_label[pid] if pid in id_to_label else dict(zip(val_ids, y_val))[pid]
        vec_if_normal = np.concatenate([vec, mean_echo_normal])
        vec_if_abnormal = np.concatenate([vec, mean_echo_abnormal])

        pool_normal_plus = np.vstack([pool_normal_raw, vec_if_normal[None, :]])
        pn, pa = standardize_and_balance(pool_normal_plus, pool_abnormal_raw)
        v_normal = _own_transport_cost(pn[-1], pn[:-1], pa)

        pool_abnormal_plus = np.vstack([pool_abnormal_raw, vec_if_abnormal[None, :]])
        pn2, pa2 = standardize_and_balance(pool_normal_raw, pool_abnormal_plus)
        v_abnormal = _own_transport_cost(pa2[-1], pa2[:-1], pn2)

        row = {"patient_id": pid, "label": label, "value_if_normal": v_normal, "value_if_abnormal": v_abnormal}
        (rows_train if pid in id_to_label else rows_val).append(row)

    train_df, val_df = pd.DataFrame(rows_train), pd.DataFrame(rows_val)
    cols = ["value_if_normal", "value_if_abnormal"]
    clf = GaussianNB()
    clf.fit(train_df[cols].values, train_df["label"].values)
    p = clf.predict_proba(val_df[cols].values)[:, 1]
    y_pred = (p >= 0.5).astype(int)
    metrics, _confusion = compute_fold_metrics(val_df["label"].values, y_pred, p)
    return [{"repeat": repeat, "fold": fold, "classifier": "own_transport_cost_no_latent", **metrics}]


def main():
    echo_normal, echo_abnormal = _load_echo_cohort()
    mean_echo_normal = echo_normal.mean(axis=0)
    mean_echo_abnormal = echo_abnormal.mean(axis=0)
    logger.info(f"Echo cohort: {len(echo_normal)} Normal, {len(echo_abnormal)} Abnormal")

    done = set()
    all_records: List[Dict[str, Any]] = []
    if PER_FOLD_PATH.exists():
        existing = pd.read_csv(PER_FOLD_PATH)
        done = set(zip(existing["repeat"], existing["fold"]))
        all_records = existing.to_dict("records")
        logger.info(f"Resuming: {len(done)} (repeat, fold) combos already completed.")

    for repeat in range(N_REPEATS):
        for fold in range(N_FOLDS):
            if (repeat, fold) in done:
                continue
            logger.info(f"=== repeat={repeat} fold={fold} ===")
            records = run_one_fold(repeat, fold, echo_normal, echo_abnormal, mean_echo_normal, mean_echo_abnormal)
            all_records.extend(records)
            pd.DataFrame(all_records).to_csv(PER_FOLD_PATH, index=False)

    per_fold_df = pd.DataFrame(all_records)
    summary_df = aggregate_metrics(per_fold_df, confidence_level=0.95)
    summary_df["non_degenerate"] = (summary_df["recall_mean"] >= 0.3) & (summary_df["specificity_mean"] >= 0.3)
    summary_df.to_csv(SUMMARY_PATH, index=False)
    logger.info("\n" + summary_df[["classifier", "n_folds", "accuracy_mean", "accuracy_std", "roc_auc_mean", "mcc_mean", "recall_mean", "specificity_mean", "non_degenerate"]].to_string(index=False))
    logger.info(f"Summary written to {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
