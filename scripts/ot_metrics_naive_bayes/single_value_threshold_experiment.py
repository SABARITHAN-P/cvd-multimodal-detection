"""
Single-value OT threshold + Naive Bayes -- final corrected design.

Per explicit supervisor clarification (final, confirmed version): Fundus and Echo
features are extracted separately; OT is run between the Healthy pool and the
Unhealthy pool (the "class divergence"); OT returns a SINGLE value per patient, used
as a threshold-style input to Naive Bayes -- not two separate [if_Normal, if_Abnormal]
numbers. That single value here is defined as:

    value = (patient's own OT transport cost when matched against the Healthy pool)
          - (patient's own OT transport cost when matched against the Unhealthy pool)

Negative => cheaper/closer match to Healthy => predict Healthy. Positive => predict
CVD. Gaussian Naive Bayes on this single number effectively learns the threshold.

Confidence checking uses ONLY plan_entropy and marginal_error (not all six metrics,
per explicit correction) on the baseline Healthy-pool-vs-Unhealthy-pool OT solve.

Reuses full_unpaired_joint_experiment's pool construction (cross-product background
pools, mean-Echo-profile per-patient vectors, standardize_and_balance) and unbalanced
OT (pot.unbalanced.sinkhorn_unbalanced), since both were already shown necessary for
any real signal (own_cost_no_latent_experiment.py).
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

logger = get_logger("ot_metrics_naive_bayes.single_value_threshold")

EPS = 0.01
REG_M = 0.5  # selected by the entropy/marginal_error tuning sweep -- see tune_reg_m.py
N_REPEATS, N_FOLDS = 5, 5
RESULTS_DIR = REPO_ROOT / "outputs/evaluation/ot_metrics_naive_bayes_single_value_threshold"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
PER_FOLD_PATH = RESULTS_DIR / "per_fold_metrics.csv"
SUMMARY_PATH = RESULTS_DIR / "summary_metrics.csv"
CONFIDENCE_LOG_PATH = RESULTS_DIR / "confidence_checks.csv"


def _solve_unbalanced(pool_a: np.ndarray, pool_b: np.ndarray, eps: float = EPS, reg_m: float = REG_M):
    n, m = len(pool_a), len(pool_b)
    mu, nu = np.full(n, 1.0 / n), np.full(m, 1.0 / m)
    C = cdist(pool_a, pool_b, metric="euclidean")
    P = pot.unbalanced.sinkhorn_unbalanced(mu, nu, C, reg=eps, reg_m=reg_m)
    return P, C


def _own_cost(point: np.ndarray, own_pool: np.ndarray, other_pool: np.ndarray) -> float:
    pool_plus = np.vstack([own_pool, point[None, :]])
    P, C = _solve_unbalanced(pool_plus, other_pool)
    i = len(pool_plus) - 1
    return float(np.sum(P[i, :] * C[i, :]))


def _plan_entropy(P: np.ndarray) -> float:
    p = P[P > 1e-300]
    return float(-np.sum(p * np.log(p)))


def _marginal_error(pool_a: np.ndarray, pool_b: np.ndarray, eps: float = EPS, reg_m: float = REG_M) -> Dict[str, float]:
    P, _C = _solve_unbalanced(pool_a, pool_b, eps, reg_m)
    n, m = len(pool_a), len(pool_b)
    row_err = float(np.max(np.abs(P.sum(axis=1) - 1.0 / n)))
    col_err = float(np.max(np.abs(P.sum(axis=0) - 1.0 / m)))
    return {"plan_entropy": _plan_entropy(P), "marginal_error": max(row_err, col_err)}


def run_one_fold(repeat: int, fold: int, echo_normal: np.ndarray, echo_abnormal: np.ndarray,
                  mean_echo_normal: np.ndarray, mean_echo_abnormal: np.ndarray) -> "tuple[List[Dict[str, Any]], Dict[str, Any]]":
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

    pool_normal_base, pool_abnormal_base = standardize_and_balance(pool_normal_raw, pool_abnormal_raw)
    confidence = _marginal_error(pool_normal_base, pool_abnormal_base)
    confidence.update({"repeat": repeat, "fold": fold})

    rows_train, rows_val = [], []
    for pid, vec in list(zip(train_ids, X_train)) + list(zip(val_ids, X_val)):
        label = id_to_label[pid] if pid in id_to_label else dict(zip(val_ids, y_val))[pid]
        vec_if_normal = np.concatenate([vec, mean_echo_normal])
        vec_if_abnormal = np.concatenate([vec, mean_echo_abnormal])

        pn, pa = standardize_and_balance(np.vstack([pool_normal_raw, vec_if_normal[None, :]]), pool_abnormal_raw)
        cost_to_healthy = _own_cost(pn[-1], pn[:-1], pa)

        pn2, pa2 = standardize_and_balance(pool_normal_raw, np.vstack([pool_abnormal_raw, vec_if_abnormal[None, :]]))
        cost_to_unhealthy = _own_cost(pa2[-1], pa2[:-1], pn2)

        value = cost_to_healthy - cost_to_unhealthy
        row = {"patient_id": pid, "label": label, "value": value}
        (rows_train if pid in id_to_label else rows_val).append(row)

    train_df, val_df = pd.DataFrame(rows_train), pd.DataFrame(rows_val)
    clf = GaussianNB()
    clf.fit(train_df[["value"]].values, train_df["label"].values)
    p = clf.predict_proba(val_df[["value"]].values)[:, 1]
    y_pred = (p >= 0.5).astype(int)
    metrics, _confusion = compute_fold_metrics(val_df["label"].values, y_pred, p)
    records = [{"repeat": repeat, "fold": fold, "classifier": "single_value_threshold", **metrics}]
    return records, confidence


def main():
    echo_normal, echo_abnormal = _load_echo_cohort()
    mean_echo_normal = echo_normal.mean(axis=0)
    mean_echo_abnormal = echo_abnormal.mean(axis=0)
    logger.info(f"Echo cohort: {len(echo_normal)} Normal, {len(echo_abnormal)} Abnormal; eps={EPS}, reg_m={REG_M}")

    done = set()
    all_records: List[Dict[str, Any]] = []
    confidence_rows: List[Dict[str, Any]] = []
    if PER_FOLD_PATH.exists():
        existing = pd.read_csv(PER_FOLD_PATH)
        done = set(zip(existing["repeat"], existing["fold"]))
        all_records = existing.to_dict("records")
        if CONFIDENCE_LOG_PATH.exists():
            confidence_rows = pd.read_csv(CONFIDENCE_LOG_PATH).to_dict("records")
        logger.info(f"Resuming: {len(done)} (repeat, fold) combos already completed.")

    for repeat in range(N_REPEATS):
        for fold in range(N_FOLDS):
            if (repeat, fold) in done:
                continue
            logger.info(f"=== repeat={repeat} fold={fold} ===")
            records, confidence = run_one_fold(repeat, fold, echo_normal, echo_abnormal, mean_echo_normal, mean_echo_abnormal)
            all_records.extend(records)
            confidence_rows.append(confidence)
            pd.DataFrame(all_records).to_csv(PER_FOLD_PATH, index=False)
            pd.DataFrame(confidence_rows).to_csv(CONFIDENCE_LOG_PATH, index=False)

    per_fold_df = pd.DataFrame(all_records)
    summary_df = aggregate_metrics(per_fold_df, confidence_level=0.95)
    summary_df["non_degenerate"] = (summary_df["recall_mean"] >= 0.3) & (summary_df["specificity_mean"] >= 0.3)
    summary_df.to_csv(SUMMARY_PATH, index=False)

    confidence_df = pd.DataFrame(confidence_rows)
    logger.info(f"\nClassification result:\n{summary_df[['classifier', 'n_folds', 'accuracy_mean', 'accuracy_std', 'roc_auc_mean', 'mcc_mean', 'recall_mean', 'specificity_mean', 'non_degenerate']].to_string(index=False)}")
    logger.info(f"\nConfidence check (mean over {len(confidence_df)} folds): plan_entropy={confidence_df['plan_entropy'].mean():.4f}, marginal_error={confidence_df['marginal_error'].mean():.4f}")
    logger.info(f"Summary written to {SUMMARY_PATH}; confidence checks written to {CONFIDENCE_LOG_PATH}")


if __name__ == "__main__":
    main()
