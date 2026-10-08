"""
Shared-latent-space class-divergence OT + Naive Bayes -- UNBALANCED OT + patient
up-weighting fix.

The plain-OT version (shared_latent_class_divergence_experiment.py) was fully
degenerate (MCC 0.0, always predicts Healthy): the tested patient's own
transport-cost contribution was diluted into insignificance by a 100+-point pool
where every point (including theirs) carries equal weight. Two fixes, applied
together, both already evidenced earlier in this project's work:
  1. Up-weight the tested patient's marginal mass (e.g. 15% of the total instead of
     an equal 1/n share) so the OT solve is actually forced to account for where
     they specifically go, not average them away.
  2. Use unbalanced entropic OT (reg_m) instead of balanced OT -- already shown
     (aiims_paired/ot_variants_diag.py, _diag_regm.py) to reach much lower, still-
     meaningful entropy than balanced OT at any eps/iteration setting.

Reuses shared_latent_class_divergence_experiment's PCA fitting and Echo latent
cohort builder unmodified; only the per-patient value extraction and confidence-
check OT solve change.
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

from scripts.ot_metrics_naive_bayes.ot_metrics import _plan_entropy, _structure_score
from scripts.ot_metrics_naive_bayes.shared_latent_class_divergence_experiment import (
    _build_echo_latent_cohort, _fit_echo_pca, _fit_fundus_pca, _project,
)

logger = get_logger("ot_metrics_naive_bayes.shared_latent_unbalanced_weighted")

EPS = 0.01
REG_M = 0.5
PATIENT_WEIGHT_FRACTION = 0.15
RESULTS_DIR = REPO_ROOT / "outputs/evaluation/ot_metrics_naive_bayes_shared_latent_unbalanced_weighted"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
PER_FOLD_PATH = RESULTS_DIR / "per_fold_metrics.csv"
SUMMARY_PATH = RESULTS_DIR / "summary_metrics.csv"
CONFIDENCE_LOG_PATH = RESULTS_DIR / "confidence_checks.csv"
N_REPEATS, N_FOLDS = 5, 5


def _own_transport_cost_weighted(point: np.ndarray, own_pool: np.ndarray, other_pool: np.ndarray) -> float:
    """Patient gets PATIENT_WEIGHT_FRACTION of the total mass; the rest of own_pool
    shares the remaining mass uniformly. Unbalanced Sinkhorn solves against other_pool
    (uniform marginal). Returns the patient's own row's transport-cost contribution."""
    pool_plus = np.vstack([own_pool, point[None, :]])
    n = len(pool_plus)
    mu = np.full(n, (1.0 - PATIENT_WEIGHT_FRACTION) / (n - 1))
    mu[-1] = PATIENT_WEIGHT_FRACTION
    m = len(other_pool)
    nu = np.full(m, 1.0 / m)
    C = cdist(pool_plus, other_pool, metric="euclidean")
    P = pot.unbalanced.sinkhorn_unbalanced(mu, nu, C, reg=EPS, reg_m=REG_M)
    i = n - 1
    return float(np.sum(P[i, :] * C[i, :]))


def _confidence_check(pool_normal: np.ndarray, pool_abnormal: np.ndarray) -> Dict[str, float]:
    n, m = len(pool_normal), len(pool_abnormal)
    mu, nu = np.full(n, 1.0 / n), np.full(m, 1.0 / m)
    C = cdist(pool_normal, pool_abnormal, metric="euclidean")
    P = pot.unbalanced.sinkhorn_unbalanced(mu, nu, C, reg=EPS, reg_m=REG_M)
    return {
        "plan_entropy": _plan_entropy(P),
        "structure_score": _structure_score(C, P),
        "pool_normal_size": n,
        "pool_abnormal_size": m,
    }


def run_one_fold(repeat: int, fold: int, fundus_scaler, fundus_pca, echo_normal_latent, echo_abnormal_latent):
    train_ids, val_ids, y_train, y_val = fundus_search.load_fold_split(repeat, fold)
    id_to_label = dict(zip(train_ids, y_train))
    normal_train_ids = [p for p in train_ids if id_to_label[p] == 0]
    abnormal_train_ids = [p for p in train_ids if id_to_label[p] == 1]

    X_train, X_val, _ids = build_rgb_combined_raw(train_ids, val_ids, normal_train_ids, abnormal_train_ids)
    id_to_row = {p: i for i, p in enumerate(train_ids)}

    fundus_normal_latent = np.stack([_project(X_train[id_to_row[p]], fundus_scaler, fundus_pca) for p in normal_train_ids])
    fundus_abnormal_latent = np.stack([_project(X_train[id_to_row[p]], fundus_scaler, fundus_pca) for p in abnormal_train_ids])

    pool_normal = np.vstack([fundus_normal_latent, echo_normal_latent])
    pool_abnormal = np.vstack([fundus_abnormal_latent, echo_abnormal_latent])

    confidence = _confidence_check(pool_normal, pool_abnormal)
    confidence.update({"repeat": repeat, "fold": fold})

    def _row_vals(pid, vec):
        v_normal = _own_transport_cost_weighted(vec, pool_normal, pool_abnormal)
        v_abnormal = _own_transport_cost_weighted(vec, pool_abnormal, pool_normal)
        return {"patient_id": pid, "value_if_normal": v_normal, "value_if_abnormal": v_abnormal}

    rows_train = []
    for pid in train_ids:
        vec = _project(X_train[id_to_row[pid]], fundus_scaler, fundus_pca)
        row = _row_vals(pid, vec)
        row["label"] = id_to_label[pid]
        rows_train.append(row)

    rows_val = []
    for i, pid in enumerate(val_ids):
        vec = _project(X_val[i], fundus_scaler, fundus_pca)
        row = _row_vals(pid, vec)
        row["label"] = y_val[i]
        rows_val.append(row)

    train_df, val_df = pd.DataFrame(rows_train), pd.DataFrame(rows_val)
    cols = ["value_if_normal", "value_if_abnormal"]
    clf = GaussianNB()
    clf.fit(train_df[cols].values, train_df["label"].values)
    p = clf.predict_proba(val_df[cols].values)[:, 1]
    y_pred = (p >= 0.5).astype(int)
    metrics, _confusion = compute_fold_metrics(val_df["label"].values, y_pred, p)
    records = [{"repeat": repeat, "fold": fold, "classifier": "weighted_unbalanced_transport_cost", **metrics}]
    return records, confidence


def main():
    fundus_scaler, fundus_pca = _fit_fundus_pca()
    echo_scaler, echo_pca = _fit_echo_pca()
    echo_normal_latent, echo_abnormal_latent = _build_echo_latent_cohort(echo_scaler, echo_pca)
    logger.info(f"Echo latent cohort: {len(echo_normal_latent)} Normal, {len(echo_abnormal_latent)} Abnormal")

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
            records, confidence = run_one_fold(repeat, fold, fundus_scaler, fundus_pca, echo_normal_latent, echo_abnormal_latent)
            all_records.extend(records)
            confidence_rows.append(confidence)
            pd.DataFrame(all_records).to_csv(PER_FOLD_PATH, index=False)
            pd.DataFrame(confidence_rows).to_csv(CONFIDENCE_LOG_PATH, index=False)

    per_fold_df = pd.DataFrame(all_records)
    summary_df = aggregate_metrics(per_fold_df, confidence_level=0.95)
    summary_df["non_degenerate"] = (summary_df["recall_mean"] >= 0.3) & (summary_df["specificity_mean"] >= 0.3)
    summary_df.to_csv(SUMMARY_PATH, index=False)

    confidence_df = pd.DataFrame(confidence_rows)
    max_entropy = float(np.log(confidence_df["pool_normal_size"].mean() * confidence_df["pool_abnormal_size"].mean()))
    logger.info(f"\nClassification result:\n{summary_df[['classifier', 'n_folds', 'accuracy_mean', 'accuracy_std', 'roc_auc_mean', 'mcc_mean', 'recall_mean', 'specificity_mean', 'non_degenerate']].to_string(index=False)}")
    logger.info(f"\nConfidence check (mean over {len(confidence_df)} folds): plan_entropy={confidence_df['plan_entropy'].mean():.4f} "
                f"({100*confidence_df['plan_entropy'].mean()/max_entropy:.1f}% of max={max_entropy:.4f}), "
                f"structure_score={confidence_df['structure_score'].mean():.4f}")
    logger.info(f"Summary written to {SUMMARY_PATH}; confidence checks written to {CONFIDENCE_LOG_PATH}")


if __name__ == "__main__":
    main()
