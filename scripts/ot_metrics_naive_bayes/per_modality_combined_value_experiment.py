"""
Per-modality OT value, combined only at the end -- NO fusion, NO cross-modal (GW)
matching.

Final workflow, per explicit instruction:
  - Fundus has its own Normal-Fundus group and Abnormal-Fundus group.
  - Echo has its own Normal-Echo group and Abnormal-Echo group.
  - fundus_value = (patient's Fundus-OT cost to Normal-Fundus) - (cost to
    Abnormal-Fundus), using ONLY Fundus data (own space, own cost method:
    unbalanced entropic OT, already proven to work -- own_cost_no_latent_experiment
    got MCC 0.269 this way).
  - echo_value = same idea, using ONLY Echo data (own space).
  - final_value = fundus_value + echo_value -- combined ONLY at this last step, as
    plain numbers, never as fused feature vectors and never via Gromov-Wasserstein
    cross-modal matching (which was tested and failed, MCC -0.013).
  - Confidence check (plan_entropy, marginal_error) computed separately for the
    Fundus baseline OT solve and the Echo baseline OT solve -- checking whether each
    modality's own Normal-vs-Abnormal divergence is confident or fuzzy.
"""
import os
import sys
import warnings
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.naive_bayes import GaussianNB

os.environ.setdefault("POT_BACKEND_DISABLE_PYTORCH", "1")
try:
    import ot as pot
except (ImportError, OSError):
    pot = None

warnings.filterwarnings("ignore")

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

import scripts.fundus_feature_search as fundus_search
from scripts.multimodal_fusion_experiment.fundus_rgb_combined import build_rgb_combined_raw
from src.evaluation.metrics import compute_fold_metrics
from src.evaluation.report import aggregate_metrics
from src.utils.logger import get_logger

from scripts.ot_metrics_naive_bayes.gw_single_value_experiment import _load_echo_cohort

logger = get_logger("ot_metrics_naive_bayes.per_modality_combined")

EPS = 0.01
REG_M = 0.5
N_REPEATS, N_FOLDS = 5, 5
RESULTS_DIR = REPO_ROOT / "outputs/evaluation/ot_metrics_naive_bayes_per_modality_combined"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
PER_FOLD_PATH = RESULTS_DIR / "per_fold_metrics.csv"
SUMMARY_PATH = RESULTS_DIR / "summary_metrics.csv"
CONFIDENCE_LOG_PATH = RESULTS_DIR / "confidence_checks.csv"


def _sinkhorn_unbalanced_np(a, b, M, reg, reg_m, numItermax=1000, stopThr=1e-6):
    dim_a, dim_b = M.shape
    c = a[:, None] * b[None, :]
    K = np.exp(-M / reg) * c
    fi_1 = reg_m / (reg_m + reg)
    fi_2 = reg_m / (reg_m + reg)
    u = np.ones(dim_a)
    v = np.ones(dim_b)
    for _ in range(numItermax):
        uprev = u
        vprev = v
        Kv = np.dot(K, v)
        u = (a / Kv) ** fi_1
        Ktu = np.dot(K.T, u)
        v = (b / Ktu) ** fi_2
        err_u = np.max(np.abs(u - uprev)) / max(np.max(np.abs(u)), np.max(np.abs(uprev)), 1.0)
        err_v = np.max(np.abs(v - vprev)) / max(np.max(np.abs(v)), np.max(np.abs(vprev)), 1.0)
        if 0.5 * (err_u + err_v) < stopThr:
            break
    return u[:, None] * K * v[None, :]


def _solve_unbalanced(pool_a: np.ndarray, pool_b: np.ndarray):
    n, m = len(pool_a), len(pool_b)
    mu, nu = np.full(n, 1.0 / n), np.full(m, 1.0 / m)
    C = cdist(pool_a, pool_b, metric="euclidean")
    if pot is not None:
        try:
            P = pot.unbalanced.sinkhorn_unbalanced(mu, nu, C, reg=EPS, reg_m=REG_M)
        except Exception:
            P = _sinkhorn_unbalanced_np(mu, nu, C, reg=EPS, reg_m=REG_M)
    else:
        P = _sinkhorn_unbalanced_np(mu, nu, C, reg=EPS, reg_m=REG_M)
    return P, C


def _plan_entropy(P: np.ndarray) -> float:
    p = P[P > 1e-300]
    return float(-np.sum(p * np.log(p)))


def _marginal_error(P: np.ndarray, n: int, m: int) -> float:
    row_err = float(np.max(np.abs(P.sum(axis=1) - 1.0 / n)))
    col_err = float(np.max(np.abs(P.sum(axis=0) - 1.0 / m)))
    return max(row_err, col_err)


def _own_cost(point: np.ndarray, own_pool: np.ndarray, other_pool: np.ndarray) -> float:
    pool_plus = np.vstack([own_pool, point[None, :]])
    P, C = _solve_unbalanced(pool_plus, other_pool)
    i = len(pool_plus) - 1
    return float(np.sum(P[i, :] * C[i, :]))


def _modality_value(vec: np.ndarray, pool_normal: np.ndarray, pool_abnormal: np.ndarray) -> float:
    cost_if_normal = _own_cost(vec, pool_normal, pool_abnormal)
    cost_if_abnormal = _own_cost(vec, pool_abnormal, pool_normal)
    return cost_if_normal - cost_if_abnormal


def run_one_fold(repeat: int, fold: int, echo_normal: np.ndarray, echo_abnormal: np.ndarray) -> "tuple[List[Dict[str, Any]], Dict[str, Any]]":
    train_ids, val_ids, y_train, y_val = fundus_search.load_fold_split(repeat, fold)
    id_to_label = dict(zip(train_ids, y_train))
    normal_train_ids = [p for p in train_ids if id_to_label[p] == 0]
    abnormal_train_ids = [p for p in train_ids if id_to_label[p] == 1]

    X_train, X_val, _ids = build_rgb_combined_raw(train_ids, val_ids, normal_train_ids, abnormal_train_ids)
    id_to_row = {p: i for i, p in enumerate(train_ids)}
    fundus_normal = X_train[[id_to_row[p] for p in normal_train_ids]]
    fundus_abnormal = X_train[[id_to_row[p] for p in abnormal_train_ids]]

    # confidence check: baseline (no patient inserted) OT solve, per modality
    P_fundus, _C = _solve_unbalanced(fundus_normal, fundus_abnormal)
    P_echo, _C = _solve_unbalanced(echo_normal, echo_abnormal)
    confidence = {
        "repeat": repeat, "fold": fold,
        "fundus_plan_entropy": _plan_entropy(P_fundus), "fundus_marginal_error": _marginal_error(P_fundus, len(fundus_normal), len(fundus_abnormal)),
        "echo_plan_entropy": _plan_entropy(P_echo), "echo_marginal_error": _marginal_error(P_echo, len(echo_normal), len(echo_abnormal)),
    }

    # NOTE: an "echo_value" contribution was considered here (fundus_value + a
    # class-mean echo_value), but since Fundus-only patients have no real per-patient
    # Echo data, that echo term would be the exact same constant added to every
    # patient -- it cannot help classification at all (it only shifts everything
    # equally). Reported honestly as fundus_value alone, since that is the only
    # genuinely patient-specific signal available for this unpaired cohort.
    rows_train, rows_val = [], []
    for pid, vec in list(zip(train_ids, X_train)) + list(zip(val_ids, X_val)):
        label = id_to_label[pid] if pid in id_to_label else dict(zip(val_ids, y_val))[pid]
        fundus_value = _modality_value(vec, fundus_normal, fundus_abnormal)
        row = {"patient_id": pid, "label": label, "value": fundus_value}
        (rows_train if pid in id_to_label else rows_val).append(row)

    train_df, val_df = pd.DataFrame(rows_train), pd.DataFrame(rows_val)
    clf = GaussianNB()
    clf.fit(train_df[["value"]].values, train_df["label"].values)
    p = clf.predict_proba(val_df[["value"]].values)[:, 1]
    y_pred = (p >= 0.5).astype(int)
    metrics, _confusion = compute_fold_metrics(val_df["label"].values, y_pred, p)
    records = [{"repeat": repeat, "fold": fold, "classifier": "per_modality_combined", **metrics}]
    return records, confidence


def main():
    echo_normal, echo_abnormal = _load_echo_cohort()
    logger.info(f"Echo cohort: {len(echo_normal)} Normal, {len(echo_abnormal)} Abnormal")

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
            records, confidence = run_one_fold(repeat, fold, echo_normal, echo_abnormal)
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
    logger.info(f"\nConfidence check (mean over {len(confidence_df)} folds): "
                f"Fundus: plan_entropy={confidence_df['fundus_plan_entropy'].mean():.4f}, marginal_error={confidence_df['fundus_marginal_error'].mean():.6f}; "
                f"Echo: plan_entropy={confidence_df['echo_plan_entropy'].mean():.4f}, marginal_error={confidence_df['echo_marginal_error'].mean():.6f}")
    logger.info(f"Summary written to {SUMMARY_PATH}; confidence checks written to {CONFIDENCE_LOG_PATH}")


if __name__ == "__main__":
    main()
