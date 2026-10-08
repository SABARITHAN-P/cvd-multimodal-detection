"""
Gromov-Wasserstein single-value threshold + Naive Bayes -- final design, NO FUSION.

Per explicit supervisor clarification (final, confirmed): Fundus and Echo vectors are
passed to OT SEPARATELY, never fused into one combined list (that cross-modal fusion
is explicitly deferred to a future phase). Inside OT there are two classes, each
itself split by modality: Normal(Fundus, Echo) and Abnormal(Fundus, Echo). Passing a
patient's Fundus data and Echo data in returns exactly ONE value, used as the Naive
Bayes threshold.

This uses Gromov-Wasserstein (GW), not plain OT, because GW is specifically built to
compare two sides that are NOT in the same space and are NEVER fused (Fundus stays
108-D, Echo stays 62-D the whole time) -- it instead matches each side's own internal
pairwise structure (C_X = Fundus-Fundus distances, C_Y = Echo-Echo distances). This
reuses the project's existing, frozen entropic_gw solver (src/fusion/gw/solver.py)
unmodified -- the same mechanism this project already uses elsewhere for Fundus/Echo
alignment, just without the downstream Ridge-regression vector-estimation step.

Design:
  - Normal class: C_X_normal (Normal Fundus patients' pairwise distances), C_Y_normal
    (Normal Echo patients' pairwise distances) -> entropic_gw -> gw_value_normal_base.
  - Abnormal class: same, for Abnormal patients -> gw_value_abnormal_base.
  - For a test patient's Fundus vector (the only real data most patients have in this
    project's unpaired cohorts): extend C_X with their real Fundus distances; extend
    C_Y with the class's mean Echo profile's distances (a stand-in only for the
    missing Echo side, NOT a fusion of the two vectors into one list -- Fundus and
    Echo remain two separate matrices throughout). Re-solve GW; the new gw_value is
    "cost_if_Normal" (using Normal's groups) or "cost_if_Abnormal" (using Abnormal's).
  - final_value = cost_if_Normal - cost_if_Abnormal (ONE number returned).
  - Confidence check: plan_entropy and marginal_error (row/col marginal error, already
    computed by entropic_gw itself) on the two BASELINE (pre-insertion) GW solves.
"""
import sys
import warnings
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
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
from src.fusion.gw.solver import entropic_gw
from src.utils.logger import get_logger

from scripts.ot_metrics_naive_bayes.echo_full_him_lookup import load_fixed_echo_full_him_vectors


def _load_echo_cohort():
    """Echo feature vectors via the FULL first-order+GLCM channel set fed through
    HVG+HIM (not the narrow 3-channel intensity-only HIM vector, and not raw
    first-order+GLCM statistics on their own) -- per explicit correction: 'for echo
    we will use first order and glcm then hvg and him will be find'. 104-patient
    roster, 62-D (2 views x 31 channels), split into Normal/Abnormal by role."""
    import pandas as pd
    echo_vectors, _names = load_fixed_echo_full_him_vectors()
    roster = pd.read_csv(REPO_ROOT / "outputs/reports/echo_hmcqu/echo_ot_roster.csv")
    roster = roster[roster["role"].isin(["R", "T_GENOT_target"])]
    normal_ids = roster.loc[roster["role"] == "R", "patient_id"].tolist()
    abnormal_ids = roster.loc[roster["role"] == "T_GENOT_target", "patient_id"].tolist()
    echo_normal = np.stack([echo_vectors[i] for i in normal_ids])
    echo_abnormal = np.stack([echo_vectors[i] for i in abnormal_ids])
    return echo_normal, echo_abnormal

logger = get_logger("ot_metrics_naive_bayes.gw_single_value")

N_REPEATS, N_FOLDS = 5, 5
RESULTS_DIR = REPO_ROOT / "outputs/evaluation/ot_metrics_naive_bayes_gw_single_value"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
PER_FOLD_PATH = RESULTS_DIR / "per_fold_metrics.csv"
SUMMARY_PATH = RESULTS_DIR / "summary_metrics.csv"
CONFIDENCE_LOG_PATH = RESULTS_DIR / "confidence_checks.csv"


def _plan_entropy(P: np.ndarray) -> float:
    p = P[P > 1e-300]
    return float(-np.sum(p * np.log(p)))


def _pairwise_cost(X: np.ndarray) -> np.ndarray:
    return cdist(X, X, metric="euclidean")


def _extend_cost_matrix(C: np.ndarray, X: np.ndarray, new_point: np.ndarray) -> np.ndarray:
    """Appends new_point as one more row/col to the symmetric pairwise cost matrix C
    (built from point set X)."""
    n = len(X)
    new_dists = cdist(new_point[None, :], X, metric="euclidean")[0]
    C_plus = np.zeros((n + 1, n + 1))
    C_plus[:n, :n] = C
    C_plus[n, :n] = new_dists
    C_plus[:n, n] = new_dists
    C_plus[n, n] = 0.0
    return C_plus


def _gw_cost(C_X: np.ndarray, C_Y: np.ndarray):
    result = entropic_gw(C_X, C_Y)
    return result


def run_one_fold(repeat: int, fold: int, echo_normal: np.ndarray, echo_abnormal: np.ndarray,
                  mean_echo_normal: np.ndarray, mean_echo_abnormal: np.ndarray) -> "tuple[List[Dict[str, Any]], Dict[str, Any]]":
    train_ids, val_ids, y_train, y_val = fundus_search.load_fold_split(repeat, fold)
    id_to_label = dict(zip(train_ids, y_train))
    normal_train_ids = [p for p in train_ids if id_to_label[p] == 0]
    abnormal_train_ids = [p for p in train_ids if id_to_label[p] == 1]

    X_train, X_val, _ids = build_rgb_combined_raw(train_ids, val_ids, normal_train_ids, abnormal_train_ids)
    id_to_row = {p: i for i, p in enumerate(train_ids)}
    fundus_normal = X_train[[id_to_row[p] for p in normal_train_ids]]
    fundus_abnormal = X_train[[id_to_row[p] for p in abnormal_train_ids]]

    C_X_normal, C_Y_normal = _pairwise_cost(fundus_normal), _pairwise_cost(echo_normal)
    C_X_abnormal, C_Y_abnormal = _pairwise_cost(fundus_abnormal), _pairwise_cost(echo_abnormal)

    base_normal = _gw_cost(C_X_normal, C_Y_normal)
    base_abnormal = _gw_cost(C_X_abnormal, C_Y_abnormal)
    confidence = {
        "repeat": repeat, "fold": fold,
        "plan_entropy_normal": _plan_entropy(base_normal.P), "marginal_error_normal": max(base_normal.row_marginal_error, base_normal.col_marginal_error),
        "plan_entropy_abnormal": _plan_entropy(base_abnormal.P), "marginal_error_abnormal": max(base_abnormal.row_marginal_error, base_abnormal.col_marginal_error),
    }

    def _single_value(fundus_vec: np.ndarray) -> float:
        cx_n = _extend_cost_matrix(C_X_normal, fundus_normal, fundus_vec)
        cy_n = _extend_cost_matrix(C_Y_normal, echo_normal, mean_echo_normal)
        cost_if_normal = _gw_cost(cx_n, cy_n).gw_value

        cx_a = _extend_cost_matrix(C_X_abnormal, fundus_abnormal, fundus_vec)
        cy_a = _extend_cost_matrix(C_Y_abnormal, echo_abnormal, mean_echo_abnormal)
        cost_if_abnormal = _gw_cost(cx_a, cy_a).gw_value

        return float(cost_if_normal - cost_if_abnormal)

    rows_train, rows_val = [], []
    for pid, vec in list(zip(train_ids, X_train)) + list(zip(val_ids, X_val)):
        label = id_to_label[pid] if pid in id_to_label else dict(zip(val_ids, y_val))[pid]
        value = _single_value(vec)
        row = {"patient_id": pid, "label": label, "value": value}
        (rows_train if pid in id_to_label else rows_val).append(row)

    train_df, val_df = pd.DataFrame(rows_train), pd.DataFrame(rows_val)
    clf = GaussianNB()
    clf.fit(train_df[["value"]].values, train_df["label"].values)
    p = clf.predict_proba(val_df[["value"]].values)[:, 1]
    y_pred = (p >= 0.5).astype(int)
    metrics, _confusion = compute_fold_metrics(val_df["label"].values, y_pred, p)
    records = [{"repeat": repeat, "fold": fold, "classifier": "gw_single_value", **metrics}]
    return records, confidence


def main():
    echo_normal, echo_abnormal = _load_echo_cohort()
    mean_echo_normal = echo_normal.mean(axis=0)
    mean_echo_abnormal = echo_abnormal.mean(axis=0)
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
    logger.info(f"\nConfidence check (mean over {len(confidence_df)} folds): "
                f"Normal: plan_entropy={confidence_df['plan_entropy_normal'].mean():.4f}, marginal_error={confidence_df['marginal_error_normal'].mean():.6f}; "
                f"Abnormal: plan_entropy={confidence_df['plan_entropy_abnormal'].mean():.4f}, marginal_error={confidence_df['marginal_error_abnormal'].mean():.6f}")
    logger.info(f"Summary written to {SUMMARY_PATH}; confidence checks written to {CONFIDENCE_LOG_PATH}")


if __name__ == "__main__":
    main()
