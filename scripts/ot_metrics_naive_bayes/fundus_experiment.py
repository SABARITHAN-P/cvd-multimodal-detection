"""
OT-Metrics-as-Features + Gaussian Naive Bayes -- Fundus-only (single modality) case.

Per patient, per metric: leave-one-out insert the patient's raw Fundus vector into the
Normal reference pool ("if Normal" hypothesis) and, separately, into the Abnormal
reference pool ("if Abnormal" hypothesis), recomputing the pool-vs-pool OT metric each
time. The resulting [value_if_Normal, value_if_Abnormal] pair is the 2-D feature vector
handed to Gaussian Naive Bayes. Both train and validation patients are scored the same
way (always leave-one-out against the fold's train-only reference pools), so there is no
leakage: a train patient's own point is removed from its home pool before being
re-inserted under each hypothesis.

Reuses, unmodified: scripts.fundus_feature_search.load_fold_split (fold splits),
scripts.multimodal_fusion_experiment.fundus_rgb_combined.build_rgb_combined_raw (raw
Fundus feature vectors, no scaling/selection -- same feature set used by every other
fusion experiment in this project).

All six candidate metrics (marginal_error, modality_mixing_score, sinkhorn_divergence,
structure_score, silhouette_score, plan_entropy) are evaluated independently; this
script reports all six so the best real, non-degenerate one can be picked per the
supervisor's instruction, rather than assuming one in advance.
"""
import sys
import warnings
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from sklearn.naive_bayes import GaussianNB

warnings.filterwarnings("ignore")

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

import scripts.fundus_feature_search as fundus_search
from scripts.multimodal_fusion_experiment.fundus_rgb_combined import build_rgb_combined_raw
from src.evaluation.metrics import compute_fold_metrics
from src.evaluation.report import aggregate_metrics
from src.utils.logger import get_logger

from scripts.ot_metrics_naive_bayes.ot_metrics import compute_all_metrics

logger = get_logger("ot_metrics_naive_bayes.fundus")

N_REPEATS, N_FOLDS = 5, 5
METRIC_NAMES = [
    "marginal_error", "modality_mixing_score", "sinkhorn_divergence",
    "structure_score", "silhouette_score", "plan_entropy",
]
RESULTS_DIR = REPO_ROOT / "outputs/evaluation/ot_metrics_naive_bayes_fundus"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
PER_FOLD_PATH = RESULTS_DIR / "per_fold_metrics.csv"
SUMMARY_PATH = RESULTS_DIR / "summary_metrics.csv"


def _patient_hypothesis_values(
    vec: np.ndarray, pool_normal: np.ndarray, pool_abnormal: np.ndarray, is_own_pool_normal: "bool | None",
) -> Dict[str, "tuple[float, float]"]:
    """For one patient's feature vector, returns {metric_name: (value_if_Normal,
    value_if_Abnormal)}. is_own_pool_normal is True/False if this patient is already a
    member of pool_normal/pool_abnormal (so it must be excluded from its home pool
    before re-insertion, i.e. leave-one-out), or None if the patient is not in either
    pool (plain insertion, e.g. a validation patient)."""
    base_normal = pool_normal
    base_abnormal = pool_abnormal

    pool_normal_plus = np.vstack([base_normal, vec[None, :]])
    metrics_if_normal = compute_all_metrics(pool_normal_plus, base_abnormal).as_dict()

    pool_abnormal_plus = np.vstack([base_abnormal, vec[None, :]])
    metrics_if_abnormal = compute_all_metrics(base_normal, pool_abnormal_plus).as_dict()

    return {name: (metrics_if_normal[name], metrics_if_abnormal[name]) for name in METRIC_NAMES}


def _remove_row(pool: np.ndarray, row_vec: np.ndarray) -> np.ndarray:
    """Leave-one-out removal: drop the first row in pool that exactly matches row_vec."""
    matches = np.all(np.isclose(pool, row_vec[None, :]), axis=1)
    idx = np.argmax(matches)
    return np.delete(pool, idx, axis=0)


def run_one_fold(repeat: int, fold: int) -> List[Dict[str, Any]]:
    train_ids, val_ids, y_train, y_val = fundus_search.load_fold_split(repeat, fold)
    id_to_label = dict(zip(train_ids, y_train))
    normal_train_ids = [pid for pid in train_ids if id_to_label[pid] == 0]
    abnormal_train_ids = [pid for pid in train_ids if id_to_label[pid] == 1]

    X_train, X_val, _all_ids = build_rgb_combined_raw(train_ids, val_ids, normal_train_ids, abnormal_train_ids)
    id_to_row = {pid: i for i, pid in enumerate(train_ids)}
    pool_normal = X_train[[id_to_row[pid] for pid in normal_train_ids]]
    pool_abnormal = X_train[[id_to_row[pid] for pid in abnormal_train_ids]]

    rows_train: List[Dict[str, Any]] = []
    for i, pid in enumerate(train_ids):
        vec = X_train[i]
        is_normal = id_to_label[pid] == 0
        base_normal = _remove_row(pool_normal, vec) if is_normal else pool_normal
        base_abnormal = pool_abnormal if is_normal else _remove_row(pool_abnormal, vec)
        values = _patient_hypothesis_values(vec, base_normal, base_abnormal, is_normal)
        rows_train.append({"patient_id": pid, "label": id_to_label[pid], **{
            f"{name}_{hyp}": values[name][j] for name in METRIC_NAMES for j, hyp in enumerate(["if_normal", "if_abnormal"])
        }})

    rows_val: List[Dict[str, Any]] = []
    for i, pid in enumerate(val_ids):
        vec = X_val[i]
        values = _patient_hypothesis_values(vec, pool_normal, pool_abnormal, None)
        rows_val.append({"patient_id": pid, "label": y_val[i], **{
            f"{name}_{hyp}": values[name][j] for name in METRIC_NAMES for j, hyp in enumerate(["if_normal", "if_abnormal"])
        }})

    train_df = pd.DataFrame(rows_train)
    val_df = pd.DataFrame(rows_val)

    records = []
    for metric_name in METRIC_NAMES:
        cols = [f"{metric_name}_if_normal", f"{metric_name}_if_abnormal"]
        Xtr = train_df[cols].values
        Xva = val_df[cols].values
        ytr = train_df["label"].values
        yva = val_df["label"].values

        clf = GaussianNB()
        clf.fit(Xtr, ytr)
        p = clf.predict_proba(Xva)[:, 1]
        y_pred = (p >= 0.5).astype(int)

        metrics, _confusion = compute_fold_metrics(yva, y_pred, p)
        records.append({"repeat": repeat, "fold": fold, "classifier": metric_name, **metrics})

    return records


def main():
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
            records = run_one_fold(repeat, fold)
            all_records.extend(records)
            pd.DataFrame(all_records).to_csv(PER_FOLD_PATH, index=False)

    per_fold_df = pd.DataFrame(all_records)
    summary_df = aggregate_metrics(per_fold_df, confidence_level=0.95)
    summary_df["non_degenerate"] = (summary_df["recall_mean"] >= 0.3) & (summary_df["specificity_mean"] >= 0.3)
    summary_df = summary_df.sort_values("accuracy_mean", ascending=False)
    summary_df.to_csv(SUMMARY_PATH, index=False)

    logger.info("\n" + summary_df[["classifier", "n_folds", "accuracy_mean", "accuracy_std", "roc_auc_mean", "mcc_mean", "recall_mean", "specificity_mean", "non_degenerate"]].to_string(index=False))
    logger.info(f"Summary written to {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
