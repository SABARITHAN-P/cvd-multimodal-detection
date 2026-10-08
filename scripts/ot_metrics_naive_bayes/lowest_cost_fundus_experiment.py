"""
Lowest-pairwise-cost + Gaussian Naive Bayes -- Fundus-only (single modality) case.

Corrected design, per explicit supervisor clarification: the six OT diagnostic metrics
(marginal_error, modality_mixing_score, sinkhorn_divergence, structure_score,
silhouette_score, plan_entropy) are a CONFIDENCE CHECKER on the OT solve itself (is it
confident/sharp or uncertain/fuzzy) -- they are NOT the value handed to Naive Bayes.
The actual Naive Bayes input is the "upper triangle / lower triangle / lowest score"
value confirmed earlier in this project's design discussion: the pairwise cost matrix
is symmetric (upper triangle duplicates the lower triangle), and the LOWEST value in
that triangle is the diagnostic number.

Per-patient construction (mirrors this project's existing dual class-conditional-
hypothesis pattern, e.g. EMD/HIM-to-healthy-reference): insert the patient into the
Normal reference pool, take the pairwise cost matrix of (Normal pool + patient), and
read off its lowest off-diagonal entry -- the global minimum pairwise distance in that
set, which may or may not involve the patient themself. Do the same inserting into the
Abnormal pool. The resulting [value_if_Normal, value_if_Abnormal] pair is what Gaussian
Naive Bayes classifies.

Known risk, flagged honestly rather than hidden: for a large reference pool, the global
minimum pairwise distance is usually already set by two EXISTING pool members, and
adding one more patient is unlikely to change it unless that patient happens to be a
near-duplicate of someone already in the pool. This may make the feature insensitive
for most patients -- the real 25-fold result below reports whatever actually happens,
not an assumed outcome.
"""
import sys
import warnings
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist
from sklearn.naive_bayes import GaussianNB

warnings.filterwarnings("ignore")

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

import scripts.fundus_feature_search as fundus_search
from scripts.multimodal_fusion_experiment.fundus_rgb_combined import build_rgb_combined_raw
from src.evaluation.metrics import compute_fold_metrics
from src.evaluation.report import aggregate_metrics
from src.utils.logger import get_logger

logger = get_logger("ot_metrics_naive_bayes.lowest_cost_fundus")

N_REPEATS, N_FOLDS = 5, 5
RESULTS_DIR = REPO_ROOT / "outputs/evaluation/ot_metrics_naive_bayes_lowest_cost_fundus"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
PER_FOLD_PATH = RESULTS_DIR / "per_fold_metrics.csv"
SUMMARY_PATH = RESULTS_DIR / "summary_metrics.csv"


def _lowest_pairwise_cost(pool: np.ndarray) -> float:
    """Minimum off-diagonal entry of the pool's symmetric pairwise distance matrix
    (pdist already excludes the zero diagonal and computes only the upper triangle,
    since the lower triangle is redundant by symmetry)."""
    if len(pool) < 2:
        return 0.0
    return float(pdist(pool, metric="euclidean").min())


def _patient_values(vec: np.ndarray, pool_normal: np.ndarray, pool_abnormal: np.ndarray) -> "tuple[float, float]":
    value_if_normal = _lowest_pairwise_cost(np.vstack([pool_normal, vec[None, :]]))
    value_if_abnormal = _lowest_pairwise_cost(np.vstack([pool_abnormal, vec[None, :]]))
    return value_if_normal, value_if_abnormal


def _remove_row(pool: np.ndarray, row_vec: np.ndarray) -> np.ndarray:
    matches = np.all(np.isclose(pool, row_vec[None, :]), axis=1)
    idx = np.argmax(matches)
    return np.delete(pool, idx, axis=0)


def run_one_fold(repeat: int, fold: int) -> List[Dict[str, Any]]:
    train_ids, val_ids, y_train, y_val = fundus_search.load_fold_split(repeat, fold)
    id_to_label = dict(zip(train_ids, y_train))
    normal_train_ids = [p for p in train_ids if id_to_label[p] == 0]
    abnormal_train_ids = [p for p in train_ids if id_to_label[p] == 1]

    X_train, X_val, _ids = build_rgb_combined_raw(train_ids, val_ids, normal_train_ids, abnormal_train_ids)
    id_to_row = {p: i for i, p in enumerate(train_ids)}
    pool_normal = X_train[[id_to_row[p] for p in normal_train_ids]]
    pool_abnormal = X_train[[id_to_row[p] for p in abnormal_train_ids]]

    rows_train = []
    for i, pid in enumerate(train_ids):
        vec = X_train[i]
        is_normal = id_to_label[pid] == 0
        base_normal = _remove_row(pool_normal, vec) if is_normal else pool_normal
        base_abnormal = pool_abnormal if is_normal else _remove_row(pool_abnormal, vec)
        v_normal, v_abnormal = _patient_values(vec, base_normal, base_abnormal)
        rows_train.append({"patient_id": pid, "label": id_to_label[pid], "value_if_normal": v_normal, "value_if_abnormal": v_abnormal})

    rows_val = []
    for i, pid in enumerate(val_ids):
        vec = X_val[i]
        v_normal, v_abnormal = _patient_values(vec, pool_normal, pool_abnormal)
        rows_val.append({"patient_id": pid, "label": y_val[i], "value_if_normal": v_normal, "value_if_abnormal": v_abnormal})

    train_df, val_df = pd.DataFrame(rows_train), pd.DataFrame(rows_val)
    cols = ["value_if_normal", "value_if_abnormal"]
    clf = GaussianNB()
    clf.fit(train_df[cols].values, train_df["label"].values)
    p = clf.predict_proba(val_df[cols].values)[:, 1]
    y_pred = (p >= 0.5).astype(int)

    metrics, _confusion = compute_fold_metrics(val_df["label"].values, y_pred, p)
    return [{"repeat": repeat, "fold": fold, "classifier": "lowest_pairwise_cost", **metrics}]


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
    summary_df.to_csv(SUMMARY_PATH, index=False)

    logger.info("\n" + summary_df[["classifier", "n_folds", "accuracy_mean", "accuracy_std", "roc_auc_mean", "mcc_mean", "recall_mean", "specificity_mean", "non_degenerate"]].to_string(index=False))
    logger.info(f"Summary written to {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
