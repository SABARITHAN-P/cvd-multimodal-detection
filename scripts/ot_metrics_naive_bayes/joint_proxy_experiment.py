"""
OT-Metrics-as-Features + Gaussian Naive Bayes -- Both-modality PROXY case.

*** NOT a real paired-patient result. ***
This is a mechanism demonstration only: it proves the "one joint OT solve on a
[Fundus-vector ++ Echo-vector] pool" code path works and produces sane, non-crashing
output, using ARBITRARY same-label pairings of real (but different-patient) Fundus and
Echo feature vectors -- a given "joint patient" here is [a real Fundus patient's raw
vector] concatenated with [a real, but different, Echo patient's HIM vector who happens
to share the same Normal/Abnormal label]. No claim is made that these pairs are the
same person. The real same-patient joint case needs the 17-patient AIIMS paired
dataset, which requires new Echo DICOM preprocessing not yet built (see
aiims_paired/README in this package once added) -- this proxy exists only to validate
the joint-OT code path in the meantime.

Reuses unmodified: fundus_experiment's _patient_hypothesis_values/_remove_row/
METRIC_NAMES (same leave-one-out [value_if_Normal, value_if_Abnormal] construction),
scripts.fundus_feature_search.load_fold_split + fundus_rgb_combined.build_rgb_combined_raw
(Fundus side), scripts.ot_binomial_him_echo.echo_him_lookup.load_fixed_echo_him_vectors
(Echo side, 104-patient roster).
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
from scripts.ot_binomial_him_echo.echo_him_lookup import load_fixed_echo_him_vectors
from src.evaluation.metrics import compute_fold_metrics
from src.evaluation.report import aggregate_metrics
from src.utils.logger import get_logger

from scripts.ot_metrics_naive_bayes.fundus_experiment import _patient_hypothesis_values, _remove_row, METRIC_NAMES

logger = get_logger("ot_metrics_naive_bayes.joint_proxy")

N_REPEATS, N_FOLDS = 5, 5
RESULTS_DIR = REPO_ROOT / "outputs/evaluation/ot_metrics_naive_bayes_joint_proxy"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
PER_FOLD_PATH = RESULTS_DIR / "per_fold_metrics.csv"
SUMMARY_PATH = RESULTS_DIR / "summary_metrics.csv"


def _pair_echo_by_label(fundus_ids: List[str], fundus_labels: Dict[str, int], echo_vectors: Dict[str, np.ndarray], rng: np.random.RandomState) -> Dict[str, np.ndarray]:
    echo_roster = pd.read_csv(REPO_ROOT / "outputs/reports/echo_hmcqu/echo_ot_roster.csv")
    echo_roster = echo_roster[echo_roster["role"].isin(["R", "T_GENOT_target"])]
    echo_normal_ids = echo_roster.loc[echo_roster["role"] == "R", "patient_id"].tolist()
    echo_abnormal_ids = echo_roster.loc[echo_roster["role"] == "T_GENOT_target", "patient_id"].tolist()

    paired_echo: Dict[str, np.ndarray] = {}
    for fid in fundus_ids:
        pool = echo_normal_ids if fundus_labels[fid] == 0 else echo_abnormal_ids
        chosen = pool[rng.randint(len(pool))]
        paired_echo[fid] = echo_vectors[chosen]
    return paired_echo


def run_one_fold(repeat: int, fold: int, echo_vectors: Dict[str, np.ndarray]) -> List[Dict[str, Any]]:
    train_ids, val_ids, y_train, y_val = fundus_search.load_fold_split(repeat, fold)
    id_to_label = dict(zip(train_ids + val_ids, list(y_train) + list(y_val)))
    normal_train_ids = [pid for pid in train_ids if id_to_label[pid] == 0]
    abnormal_train_ids = [pid for pid in train_ids if id_to_label[pid] == 1]

    X_fundus_train, X_fundus_val, _all_ids = build_rgb_combined_raw(train_ids, val_ids, normal_train_ids, abnormal_train_ids)

    rng = np.random.RandomState(1000 * repeat + fold)
    paired_echo = _pair_echo_by_label(train_ids + val_ids, id_to_label, echo_vectors, rng)

    id_to_fundus_row = {pid: i for i, pid in enumerate(train_ids)}
    id_to_fundus_val_row = {pid: i for i, pid in enumerate(val_ids)}

    def joint_vec(pid: str, fundus_matrix: np.ndarray, row_map: Dict[str, int]) -> np.ndarray:
        return np.concatenate([fundus_matrix[row_map[pid]], paired_echo[pid]])

    X_train = np.stack([joint_vec(pid, X_fundus_train, id_to_fundus_row) for pid in train_ids])
    X_val = np.stack([joint_vec(pid, X_fundus_val, id_to_fundus_val_row) for pid in val_ids])

    pool_normal = X_train[[id_to_fundus_row[pid] for pid in normal_train_ids]]
    pool_abnormal = X_train[[id_to_fundus_row[pid] for pid in abnormal_train_ids]]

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
        rows_val.append({"patient_id": pid, "label": id_to_label[pid], **{
            f"{name}_{hyp}": values[name][j] for name in METRIC_NAMES for j, hyp in enumerate(["if_normal", "if_abnormal"])
        }})

    train_df = pd.DataFrame(rows_train)
    val_df = pd.DataFrame(rows_val)

    records = []
    for metric_name in METRIC_NAMES:
        cols = [f"{metric_name}_if_normal", f"{metric_name}_if_abnormal"]
        Xtr, Xva = train_df[cols].values, val_df[cols].values
        ytr, yva = train_df["label"].values, val_df["label"].values

        clf = GaussianNB()
        clf.fit(Xtr, ytr)
        p = clf.predict_proba(Xva)[:, 1]
        y_pred = (p >= 0.5).astype(int)

        metrics, _confusion = compute_fold_metrics(yva, y_pred, p)
        records.append({"repeat": repeat, "fold": fold, "classifier": metric_name, **metrics})

    return records


def main():
    echo_vectors, _names = load_fixed_echo_him_vectors()
    logger.info("*** PROXY run: Fundus/Echo pairs are ARBITRARY same-label matches, not real same-patient pairs. ***")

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
            records = run_one_fold(repeat, fold, echo_vectors)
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
