"""
OT-Metrics-as-Features + Gaussian Naive Bayes -- Echo-only (single modality) case.

Mirrors fundus_experiment.py exactly (same leave-one-out [value_if_Normal,
value_if_Abnormal] construction per metric, same Gaussian Naive Bayes evaluation), but
for the Echo side.

Feature source: scripts.ot_binomial_him_echo.echo_him_lookup.load_fixed_echo_him_vectors
(reused unmodified) -- the 104-patient Echo OT roster (40 Normal/"R" + 64 Abnormal/
"T_GENOT_target"), 6-D HIM-distance-to-healthy-reference vectors (2 views x 3
"intensity_basic" channels). HIM, not graph-topology, per this project's "make HIM the
base" decision already applied to every other fusion experiment this session -- there
is no cached topology feature set on disk for the full 130-patient cohort, while the
HIM vectors are already built and cached (outputs/cache/ot_binomial_him_echo/), so this
also avoids an expensive from-scratch raw-video re-extraction.

Fold protocol: since this experiment is Echo-only (not paired with Fundus folds the way
the fusion experiments are), folds are generated directly over the 104-patient roster
with a standard 5-repeat x 5-fold StratifiedKFold (seed=42), matching the project's
usual 25-fold protocol.
"""
import sys
import warnings
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import GaussianNB

warnings.filterwarnings("ignore")

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from scripts.ot_binomial_him_echo.echo_him_lookup import load_fixed_echo_him_vectors
from src.evaluation.metrics import compute_fold_metrics
from src.evaluation.report import aggregate_metrics
from src.utils.logger import get_logger

from scripts.ot_metrics_naive_bayes.fundus_experiment import _patient_hypothesis_values, _remove_row, METRIC_NAMES

logger = get_logger("ot_metrics_naive_bayes.echo")

N_REPEATS, N_FOLDS, SEED = 5, 5, 42
RESULTS_DIR = REPO_ROOT / "outputs/evaluation/ot_metrics_naive_bayes_echo"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
PER_FOLD_PATH = RESULTS_DIR / "per_fold_metrics.csv"
SUMMARY_PATH = RESULTS_DIR / "summary_metrics.csv"


def _roster_labels(repo_root: Path = REPO_ROOT) -> pd.DataFrame:
    roster = pd.read_csv(repo_root / "outputs/reports/echo_hmcqu/echo_ot_roster.csv")
    roster = roster[roster["role"].isin(["R", "T_GENOT_target"])].copy()
    roster["label"] = (roster["role"] == "T_GENOT_target").astype(int)
    return roster[["patient_id", "label"]].reset_index(drop=True)


def run_one_fold(
    repeat: int, fold: int, train_ids: List[str], val_ids: List[str],
    y_train: np.ndarray, y_val: np.ndarray, vectors: Dict[str, np.ndarray],
) -> List[Dict[str, Any]]:
    X_train = np.stack([vectors[pid] for pid in train_ids])
    X_val = np.stack([vectors[pid] for pid in val_ids])
    id_to_label = dict(zip(train_ids, y_train))
    normal_train_ids = [pid for pid in train_ids if id_to_label[pid] == 0]
    abnormal_train_ids = [pid for pid in train_ids if id_to_label[pid] == 1]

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
    vectors, feature_names = load_fixed_echo_him_vectors()
    roster = _roster_labels()
    patient_ids = roster["patient_id"].to_numpy()
    labels = roster["label"].to_numpy()
    logger.info(f"Echo HIM vectors ready: {len(vectors)} roster patients, dim={len(feature_names)}")

    done = set()
    all_records: List[Dict[str, Any]] = []
    if PER_FOLD_PATH.exists():
        existing = pd.read_csv(PER_FOLD_PATH)
        done = set(zip(existing["repeat"], existing["fold"]))
        all_records = existing.to_dict("records")
        logger.info(f"Resuming: {len(done)} (repeat, fold) combos already completed.")

    for repeat in range(N_REPEATS):
        skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED + repeat)
        for fold, (train_idx, val_idx) in enumerate(skf.split(patient_ids, labels)):
            if (repeat, fold) in done:
                continue
            logger.info(f"=== repeat={repeat} fold={fold} ===")
            train_ids = patient_ids[train_idx].tolist()
            val_ids = patient_ids[val_idx].tolist()
            y_train = labels[train_idx]
            y_val = labels[val_idx]
            records = run_one_fold(repeat, fold, train_ids, val_ids, y_train, y_val, vectors)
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
