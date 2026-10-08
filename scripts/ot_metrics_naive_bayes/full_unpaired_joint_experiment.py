"""
Both-modality OT-metrics + Naive Bayes, using the FULL unpaired Fundus+Echo cohorts
directly -- no real paired patients needed, and no single arbitrary Fundus-Echo
partner choice either. Built after confirming no further real paired data (the AIIMS
17-patient set) will become available: this makes the best possible use of what IS
available (97 Fundus patients, 130 Echo patients, both already used throughout this
project, just never combined into a joint-modality OT test before).

Design (deliberately avoids any single arbitrary Fundus-Echo pairing):
  - Each Fundus patient's "if hypothesis" joint vector = concat(that patient's own raw
    Fundus vector, the MEAN Echo vector over the FULL same-label Echo cohort) -- not
    one random Echo partner, so every patient's test vector already reflects the
    complete Echo population for that hypothesis, not a lucky/unlucky single draw.
  - The background Normal/Abnormal pools are the FULL cross-product of that fold's
    train-only same-label Fundus patients x the full same-label Echo cohort (capped at
    MAX_POOL_SIZE per side via uniform random subsampling when the full product
    exceeds it, purely for tractable runtime -- the sample is drawn fresh, broadly,
    from the complete combinatorial space, not a single pairing per patient).
  - OT solve: unbalanced entropic OT (reg=0.01, reg_m=0.5), the configuration found
    (see aiims_paired/ot_variants_diag.py and _diag_regm.py) to reach much lower,
    still-meaningful plan_entropy than balanced OT -- adopted here as the final,
    evidence-based OT configuration for this project's both-modality case.
  - Standard 25-fold (5x5) patient-level protocol on the Fundus side (the only side
    with genuine per-patient folds); Echo features are fixed/fold-independent as
    established elsewhere in this project.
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
from scripts.echo_temporal_signal_experiment.patient_cohorts import load_two_view_cohort
from scripts.multimodal_fusion_experiment.fundus_rgb_combined import build_rgb_combined_raw
from src.evaluation.metrics import compute_fold_metrics
from src.evaluation.report import aggregate_metrics
from src.utils.logger import get_logger

from scripts.ot_metrics_naive_bayes.echo_firstorder_glcm_lookup import load_fixed_echo_firstorder_glcm_vectors
from scripts.ot_metrics_naive_bayes.ot_metrics import compute_all_metrics_unbalanced
from scripts.ot_metrics_naive_bayes.aiims_paired.feature_scaling import standardize_and_balance

logger = get_logger("ot_metrics_naive_bayes.full_unpaired_joint")

N_REPEATS, N_FOLDS, SEED = 5, 5, 42
MAX_POOL_SIZE = 200
EPS = 0.01
REG_M = 0.5
METRIC_NAMES = [
    "marginal_error", "modality_mixing_score", "sinkhorn_divergence",
    "structure_score", "silhouette_score", "plan_entropy",
]
RESULTS_DIR = REPO_ROOT / "outputs/evaluation/ot_metrics_naive_bayes_full_unpaired_joint"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
PER_FOLD_PATH = RESULTS_DIR / "per_fold_metrics.csv"
SUMMARY_PATH = RESULTS_DIR / "summary_metrics.csv"


def _load_echo_cohort():
    echo_vectors, _names = load_fixed_echo_firstorder_glcm_vectors()
    cohort = load_two_view_cohort()
    normal_ids = cohort.loc[cohort["label"] == 0, "patient_id"].tolist()
    abnormal_ids = cohort.loc[cohort["label"] == 1, "patient_id"].tolist()
    normal_matrix = np.stack([echo_vectors[i] for i in normal_ids])
    abnormal_matrix = np.stack([echo_vectors[i] for i in abnormal_ids])
    return normal_matrix, abnormal_matrix


def _cross_product_pool(fundus_matrix: np.ndarray, echo_matrix: np.ndarray, rng: np.random.RandomState) -> np.ndarray:
    """Full cross-product of fundus_matrix's rows x echo_matrix's rows, uniformly
    subsampled down to MAX_POOL_SIZE pairs if the full product is larger."""
    n_f, n_e = len(fundus_matrix), len(echo_matrix)
    total = n_f * n_e
    if total <= MAX_POOL_SIZE:
        f_idx, e_idx = np.meshgrid(np.arange(n_f), np.arange(n_e), indexing="ij")
        f_idx, e_idx = f_idx.ravel(), e_idx.ravel()
    else:
        f_idx = rng.randint(0, n_f, size=MAX_POOL_SIZE)
        e_idx = rng.randint(0, n_e, size=MAX_POOL_SIZE)
    return np.hstack([fundus_matrix[f_idx], echo_matrix[e_idx]])


def _hypothesis_values(fundus_vec, mean_echo_normal, mean_echo_abnormal, pool_normal_raw, pool_abnormal_raw) -> Dict[str, "tuple[float, float]"]:
    vec_if_normal = np.concatenate([fundus_vec, mean_echo_normal])
    vec_if_abnormal = np.concatenate([fundus_vec, mean_echo_abnormal])

    pool_normal_plus = np.vstack([pool_normal_raw, vec_if_normal[None, :]])
    pn, pa = standardize_and_balance(pool_normal_plus, pool_abnormal_raw)
    metrics_if_normal = compute_all_metrics_unbalanced(pn, pa, eps=EPS, reg_m=REG_M).as_dict()

    pool_abnormal_plus = np.vstack([pool_abnormal_raw, vec_if_abnormal[None, :]])
    pn2, pa2 = standardize_and_balance(pool_normal_raw, pool_abnormal_plus)
    metrics_if_abnormal = compute_all_metrics_unbalanced(pn2, pa2, eps=EPS, reg_m=REG_M).as_dict()

    return {name: (metrics_if_normal[name], metrics_if_abnormal[name]) for name in METRIC_NAMES}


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
        values = _hypothesis_values(vec, mean_echo_normal, mean_echo_abnormal, pool_normal_raw, pool_abnormal_raw)
        row = {"patient_id": pid, "label": label, **{
            f"{name}_{hyp}": values[name][j] for name in METRIC_NAMES for j, hyp in enumerate(["if_normal", "if_abnormal"])
        }}
        (rows_train if pid in id_to_label else rows_val).append(row)

    train_df, val_df = pd.DataFrame(rows_train), pd.DataFrame(rows_val)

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
    summary_df = summary_df.sort_values("accuracy_mean", ascending=False)
    summary_df.to_csv(SUMMARY_PATH, index=False)

    logger.info("\n" + summary_df[["classifier", "n_folds", "accuracy_mean", "accuracy_std", "roc_auc_mean", "mcc_mean", "recall_mean", "specificity_mean", "non_degenerate"]].to_string(index=False))
    logger.info(f"Summary written to {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
