"""
2D-Fundus / 3D-Echo Binomial-Projection Feature-Level Fusion: Main Driver
===============================================================================
Runs the full pipeline (see package __init__.py) across all 25 Fundus outer folds
(5x5 Repeated Stratified K-Fold, seed 42) and every classifier in the shared registry,
reporting mean +/- SD across all 25 folds, and flagging degenerate (majority-class)
results per this project's standing evaluation protocol (Recall >= 0.3 AND
Specificity >= 0.3).

Per fold:
  1. Fundus 2D grid (view x band) built from the frozen Baseline EMD-to-healthy
     definition, fold-scoped (Normal reference pool = training fold only).
  2. Class-conditional Optimal Transport (GW + Ridge) estimates a 3D Echo-style
     tensor for every Fundus patient (train and validation alike), against the
     fixed 104-patient Echo OT roster (unaffected by Fundus fold boundaries).
  3. Both the real Fundus 2D tensor and the OT-estimated Echo 3D tensor are
     projected, group by group, into a shared 3-D Bernoulli probability space via
     small per-group Logistic Regressions (fit on the training fold only).
  4. The two 3-D probability vectors are concatenated into one 6-D fused vector.
  5. ONE final classifier is fit on the fused training vectors and evaluated on the
     fused validation vectors.
"""
import sys
import warnings
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

import scripts.fundus_feature_search as fundus_search
from src.evaluation.metrics import compute_fold_metrics
from src.evaluation.report import aggregate_metrics
from src.utils.logger import get_logger

from scripts.dim2d3d_binomial_fusion.fundus_2d_features import build_fundus_2d
from scripts.dim2d3d_binomial_fusion.ot_bridge import (
    build_fixed_echo_roster_tensors, fit_class_conditional_mapping,
    estimate_echo_tensors_for_fundus_patients,
)
from scripts.dim2d3d_binomial_fusion.binomial_projector import (
    project_fundus_to_binomial, project_echo_to_binomial, fuse,
)

logger = get_logger("dim2d3d_binomial_fusion")

N_REPEATS, N_FOLDS, SEED = 5, 5, 42
RESULTS_DIR = REPO_ROOT / "outputs/evaluation/dim2d3d_binomial_fusion"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
PER_FOLD_PATH = RESULTS_DIR / "per_fold_metrics.csv"
SUMMARY_PATH = RESULTS_DIR / "summary_metrics.csv"


def run_one_fold(repeat: int, fold: int, echo_roster: Dict, classifier_names: List[str]) -> List[Dict[str, Any]]:
    train_ids, val_ids, y_train, y_val = fundus_search.load_fold_split(repeat, fold)
    id_to_label = dict(zip(train_ids, y_train))
    normal_train_ids = [pid for pid in train_ids if id_to_label[pid] == 0]
    abnormal_train_ids = [pid for pid in train_ids if id_to_label[pid] == 1]

    X2d_train, X2d_val = build_fundus_2d(train_ids, val_ids, normal_train_ids)
    X2d_all = np.concatenate([X2d_train, X2d_val], axis=0)
    y_all_for_fit = y_train  # only used for the train-fold LR/classifier fits below

    n_train = len(train_ids)
    flat_train = X2d_train.reshape(n_train, -1)
    id_to_row = {pid: i for i, pid in enumerate(train_ids)}
    X_normal_flat = flat_train[[id_to_row[pid] for pid in normal_train_ids]]
    X_abnormal_flat = flat_train[[id_to_row[pid] for pid in abnormal_train_ids]]

    normal_mapping = fit_class_conditional_mapping("Normal", X_normal_flat, echo_roster["normal_flat"])
    abnormal_mapping = fit_class_conditional_mapping("Abnormal", X_abnormal_flat, echo_roster["abnormal_flat"])

    flat_all = X2d_all.reshape(len(X2d_all), -1)
    X3d_est_all = estimate_echo_tensors_for_fundus_patients(normal_mapping, abnormal_mapping, flat_all)
    X3d_est_train = X3d_est_all[:n_train]

    fundus_proba_all = project_fundus_to_binomial(X2d_train, y_train, X2d_all, SEED)
    echo_proba_all = project_echo_to_binomial(X3d_est_train, y_train, X3d_est_all, SEED)
    fused_all = fuse(fundus_proba_all, echo_proba_all)
    fused_train, fused_val = fused_all[:n_train], fused_all[n_train:]

    records = []
    for clf_name in classifier_names:
        registry = fundus_search.classifier_registry(SEED)
        if clf_name not in registry:
            continue
        clf = registry[clf_name]
        try:
            clf.fit(fused_train, y_train)
            y_pred = clf.predict(fused_val)
            if hasattr(clf, "predict_proba"):
                y_score = clf.predict_proba(fused_val)[:, 1]
            else:
                y_score = clf.decision_function(fused_val)
            metrics, _ = compute_fold_metrics(y_val, y_pred, y_score)
            records.append({"repeat": repeat, "fold": fold, "classifier": clf_name, **metrics})
        except Exception as exc:
            logger.warning(
                f"repeat={repeat} fold={fold} classifier={clf_name}: fit/predict failed "
                f"({type(exc).__name__}: {exc}); skipping this (fold, classifier)."
            )
    return records


def main():
    logger.info("=== 2D-Fundus / 3D-Echo Binomial-Projection Fusion: building fixed Echo roster tensors ===")
    echo_roster = build_fixed_echo_roster_tensors()
    logger.info(
        f"Echo roster tensors ready: {len(echo_roster['normal_ids'])} Normal, "
        f"{len(echo_roster['abnormal_ids'])} Abnormal."
    )

    classifier_names = list(fundus_search.classifier_registry(SEED).keys())
    logger.info(f"Classifiers: {classifier_names}")

    done = set()
    if PER_FOLD_PATH.exists():
        existing = pd.read_csv(PER_FOLD_PATH)
        done = set(zip(existing["repeat"], existing["fold"]))
        logger.info(f"Resuming: {len(done)} (repeat, fold) combos already completed.")

    all_records: List[Dict[str, Any]] = []
    if PER_FOLD_PATH.exists():
        all_records = pd.read_csv(PER_FOLD_PATH).to_dict("records")

    for repeat in range(N_REPEATS):
        for fold in range(N_FOLDS):
            if (repeat, fold) in done:
                continue
            logger.info(f"=== repeat={repeat} fold={fold} ===")
            records = run_one_fold(repeat, fold, echo_roster, classifier_names)
            all_records.extend(records)
            pd.DataFrame(all_records).to_csv(PER_FOLD_PATH, index=False)

    per_fold_df = pd.DataFrame(all_records)
    summary_df = aggregate_metrics(per_fold_df, confidence_level=0.95)
    summary_df["non_degenerate"] = (summary_df["recall_mean"] >= 0.3) & (summary_df["specificity_mean"] >= 0.3)
    summary_df = summary_df.sort_values("accuracy_mean", ascending=False)
    summary_df.to_csv(SUMMARY_PATH, index=False)

    logger.info(
        "\n" + summary_df[[
            "classifier", "n_folds", "accuracy_mean", "accuracy_std", "roc_auc_mean",
            "mcc_mean", "recall_mean", "specificity_mean", "non_degenerate",
        ]].to_string(index=False)
    )
    logger.info(f"Summary written to {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
