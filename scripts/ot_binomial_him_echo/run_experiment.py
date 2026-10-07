"""
OT + Binomial Fusion, Echo-Side Ablation: HIM distance-to-healthy instead of
graph-topology features. Single-variable swap of scripts.multimodal_fusion_experiment
.run_fusion_experiment.py -- everything (Fundus features, GW+Ridge bridge, binomial
combination rule, classifier registry, 25-fold protocol) reused unmodified; only the
Echo-side feature source changes (echo_him_lookup instead of echo_topology_lookup).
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

from scripts.multimodal_fusion_experiment.binomial_fusion import combine_binomial_probabilities
from scripts.multimodal_fusion_experiment.classifiers import build_classifier_registry
from scripts.multimodal_fusion_experiment.fundus_rgb_combined import build_rgb_combined_raw
from scripts.multimodal_fusion_experiment.gw_echo_mapping import estimate_echo_vectors, fit_class_conditional_gw_mapping

from scripts.ot_binomial_him_echo.echo_him_lookup import load_fixed_echo_him_vectors

logger = get_logger("ot_binomial_him_echo")

N_REPEATS, N_FOLDS, SEED = 5, 5, 42
RESULTS_DIR = REPO_ROOT / "outputs/evaluation/ot_binomial_him_echo"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
PER_FOLD_PATH = RESULTS_DIR / "per_fold_metrics.csv"
SUMMARY_PATH = RESULTS_DIR / "summary_metrics.csv"


def _proba_abnormal(clf, X: np.ndarray) -> np.ndarray:
    if not hasattr(clf, "predict_proba"):
        raise RuntimeError(f"Classifier {type(clf).__name__} has no predict_proba; binomial fusion requires one.")
    return clf.predict_proba(X)[:, 1]


def run_one_fold(
    repeat: int, fold: int, echo_vectors: Dict[str, np.ndarray], classifier_names: List[str],
) -> List[Dict[str, Any]]:
    train_ids, val_ids, y_train, y_val = fundus_search.load_fold_split(repeat, fold)
    id_to_label = dict(zip(train_ids, y_train))
    normal_train_ids = [pid for pid in train_ids if id_to_label[pid] == 0]
    abnormal_train_ids = [pid for pid in train_ids if id_to_label[pid] == 1]

    X_train, X_val, all_ids = build_rgb_combined_raw(train_ids, val_ids, normal_train_ids, abnormal_train_ids)
    id_to_row = {pid: i for i, pid in enumerate(train_ids)}
    X_train_normal = X_train[[id_to_row[pid] for pid in normal_train_ids]]
    X_train_abnormal = X_train[[id_to_row[pid] for pid in abnormal_train_ids]]

    echo_target_roster = pd.read_csv(REPO_ROOT / "outputs/reports/echo_hmcqu/echo_ot_roster.csv")
    normal_echo_ids = echo_target_roster.loc[echo_target_roster["role"] == "R", "patient_id"].tolist()
    abnormal_echo_ids = echo_target_roster.loc[echo_target_roster["role"] == "T_GENOT_target", "patient_id"].tolist()

    normal_mapping = fit_class_conditional_gw_mapping(
        "Normal", normal_train_ids, X_train_normal, normal_echo_ids, echo_vectors
    )
    abnormal_mapping = fit_class_conditional_gw_mapping(
        "Abnormal", abnormal_train_ids, X_train_abnormal, abnormal_echo_ids, echo_vectors
    )

    echo_est_train = estimate_echo_vectors(normal_mapping, abnormal_mapping, X_train)
    echo_est_val = estimate_echo_vectors(normal_mapping, abnormal_mapping, X_val)

    records = []
    for clf_name in classifier_names:
        registry = build_classifier_registry(SEED)
        if clf_name not in registry:
            continue
        clf_a = registry[clf_name]
        registry_b = build_classifier_registry(SEED)
        clf_b = registry_b[clf_name]

        try:
            clf_a.fit(X_train, y_train)
            clf_b.fit(echo_est_train, y_train)

            p_a = _proba_abnormal(clf_a, X_val)
            p_b = _proba_abnormal(clf_b, echo_est_val)
            p_combined = combine_binomial_probabilities(p_a, p_b)
            y_pred = (p_combined >= 0.5).astype(int)

            metrics, _confusion = compute_fold_metrics(y_val, y_pred, p_combined)
            records.append({"repeat": repeat, "fold": fold, "classifier": clf_name, **metrics})
        except (np.linalg.LinAlgError, ValueError) as exc:
            logger.warning(f"repeat={repeat} fold={fold} classifier={clf_name}: fit/predict failed ({type(exc).__name__}: {exc}); skipping this (fold, classifier).")

    return records


def main():
    echo_vectors, _names = load_fixed_echo_him_vectors()
    all_classifier_names = list(build_classifier_registry(SEED).keys())
    classifier_names = all_classifier_names
    logger.info(f"Classifiers: {classifier_names}")
    logger.info(f"Echo HIM vectors ready: {len(echo_vectors)} roster patients, dim={next(iter(echo_vectors.values())).shape}")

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
            records = run_one_fold(repeat, fold, echo_vectors, classifier_names)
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
