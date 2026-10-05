"""
HIM-Distance Echo + Fundus OT/Binomial Fusion: Main Driver
================================================================
Same evaluation protocol as scripts/multimodal_fusion_experiment/run_fusion_experiment.py
(25-fold, 5x5 Repeated Stratified K-Fold, seed 42, patient-level, leakage-free), but
using the frozen 62-D HIM Echo representation and 12-D Baseline Fundus representation.

GW + Ridge stages reuse the frozen src/fusion/gw/ math (compute_echo_cost_matrix,
entropic_gw, compute_barycentric_pseudo_targets, fit_class_ridge_mapping) unmodified --
the ONE deliberate deviation is C_X: class_conditional.run_class_conditional_gw's own
compute_fundus_cost_matrix recomputes FFT histograms from raw images on every call
(~19 minutes for one fold's 2 class-conditional GW solves, observed), which would make
a 25-fold sweep take ~8 hours; fast_fundus_cost.py computes the IDENTICAL cost
definition from scripts/fundus_feature_search.py's already-cached histograms instead
(see _fast_class_conditional_gw below for the full reuse/deviation breakdown).
"""

import argparse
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
from src.evaluation.cross_validation import load_fold_features
from src.evaluation.metrics import compute_fold_metrics
from src.evaluation.report import aggregate_metrics
from src.core.exceptions import FeatureExtractionError
from src.feature_extraction.fundus.fundus_feature_pipeline import load_patient_universe as load_fundus_universe
from src.fusion.gw.costs import compute_echo_cost_matrix
from src.fusion.gw.pseudo_targets import compute_barycentric_pseudo_targets
from src.fusion.gw.ridge_mapping import fit_class_ridge_mapping
from src.fusion.gw.solver import entropic_gw
from src.utils.config_parser import load_yaml_config
from src.utils.logger import get_logger

from scripts.him_fusion_experiment.binomial_fusion import combine_binomial_probabilities
from scripts.him_fusion_experiment.classifiers import build_classifier_registry
from scripts.him_fusion_experiment.echo_target_build import build_and_cache_echo_targets
from scripts.him_fusion_experiment.fast_fundus_cost import compute_fundus_cost_matrix_cached

logger = get_logger("him_fusion_experiment")

N_REPEATS, N_FOLDS, SEED = 5, 5, 42
FUNDUS_FOLD_ROOT = REPO_ROOT / "outputs/features/fundus"
RESULTS_DIR = REPO_ROOT / "outputs/evaluation/him_fusion_experiment"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
PER_FOLD_PATH = RESULTS_DIR / "per_fold_metrics.csv"
SUMMARY_PATH = RESULTS_DIR / "summary_metrics.csv"


def _load_fundus_patients_df_and_bands():
    feature_config = load_yaml_config("configs/features/fundus_features.yaml")
    manifest_path = Path("datasets/processed/fundus/manifest_fundus_processed.csv")
    patients_df = load_fundus_universe(
        excel_path=feature_config["paths"]["excel_metadata"],
        preprocessing_manifest_path=manifest_path,
        label_column=feature_config["healthy_reference"]["label_column"],
        healthy_value=feature_config["healthy_reference"]["healthy_value"],
        patient_code_column=feature_config["healthy_reference"]["patient_code_column"],
    )
    bands_config = feature_config["frequency_bands"]
    return patients_df, bands_config


_ECHO_COST_CACHE: Dict[str, np.ndarray] = {}


def _get_echo_cost_matrix_cached(
    echo_target_ids: List[str], echo_graphs_by_patient: Dict[str, Dict[str, np.ndarray]],
) -> np.ndarray:
    """
    C_Y depends ONLY on the fixed Echo roster subset for one class (R=40 Normal,
    T_GENOT_target=64 Abnormal, Decision 016) -- never on the Fundus fold -- so it
    is identical across all 25 folds. Computing it fresh per fold (as the frozen
    run_class_conditional_gw's own per-call design does) cost ~159s for the 40-
    patient class alone (observed), dominating the whole pipeline's runtime for no
    reason; this process-lifetime cache computes each class's C_Y exactly once.
    """
    key = ",".join(sorted(echo_target_ids))
    if key not in _ECHO_COST_CACHE:
        _ECHO_COST_CACHE[key] = compute_echo_cost_matrix(echo_target_ids, echo_graphs_by_patient)
    return _ECHO_COST_CACHE[key]


def _fast_class_conditional_gw(
    fundus_train_ids: List[str], echo_target_ids: List[str],
    echo_target_vectors: Dict[str, np.ndarray], echo_graphs_by_patient: Dict[str, Dict[str, np.ndarray]],
) -> Dict[str, np.ndarray]:
    """
    Same mathematical steps as src.fusion.gw.class_conditional.run_class_conditional_gw
    (build C_X, build C_Y, solve entropic_gw, compute 62-D barycentric pseudo-targets),
    with two deviations from calling that frozen function directly: C_X is built from
    the cached Fundus histograms (fast_fundus_cost.py) instead of recomputing them from
    images every call, and C_Y is cached across folds (_get_echo_cost_matrix_cached)
    since it never varies with the Fundus fold. The solver and pseudo-target math are
    still the exact same frozen functions, called the exact same way.
    """
    if len(fundus_train_ids) < 2 or len(echo_target_ids) < 2:
        raise FeatureExtractionError(
            f"Need >=2 Fundus and >=2 Echo patients; got {len(fundus_train_ids)}, {len(echo_target_ids)}"
        )
    C_X = compute_fundus_cost_matrix_cached(fundus_train_ids)
    C_Y = _get_echo_cost_matrix_cached(echo_target_ids, echo_graphs_by_patient)
    gw_result = entropic_gw(C_X, C_Y)
    if not gw_result.converged:
        raise FeatureExtractionError(
            f"GW did not converge (row_err={gw_result.row_marginal_error:.3e}, "
            f"col_err={gw_result.col_marginal_error:.3e}, degenerate={gw_result.degenerate})"
        )
    Y = np.stack([echo_target_vectors[pid] for pid in echo_target_ids])
    pseudo = compute_barycentric_pseudo_targets(gw_result.P, Y)
    return {pid: pseudo[i] for i, pid in enumerate(fundus_train_ids)}


def _proba_abnormal(clf, X: np.ndarray) -> np.ndarray:
    if not hasattr(clf, "predict_proba"):
        raise RuntimeError(f"Classifier {type(clf).__name__} has no predict_proba.")
    return clf.predict_proba(X)[:, 1]


def run_one_fold(
    repeat: int, fold: int, fundus_patients_df: pd.DataFrame, bands_config: list,
    echo_target_vectors: Dict[str, np.ndarray], echo_graphs_by_patient: Dict[str, Dict[str, np.ndarray]],
    normal_echo_ids: List[str], abnormal_echo_ids: List[str],
    classifier_names: List[str],
) -> List[Dict[str, Any]]:
    fold_dir = FUNDUS_FOLD_ROOT / f"repeat_{repeat}" / f"fold_{fold}"
    X_train, y_train, X_val, y_val, _feature_names = load_fold_features(fold_dir)
    train_df = pd.read_csv(fold_dir / "train_features.csv")
    val_df = pd.read_csv(fold_dir / "val_features.csv")
    train_ids = train_df["patient_id"].astype(str).tolist()

    normal_train_ids = [pid for pid, y in zip(train_ids, y_train) if y == 0]
    abnormal_train_ids = [pid for pid, y in zip(train_ids, y_train) if y == 1]
    id_to_row = {pid: i for i, pid in enumerate(train_ids)}

    normal_pseudo = _fast_class_conditional_gw(
        normal_train_ids, normal_echo_ids, echo_target_vectors, echo_graphs_by_patient
    )
    abnormal_pseudo = _fast_class_conditional_gw(
        abnormal_train_ids, abnormal_echo_ids, echo_target_vectors, echo_graphs_by_patient
    )

    X_train_normal = X_train[[id_to_row[pid] for pid in normal_train_ids]]
    X_train_abnormal = X_train[[id_to_row[pid] for pid in abnormal_train_ids]]
    Y_normal = np.stack([normal_pseudo[pid] for pid in normal_train_ids])
    Y_abnormal = np.stack([abnormal_pseudo[pid] for pid in abnormal_train_ids])

    normal_ridge = fit_class_ridge_mapping("Normal", X_train_normal, Y_normal)
    abnormal_ridge = fit_class_ridge_mapping("Abnormal", X_train_abnormal, Y_abnormal)

    def estimate_echo(X: np.ndarray) -> np.ndarray:
        return np.concatenate([normal_ridge.predict(X), abnormal_ridge.predict(X)], axis=1)

    echo_est_train = estimate_echo(X_train)
    echo_est_val = estimate_echo(X_val)

    records = []
    for clf_name in classifier_names:
        registry_a = build_classifier_registry(SEED)
        registry_b = build_classifier_registry(SEED)
        if clf_name not in registry_a:
            continue
        clf_a, clf_b = registry_a[clf_name], registry_b[clf_name]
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
            logger.warning(f"repeat={repeat} fold={fold} classifier={clf_name}: failed ({type(exc).__name__}: {exc}); skipping.")

    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--classifiers", nargs="+", default=None)
    parser.add_argument("--repeats", type=int, default=N_REPEATS)
    parser.add_argument("--folds", type=int, default=N_FOLDS)
    args = parser.parse_args()

    echo_target_vectors, echo_graphs_by_patient = build_and_cache_echo_targets()
    roster = pd.read_csv("outputs/reports/echo_hmcqu/echo_ot_roster.csv")
    normal_echo_ids = roster.loc[roster["role"] == "R", "patient_id"].tolist()
    abnormal_echo_ids = roster.loc[roster["role"] == "T_GENOT_target", "patient_id"].tolist()

    fundus_patients_df, bands_config = _load_fundus_patients_df_and_bands()

    all_classifier_names = list(build_classifier_registry(SEED).keys())
    classifier_names = args.classifiers or all_classifier_names
    logger.info(f"Classifiers: {classifier_names}")

    all_records: List[Dict[str, Any]] = []
    for repeat in range(args.repeats):
        for fold in range(args.folds):
            logger.info(f"=== repeat={repeat} fold={fold} ===")
            records = run_one_fold(
                repeat, fold, fundus_patients_df, bands_config,
                echo_target_vectors, echo_graphs_by_patient,
                normal_echo_ids, abnormal_echo_ids, classifier_names,
            )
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
