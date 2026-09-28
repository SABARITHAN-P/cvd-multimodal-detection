"""
Echo Phase 2: Classical ML Evaluation Pipeline (baseline, Decision 012/013)
==============================================================================
Consumes the fold outputs produced by Phase 1
(src/feature_extraction/echo/echo_cv_feature_pipeline.py) and runs, for every
(repeat, fold, classifier) combination, the same strict, leakage-safe pipeline
already established for the Fundus branch (src/evaluation/fundus_evaluation_pipeline.py):

    StandardScaler -> ANOVA -> PCA -> SMOTE -> Classifier

Every step is fit on the training split only; the validation split is only ever
transformed (SMOTE is never applied to it at all).

This is a NEW file, not a modification of fundus_evaluation_pipeline.py -- that module's
own logic is untouched. It exists (rather than pointing the Fundus module at Echo's
config) purely to additionally record the per-fold audit fields this baseline run
requires (original feature count, ANOVA-selected feature count, PCA component count,
train sample counts before/after SMOTE, validation sample count) -- fields
fundus_evaluation_pipeline.py does not currently capture for either branch. Every
underlying primitive (AnovaFeatureSelector, PcaFeatureReducer, build_classifier,
compute_fold_metrics, aggregate_metrics, save_confusion_matrices, plot_roc_curves,
iter_fold_dirs, load_fold_features) is imported and reused UNMODIFIED from its existing
location; none of that shared code is duplicated or reimplemented here.

Results are written to outputs/evaluation/echo/ (configs/evaluation/echo_evaluation.yaml),
never overwriting outputs/evaluation/fundus/.
"""

import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.metrics import roc_curve
from sklearn.preprocessing import StandardScaler

from src.classifiers.classifier_factory import build_classifier
from src.core.exceptions import FeatureExtractionError
from src.evaluation.cross_validation import iter_fold_dirs, load_fold_features
from src.evaluation.metrics import compute_fold_metrics
from src.evaluation.report import aggregate_metrics, plot_roc_curves, save_confusion_matrices
from src.feature_selection.shared.anova_selector import AnovaFeatureSelector
from src.feature_selection.shared.pca_reducer import PcaFeatureReducer
from src.utils.config_parser import load_yaml_config
from src.utils.io_handler import save_json
from src.utils.logger import get_logger
from src.utils.seed_manager import seed_everything

logger = get_logger("echo_evaluation_pipeline")

FOLD_DIR_PATTERN = re.compile(r"repeat_(\d+)/fold_(\d+)$")


def _parse_repeat_fold(fold_dir: Path) -> Tuple[int, int]:
    match = FOLD_DIR_PATTERN.search(str(fold_dir).replace("\\", "/"))
    if not match:
        raise FeatureExtractionError(f"Could not parse repeat/fold identifiers from path: {fold_dir}")
    return int(match.group(1)), int(match.group(2))


def _read_patient_ids(fold_dir: Path, split: str) -> List[str]:
    df = pd.read_csv(fold_dir / f"{split}_features.csv")
    return df["patient_id"].astype(str).tolist()


def run_single_fold_classifier(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    val_patient_ids: List[str],
    classifier_name: str,
    classifier_params: Dict[str, Any],
    config: Dict[str, Any],
    seed: int,
) -> Tuple[Dict[str, float], Dict[str, Any], np.ndarray, pd.DataFrame, pd.DataFrame]:
    """
    Runs the strict StandardScaler -> ANOVA -> PCA -> SMOTE -> Classifier pipeline for
    one (fold, classifier) combination. All fitting happens on (X_train, y_train) only;
    X_val is only ever transformed.

    Returns:
        metrics dict, audit dict (feature/sample counts), confusion matrix,
        per-patient predictions dataframe, ROC curve points dataframe.
    """
    n_features_original = X_train.shape[1]
    n_train_before_smote = X_train.shape[0]
    n_val = X_val.shape[0]

    scaler = StandardScaler()
    X_train_t = scaler.fit_transform(X_train)
    X_val_t = scaler.transform(X_val)

    n_features_anova_selected = n_features_original
    anova_cfg = config.get("feature_selection", {}).get("anova", {})
    if anova_cfg.get("enabled", False):
        selector = AnovaFeatureSelector(load_yaml_config(anova_cfg["config_path"]))
        X_train_t = selector.fit_transform(X_train_t, y_train)
        X_val_t = selector.transform(X_val_t)
        n_features_anova_selected = X_train_t.shape[1]

    n_pca_components = None
    pca_cfg = config.get("feature_selection", {}).get("pca", {})
    if pca_cfg.get("enabled", False):
        reducer = PcaFeatureReducer(load_yaml_config(pca_cfg["config_path"]))
        X_train_t = reducer.fit_transform(X_train_t)
        X_val_t = reducer.transform(X_val_t)
        n_pca_components = X_train_t.shape[1]

    smote_cfg = config.get("smote", {})
    y_train_resampled = y_train
    n_train_after_smote = n_train_before_smote
    if smote_cfg.get("enabled", False):
        minority_count = int(min(np.bincount(y_train)))
        k_neighbors = int(smote_cfg.get("k_neighbors", 5))
        effective_k = min(k_neighbors, minority_count - 1)
        if effective_k < 1:
            raise FeatureExtractionError(
                f"Training fold minority class has only {minority_count} sample(s); "
                f"SMOTE requires at least 2 to form neighbors."
            )
        if effective_k < k_neighbors:
            logger.warning(
                f"SMOTE k_neighbors={k_neighbors} exceeds minority_count-1={minority_count - 1}; "
                f"clamping to k_neighbors={effective_k}."
            )
        smote = SMOTE(k_neighbors=effective_k, random_state=int(smote_cfg.get("random_state", seed)))
        X_train_t, y_train_resampled = smote.fit_resample(X_train_t, y_train)
        n_train_after_smote = X_train_t.shape[0]

    classifier = build_classifier(classifier_name, classifier_params)
    classifier.fit(X_train_t, y_train_resampled)

    y_pred = classifier.predict(X_val_t)
    if hasattr(classifier, "predict_proba"):
        y_score = classifier.predict_proba(X_val_t)[:, 1]
    else:
        y_score = classifier.decision_function(X_val_t)

    metrics, confusion = compute_fold_metrics(y_val, y_pred, y_score)

    audit = {
        "n_features_original": n_features_original,
        "n_features_anova_selected": n_features_anova_selected,
        "n_pca_components": n_pca_components,
        "n_train_before_smote": n_train_before_smote,
        "n_train_after_smote": n_train_after_smote,
        "n_val": n_val,
    }

    predictions_df = pd.DataFrame(
        {
            "patient_id": val_patient_ids,
            "y_true": y_val,
            "y_pred": y_pred,
            "y_score": y_score,
        }
    )

    if len(np.unique(y_val)) > 1:
        fpr, tpr, _ = roc_curve(y_val, y_score)
        roc_df = pd.DataFrame({"fpr": fpr, "tpr": tpr})
    else:
        roc_df = pd.DataFrame({"fpr": [], "tpr": []})

    return metrics, audit, confusion, predictions_df, roc_df


def run_evaluation(config: Dict[str, Any]) -> None:
    """Runs the full Echo baseline evaluation across every fold and every configured classifier."""
    seed = int(config.get("random_seed", 42))
    seed_everything(seed)

    features_root = config["paths"]["features_root"]
    output_dir = Path(config["paths"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    fold_dirs = iter_fold_dirs(features_root)
    logger.info(f"Discovered {len(fold_dirs)} fold directories under {features_root}")

    per_fold_records: List[Dict[str, Any]] = []
    confusion_records: List[Dict[str, Any]] = []
    all_predictions: List[pd.DataFrame] = []
    all_roc_points: List[pd.DataFrame] = []

    for fold_dir in fold_dirs:
        repeat_id, fold_id = _parse_repeat_fold(fold_dir)
        X_train, y_train, X_val, y_val, feature_names = load_fold_features(fold_dir)
        val_patient_ids = _read_patient_ids(fold_dir, "val")
        if len(val_patient_ids) != X_val.shape[0]:
            raise FeatureExtractionError(f"Patient ID count mismatch for {fold_dir}")

        for clf_cfg in config["classifiers"]:
            clf_name = clf_cfg["name"]
            clf_params = clf_cfg.get("params", {})

            metrics, audit, confusion, predictions_df, roc_df = run_single_fold_classifier(
                X_train, y_train, X_val, y_val, val_patient_ids, clf_name, clf_params, config, seed
            )

            per_fold_records.append(
                {"repeat": repeat_id, "fold": fold_id, "classifier": clf_name, **audit, **metrics}
            )

            tn, fp, fn, tp = confusion.ravel()
            confusion_records.append(
                {"repeat": repeat_id, "fold": fold_id, "classifier": clf_name, "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}
            )

            predictions_df = predictions_df.assign(repeat=repeat_id, fold=fold_id, classifier=clf_name)
            all_predictions.append(predictions_df)

            roc_df = roc_df.assign(repeat=repeat_id, fold=fold_id, classifier=clf_name)
            all_roc_points.append(roc_df)

        logger.info(f"repeat={repeat_id} fold={fold_id}: evaluated {len(config['classifiers'])} classifier(s)")

    per_fold_df = pd.DataFrame(per_fold_records)
    per_fold_path = output_dir / "per_fold_metrics.csv"
    per_fold_df.to_csv(per_fold_path, index=False)

    reporting_cfg = config.get("reporting", {})
    summary_df = aggregate_metrics(per_fold_df, confidence_level=float(reporting_cfg.get("confidence_level", 0.95)))
    summary_path = output_dir / "summary_metrics.csv"
    summary_df.to_csv(summary_path, index=False)

    if reporting_cfg.get("save_predictions", True):
        predictions_df_all = pd.concat(all_predictions, ignore_index=True)
        predictions_df_all.to_csv(output_dir / "predictions.csv", index=False)

    save_confusion_matrices(confusion_records, output_dir / "confusion_matrix.csv")

    roc_curve_df = pd.concat(all_roc_points, ignore_index=True)
    if reporting_cfg.get("save_roc_curve_data", True):
        roc_curve_df.to_csv(output_dir / "roc_curve_data.csv", index=False)

    if reporting_cfg.get("plot_roc_curves", False):
        plot_roc_curves(roc_curve_df, output_dir / "plots")

    save_json(
        {"n_folds": len(fold_dirs), "n_classifiers": len(config["classifiers"]), "seed": seed},
        output_dir / "run_manifest.json",
    )

    logger.info(f"Evaluation complete. per_fold_metrics -> {per_fold_path}, summary_metrics -> {summary_path}")
