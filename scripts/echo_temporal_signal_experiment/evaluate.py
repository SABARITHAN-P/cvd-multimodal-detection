"""
Experimental Echo Evaluation (broad classifier sweep, NOT the frozen evaluator)
====================================================================================
Mirrors src.evaluation.echo_evaluation_pipeline's strict per-fold discipline
(StandardScaler -> ANOVA -> PCA -> SMOTE -> Classifier, all fit on the training
split only) but:
  - uses scripts.echo_temporal_signal_experiment.classifiers.build_experimental_classifier
    (broad classical set) instead of the frozen 4-classifier factory;
  - uses ANOVA's "percentile" selection strategy (score-ratio-based, not a fixed
    k) since this experiment's signal configs have varying channel counts (as few
    as 2, as many as 10 before HIM distance -- never concatenated beyond that), so
    a single fixed k_features value sized for the frozen 62-D space does not apply.

Reused UNMODIFIED: src.evaluation.cross_validation.{load_fold_features, iter_fold_dirs},
src.evaluation.metrics.compute_fold_metrics, src.evaluation.report.{aggregate_metrics,
save_confusion_matrices, plot_roc_curves}, src.feature_selection.shared.{AnovaFeatureSelector,
PcaFeatureReducer}. Writes to a caller-supplied output_dir under
outputs/evaluation/echo_experiment/, never outputs/evaluation/echo/.
"""

from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.metrics import roc_curve
from sklearn.preprocessing import StandardScaler

from src.core.exceptions import FeatureExtractionError
from src.evaluation.cross_validation import iter_fold_dirs, load_fold_features
from src.evaluation.metrics import compute_fold_metrics
from src.evaluation.report import aggregate_metrics, save_confusion_matrices
from src.feature_selection.shared.anova_selector import AnovaFeatureSelector
from src.feature_selection.shared.pca_reducer import PcaFeatureReducer
from src.utils.io_handler import save_json
from src.utils.logger import get_logger

from scripts.echo_temporal_signal_experiment.classifiers import build_experimental_classifier

logger = get_logger("echo_experiment_evaluation")

ANOVA_CONFIG = {"selection_strategy": "percentile", "percentile": 75, "score_func": "f_classif"}
PCA_CONFIG = {"variance_threshold": 0.95, "whiten": False, "svd_solver": "auto", "random_state": 42}
SMOTE_K_NEIGHBORS = 5


def _run_single_fold_classifier(
    X_train: np.ndarray, y_train: np.ndarray, X_val: np.ndarray, y_val: np.ndarray,
    val_patient_ids: List[str], classifier_name: str, classifier_params: Dict[str, Any], seed: int,
) -> Tuple[Dict[str, float], Dict[str, Any], np.ndarray, pd.DataFrame, pd.DataFrame]:
    n_features_original = X_train.shape[1]
    n_train_before_smote = X_train.shape[0]

    scaler = StandardScaler()
    X_train_t = scaler.fit_transform(X_train)
    X_val_t = scaler.transform(X_val)

    selector = AnovaFeatureSelector(ANOVA_CONFIG)
    X_train_t = selector.fit_transform(X_train_t, y_train)
    X_val_t = selector.transform(X_val_t)
    n_features_selected = X_train_t.shape[1]

    reducer = PcaFeatureReducer(PCA_CONFIG)
    X_train_t = reducer.fit_transform(X_train_t)
    X_val_t = reducer.transform(X_val_t)
    n_pca_components = X_train_t.shape[1]

    minority_count = int(min(np.bincount(y_train)))
    effective_k = min(SMOTE_K_NEIGHBORS, minority_count - 1)
    if effective_k < 1:
        raise FeatureExtractionError(
            f"Training fold minority class has only {minority_count} sample(s); SMOTE needs >= 2."
        )
    smote = SMOTE(k_neighbors=effective_k, random_state=seed)
    X_train_t, y_train_resampled = smote.fit_resample(X_train_t, y_train)

    classifier = build_experimental_classifier(classifier_name, classifier_params, seed=seed)
    classifier.fit(X_train_t, y_train_resampled)

    y_pred = classifier.predict(X_val_t)
    if hasattr(classifier, "predict_proba"):
        y_score = classifier.predict_proba(X_val_t)[:, 1]
    else:
        y_score = classifier.decision_function(X_val_t)

    metrics, confusion = compute_fold_metrics(y_val, y_pred, y_score)
    audit = {
        "n_features_original": n_features_original,
        "n_features_anova_selected": n_features_selected,
        "n_pca_components": n_pca_components,
        "n_train_before_smote": n_train_before_smote,
        "n_train_after_smote": X_train_t.shape[0],
        "n_val": X_val.shape[0],
    }
    predictions_df = pd.DataFrame(
        {"patient_id": val_patient_ids, "y_true": y_val, "y_pred": y_pred, "y_score": y_score}
    )
    if len(np.unique(y_val)) > 1:
        fpr, tpr, _ = roc_curve(y_val, y_score)
        roc_df = pd.DataFrame({"fpr": fpr, "tpr": tpr})
    else:
        roc_df = pd.DataFrame({"fpr": [], "tpr": []})
    return metrics, audit, confusion, predictions_df, roc_df


def run_experimental_evaluation(
    features_root: "str | Path",
    output_dir: "str | Path",
    classifier_names: List[str],
    *,
    view_arm: str,
    signal_config_name: str,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Evaluates every (fold, classifier) combination under `features_root`
    (output of feature_pipeline.run_experimental_cv_feature_extraction),
    writing per_fold_metrics.csv / summary_metrics.csv / confusion_matrix.csv /
    predictions.csv under `output_dir`. Returns the summary DataFrame.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    fold_dirs = iter_fold_dirs(features_root)
    logger.info(f"[{view_arm}/{signal_config_name}] {len(fold_dirs)} fold dir(s), {len(classifier_names)} classifier(s)")

    per_fold_records: List[Dict[str, Any]] = []
    confusion_records: List[Dict[str, Any]] = []
    all_predictions: List[pd.DataFrame] = []
    all_roc_points: List[pd.DataFrame] = []

    import re

    fold_pattern = re.compile(r"repeat_(\d+)/fold_(\d+)$")

    for fold_dir in fold_dirs:
        match = fold_pattern.search(str(fold_dir).replace("\\", "/"))
        repeat_id, fold_id = int(match.group(1)), int(match.group(2))

        X_train, y_train, X_val, y_val, _ = load_fold_features(fold_dir)
        val_patient_ids = pd.read_csv(fold_dir / "val_features.csv")["patient_id"].astype(str).tolist()

        for clf_name in classifier_names:
            metrics, audit, confusion, predictions_df, roc_df = _run_single_fold_classifier(
                X_train, y_train, X_val, y_val, val_patient_ids, clf_name, {}, seed
            )
            per_fold_records.append(
                {"repeat": repeat_id, "fold": fold_id, "view_arm": view_arm,
                 "signal_config": signal_config_name, "classifier": clf_name, **audit, **metrics}
            )
            tn, fp, fn, tp = confusion.ravel()
            confusion_records.append(
                {"repeat": repeat_id, "fold": fold_id, "classifier": clf_name,
                 "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}
            )
            all_predictions.append(predictions_df.assign(repeat=repeat_id, fold=fold_id, classifier=clf_name))
            all_roc_points.append(roc_df.assign(repeat=repeat_id, fold=fold_id, classifier=clf_name))

    per_fold_df = pd.DataFrame(per_fold_records)
    per_fold_df.to_csv(output_dir / "per_fold_metrics.csv", index=False)

    summary_df = aggregate_metrics(per_fold_df, confidence_level=0.95)
    summary_df.insert(0, "signal_config", signal_config_name)
    summary_df.insert(0, "view_arm", view_arm)
    summary_df.to_csv(output_dir / "summary_metrics.csv", index=False)

    pd.concat(all_predictions, ignore_index=True).to_csv(output_dir / "predictions.csv", index=False)
    save_confusion_matrices(confusion_records, output_dir / "confusion_matrix.csv")
    pd.concat(all_roc_points, ignore_index=True).to_csv(output_dir / "roc_curve_data.csv", index=False)

    save_json(
        {"view_arm": view_arm, "signal_config": signal_config_name, "n_folds": len(fold_dirs),
         "n_classifiers": len(classifier_names), "seed": seed},
        output_dir / "run_manifest.json",
    )
    logger.info(f"[{view_arm}/{signal_config_name}] evaluation complete -> {output_dir}")
    return summary_df
