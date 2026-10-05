"""
Real Nested Hyperparameter Tuning (last lever: tune, don't just default, the classifier)
===============================================================================================
Every classifier result elsewhere in this experiment used near-default hyperparameters.
This module runs a proper RandomizedSearchCV *inside* each outer CV fold -- the search's
own inner cross-validation only ever sees that outer fold's TRAINING patients, so no
information from an outer validation patient can influence which hyperparameters get
picked for evaluating that same patient (standard nested-CV discipline, required because
otherwise hyperparameter selection itself becomes a leakage channel).

StandardScaler -> SelectPercentile(f_classif) -> PCA -> SMOTE -> Classifier are all
INSIDE the searched pipeline (imblearn.pipeline.Pipeline, which -- unlike sklearn's own
Pipeline -- correctly skips SMOTE at transform/predict time), so every one of those steps
is refit for every inner-CV candidate, not just fit once per outer fold. SelectPercentile
and PCA are sklearn's own classes directly (not the project's AnovaFeatureSelector/
PcaFeatureReducer wrappers) purely because a Pipeline step needs no config-dict
constructor -- the hyperparameters used (percentile=75, n_components=0.95) are identical
to the values those wrappers use everywhere else in this experiment.

Operates on already-computed fold feature CSVs (outputs/features/echo_experiment/...),
so no video is re-decoded or re-processed here -- only the classifier-tuning stage
changes.
"""

from pathlib import Path
from typing import Any, Dict, List, Union

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.decomposition import PCA
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import SelectPercentile, f_classif
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.evaluation.cross_validation import iter_fold_dirs, load_fold_features
from src.evaluation.metrics import compute_fold_metrics
from src.evaluation.report import aggregate_metrics
from src.utils.logger import get_logger

logger = get_logger("echo_experiment_hp_tuning")

ANOVA_PERCENTILE = 75
PCA_VARIANCE = 0.95
SMOTE_K_NEIGHBORS = 5
INNER_CV_FOLDS = 3
N_ITER = 40

PARAM_DISTRIBUTIONS: Dict[str, Dict[str, list]] = {
    "random_forest": {
        "clf__n_estimators": [50, 100, 150, 200, 300, 400],
        "clf__max_depth": [3, 5, 7, 10, 15, None],
        "clf__min_samples_split": [2, 4, 6, 10],
        "clf__min_samples_leaf": [1, 2, 3, 5],
        "clf__max_features": ["sqrt", "log2", None],
        "clf__class_weight": [None, "balanced"],
    },
    "svm_rbf": {
        "clf__C": [0.01, 0.1, 0.5, 1, 2, 5, 10, 50, 100],
        "clf__gamma": ["scale", "auto", 0.001, 0.01, 0.1, 1],
        "clf__class_weight": [None, "balanced"],
    },
    "gradient_boosting": {
        "clf__n_estimators": [50, 100, 200, 300],
        "clf__learning_rate": [0.01, 0.05, 0.1, 0.2, 0.3],
        "clf__max_depth": [2, 3, 4, 5],
        "clf__subsample": [0.6, 0.8, 1.0],
        "clf__min_samples_leaf": [1, 2, 4],
    },
    "adaboost": {
        "clf__n_estimators": [25, 50, 100, 150, 200],
        "clf__learning_rate": [0.01, 0.05, 0.1, 0.5, 1.0],
    },
}

CLASSIFIER_FACTORY = {
    "random_forest": RandomForestClassifier,
    "svm_rbf": lambda **kw: SVC(kernel="rbf", probability=True, **kw),
    "gradient_boosting": GradientBoostingClassifier,
    "adaboost": AdaBoostClassifier,
}


def _build_search_pipeline(classifier_name: str, seed: int) -> ImbPipeline:
    clf = CLASSIFIER_FACTORY[classifier_name](random_state=seed)
    return ImbPipeline([
        ("scaler", StandardScaler()),
        ("anova", SelectPercentile(score_func=f_classif, percentile=ANOVA_PERCENTILE)),
        ("pca", PCA(n_components=PCA_VARIANCE, random_state=seed)),
        ("smote", SMOTE(k_neighbors=SMOTE_K_NEIGHBORS, random_state=seed)),
        ("clf", clf),
    ])


def tune_one_config(
    features_root: Union[str, Path], classifier_name: str, *, seed: int = 42, n_iter: int = N_ITER,
) -> pd.DataFrame:
    """Runs nested RandomizedSearchCV for `classifier_name` over every fold under
    `features_root`, returning a per-classifier-name summary (same schema as the
    rest of this study, via aggregate_metrics)."""
    fold_dirs = iter_fold_dirs(features_root)
    per_fold_records: List[Dict[str, Any]] = []
    best_params_per_fold = []

    for fold_dir in fold_dirs:
        X_train, y_train, X_val, y_val, _ = load_fold_features(fold_dir)
        val_df = pd.read_csv(fold_dir / "val_features.csv")

        pipeline = _build_search_pipeline(classifier_name, seed)
        inner_cv = StratifiedKFold(n_splits=INNER_CV_FOLDS, shuffle=True, random_state=seed)
        search = RandomizedSearchCV(
            pipeline, PARAM_DISTRIBUTIONS[classifier_name], n_iter=n_iter, cv=inner_cv,
            scoring="balanced_accuracy", random_state=seed, n_jobs=-1,
        )
        search.fit(X_train, y_train)
        best_params_per_fold.append(search.best_params_)

        best_pipeline = search.best_estimator_
        y_pred = best_pipeline.predict(X_val)
        y_score = best_pipeline.predict_proba(X_val)[:, 1]

        metrics, _confusion = compute_fold_metrics(y_val, y_pred, y_score)
        fold_id = int(str(fold_dir).replace("\\", "/").split("fold_")[-1])
        per_fold_records.append({"repeat": 0, "fold": fold_id, "classifier": f"{classifier_name}_tuned", **metrics})
        logger.info(f"fold={fold_id} best_params={search.best_params_} val_accuracy={metrics['accuracy']:.4f}")

    per_fold_df = pd.DataFrame(per_fold_records)
    summary_df = aggregate_metrics(per_fold_df, confidence_level=0.95)
    summary_df["best_params_per_fold"] = [best_params_per_fold] * len(summary_df)
    return summary_df
