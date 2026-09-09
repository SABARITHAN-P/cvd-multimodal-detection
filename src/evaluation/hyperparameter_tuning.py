"""
Leakage-Safe Nested Cross-Validation Hyperparameter Tuning
==============================================================
Tunes ANOVA's k (feature count) jointly with each classifier's
hyperparameters, for all three fundus feature representations, without
touching preprocessing, feature extraction, PCA, or SMOTE configuration --
none of which are modified or re-run by this module.

Methodology (nested CV, explained in detail since sklearn's GridSearchCV/
RandomizedSearchCV cannot be used directly here -- AnovaFeatureSelector and
PcaFeatureReducer are plain fit/transform helpers, not sklearn BaseEstimator
subclasses with get_params/set_params, and modifying them to fit that
protocol is out of scope for this frozen-pipeline experiment branch):

For every OUTER fold (the same 25 already-extracted, leakage-safe folds
produced by the frozen Phase 1 feature-extraction pipeline):
  1. Load (X_train, y_train, X_val, y_val) exactly as the thesis evaluation
     pipeline does (reusing cross_validation.load_fold_features unmodified).
  2. Randomly sample `n_iter` candidate (anova_k_fraction, classifier_params)
     combinations from the configured search space.
  3. For each candidate, score it via an INNER stratified k-fold CV that
     further splits ONLY the outer training set (X_train, y_train) --
     X_val/y_val are never read during this step. Mean inner-fold ROC-AUC
     is the selection criterion.
  4. Pick the candidate with the best mean inner score.
  5. Refit the full pipeline (StandardScaler -> ANOVA(k*) -> PCA(fixed) ->
     SMOTE(fixed) -> Classifier(params*)) on the ENTIRE outer training set,
     and evaluate exactly once on the untouched outer validation set.

This guarantees the outer validation fold is used only for final scoring,
never for hyperparameter selection -- the same leakage-safety guarantee the
frozen thesis pipeline enforces for the healthy reference.

Reuses, unmodified: AnovaFeatureSelector, PcaFeatureReducer, build_classifier,
compute_fold_metrics, iter_fold_dirs, load_fold_features, aggregate_metrics.
"""

import itertools
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from src.classifiers.classifier_factory import build_classifier
from src.core.exceptions import FeatureExtractionError
from src.evaluation.cross_validation import iter_fold_dirs, load_fold_features
from src.evaluation.metrics import compute_fold_metrics
from src.evaluation.report import aggregate_metrics
from src.feature_selection.shared.anova_selector import AnovaFeatureSelector
from src.feature_selection.shared.pca_reducer import PcaFeatureReducer
from src.utils.config_parser import load_yaml_config
from src.utils.io_handler import save_json
from src.utils.logger import get_logger
from src.utils.seed_manager import seed_everything

logger = get_logger("hyperparameter_tuning")


def sample_candidates(search_space: Dict[str, List[Any]], anova_k_fractions: List[float], n_iter: int, rng: np.random.Generator) -> List[Dict[str, Any]]:
    """Randomly samples n_iter (anova_k_fraction, classifier_params) candidates from the search space."""
    # Sample by integer index into the original Python lists, never via
    # np.random.Generator.choice() on the raw option lists directly: several
    # search-space entries mix types (e.g. gamma: ["scale", "auto", 0.01]),
    # and numpy silently casts such mixed-type lists to a single common
    # dtype (typically strings) before choosing -- corrupting numeric values
    # into their string representation. Index-based selection avoids this
    # entirely since the original Python objects are never touched by numpy.
    param_names = list(search_space.keys())
    candidates = []
    for _ in range(n_iter):
        params = {}
        for name in param_names:
            options = search_space[name]
            params[name] = options[int(rng.integers(0, len(options)))]
        k_fraction = anova_k_fractions[int(rng.integers(0, len(anova_k_fractions)))]
        candidates.append({"anova_k_fraction": float(k_fraction), "classifier_params": params})
    return candidates


def _resolve_anova_k(k_fraction: float, n_features: int) -> int:
    return max(1, round(k_fraction * n_features))


def _apply_smote(X: np.ndarray, y: np.ndarray, k_neighbors: int, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    minority_count = int(min(np.bincount(y)))
    effective_k = min(k_neighbors, minority_count - 1)
    if effective_k < 1:
        return X, y  # too few minority samples in this (inner) split -- skip SMOTE rather than crash
    smote = SMOTE(k_neighbors=effective_k, random_state=seed)
    return smote.fit_resample(X, y)


SEEDED_CLASSIFIERS = {"decision_tree", "random_forest", "svm"}  # KNN has no random_state parameter


def _with_fixed_seed(classifier_name: str, classifier_params: Dict[str, Any], seed: int) -> Dict[str, Any]:
    """
    Injects a fixed random_state so results are reproducible: DecisionTree's
    splitter="random" option, RandomForest's bootstrap sampling, and SVM's
    probability=True (internal Platt-scaling CV) are all stochastic without
    one. random_state itself is never tuned -- it stays fixed at `seed`.
    """
    if classifier_name in SEEDED_CLASSIFIERS:
        return {**classifier_params, "random_state": seed}
    return classifier_params


def _fit_and_score(
    X_train: np.ndarray, y_train: np.ndarray, X_eval: np.ndarray, y_eval: np.ndarray,
    anova_k_fraction: float, classifier_name: str, classifier_params: Dict[str, Any],
    pca_config: Dict[str, Any], smote_config: Dict[str, Any], seed: int,
) -> float:
    """Fits the full pipeline on (X_train, y_train) and returns ROC-AUC on (X_eval, y_eval)."""
    scaler = StandardScaler()
    X_train_t = scaler.fit_transform(X_train)
    X_eval_t = scaler.transform(X_eval)

    k = _resolve_anova_k(anova_k_fraction, X_train_t.shape[1])
    selector = AnovaFeatureSelector({"selection_strategy": "k_best", "k_features": k, "score_func": "f_classif"})
    X_train_t = selector.fit_transform(X_train_t, y_train)
    X_eval_t = selector.transform(X_eval_t)

    reducer = PcaFeatureReducer(pca_config)
    X_train_t = reducer.fit_transform(X_train_t)
    X_eval_t = reducer.transform(X_eval_t)

    if smote_config.get("enabled", False):
        X_train_t, y_train_res = _apply_smote(X_train_t, y_train, int(smote_config.get("k_neighbors", 5)), seed)
    else:
        y_train_res = y_train

    classifier = build_classifier(classifier_name, _with_fixed_seed(classifier_name, classifier_params, seed))
    classifier.fit(X_train_t, y_train_res)

    if len(np.unique(y_eval)) < 2:
        return float("nan")
    if hasattr(classifier, "predict_proba"):
        y_score = classifier.predict_proba(X_eval_t)[:, 1]
    else:
        y_score = classifier.decision_function(X_eval_t)

    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(y_eval, y_score))


def inner_search(
    X_train: np.ndarray, y_train: np.ndarray, classifier_name: str,
    search_space: Dict[str, List[Any]], anova_k_fractions: List[float],
    pca_config: Dict[str, Any], smote_config: Dict[str, Any],
    n_iter: int, inner_cv_folds: int, seed: int,
) -> Tuple[Dict[str, Any], float]:
    """
    Selects the best (anova_k_fraction, classifier_params) candidate using
    ONLY X_train/y_train (the outer training fold), via inner stratified CV.
    Returns (best_candidate, best_mean_inner_score).
    """
    rng = np.random.default_rng(seed)
    candidates = sample_candidates(search_space, anova_k_fractions, n_iter, rng)

    min_class_count = int(min(np.bincount(y_train)))
    effective_inner_folds = max(2, min(inner_cv_folds, min_class_count))
    inner_splitter = StratifiedKFold(n_splits=effective_inner_folds, shuffle=True, random_state=seed)

    best_candidate, best_score = None, -np.inf
    for candidate in candidates:
        fold_scores = []
        for inner_train_idx, inner_val_idx in inner_splitter.split(X_train, y_train):
            X_it, X_iv = X_train[inner_train_idx], X_train[inner_val_idx]
            y_it, y_iv = y_train[inner_train_idx], y_train[inner_val_idx]
            try:
                score = _fit_and_score(
                    X_it, y_it, X_iv, y_iv,
                    candidate["anova_k_fraction"], classifier_name, candidate["classifier_params"],
                    pca_config, smote_config, seed,
                )
            except Exception as e:
                logger.warning(f"Candidate failed on an inner fold ({classifier_name}): {e}")
                score = float("nan")
            fold_scores.append(score)

        mean_score = float(np.nanmean(fold_scores)) if not all(np.isnan(fold_scores)) else -np.inf
        if mean_score > best_score:
            best_score, best_candidate = mean_score, candidate

    return best_candidate, best_score


def run_tuned_evaluation_for_representation(
    representation: Dict[str, Any], classifiers: List[str], config: Dict[str, Any],
) -> pd.DataFrame:
    """Runs nested-CV tuning across all outer folds for one representation, writes outputs, returns per-fold metrics."""
    seed = int(config.get("random_seed", 42))
    n_iter = int(config.get("n_iter", 15))
    inner_cv_folds = int(config.get("inner_cv_folds", 3))
    anova_k_fractions = config.get("anova_k_fractions", [0.25, 0.5, 0.75, 1.0])
    pca_config = load_yaml_config(config["pca"]["config_path"])
    smote_config = config.get("smote", {"enabled": True, "k_neighbors": 5})
    search_spaces = config["search_spaces"]

    output_dir = Path(representation["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    fold_dirs = iter_fold_dirs(representation["features_root"])

    per_fold_records: List[Dict[str, Any]] = []
    best_params_records: List[Dict[str, Any]] = []

    for fold_dir in fold_dirs:
        parts = str(fold_dir).replace("\\", "/").split("/")
        repeat_id = int([p for p in parts if p.startswith("repeat_")][0].split("_")[1])
        fold_id = int([p for p in parts if p.startswith("fold_")][0].split("_")[1])

        X_train, y_train, X_val, y_val, feature_names = load_fold_features(fold_dir)

        for classifier_name in classifiers:
            best_candidate, inner_score = inner_search(
                X_train, y_train, classifier_name, search_spaces[classifier_name],
                anova_k_fractions, pca_config, smote_config, n_iter, inner_cv_folds, seed,
            )

            # Refit the tuned pipeline once on the full outer-training fold and
            # score once on the untouched outer-validation fold (full metric suite).
            scaler = StandardScaler()
            X_train_t = scaler.fit_transform(X_train)
            X_val_t = scaler.transform(X_val)
            k = _resolve_anova_k(best_candidate["anova_k_fraction"], X_train_t.shape[1])
            selector = AnovaFeatureSelector({"selection_strategy": "k_best", "k_features": k, "score_func": "f_classif"})
            X_train_t = selector.fit_transform(X_train_t, y_train)
            X_val_t = selector.transform(X_val_t)
            reducer = PcaFeatureReducer(pca_config)
            X_train_t = reducer.fit_transform(X_train_t)
            X_val_t = reducer.transform(X_val_t)
            if smote_config.get("enabled", False):
                X_train_t, y_train_res = _apply_smote(X_train_t, y_train, int(smote_config.get("k_neighbors", 5)), seed)
            else:
                y_train_res = y_train
            classifier = build_classifier(classifier_name, _with_fixed_seed(classifier_name, best_candidate["classifier_params"], seed))
            classifier.fit(X_train_t, y_train_res)
            y_pred = classifier.predict(X_val_t)
            y_score = classifier.predict_proba(X_val_t)[:, 1] if hasattr(classifier, "predict_proba") else classifier.decision_function(X_val_t)
            metrics, _ = compute_fold_metrics(y_val, y_pred, y_score)

            per_fold_records.append({"repeat": repeat_id, "fold": fold_id, "classifier": classifier_name, **metrics})
            best_params_records.append({
                "repeat": repeat_id, "fold": fold_id, "classifier": classifier_name,
                "anova_k": k, "anova_k_fraction": best_candidate["anova_k_fraction"],
                "inner_cv_score": inner_score,
                "classifier_params": _with_fixed_seed(classifier_name, best_candidate["classifier_params"], seed),
            })

        logger.info(f"[Tuned:{representation['name']}] repeat={repeat_id} fold={fold_id}: tuned {len(classifiers)} classifier(s)")

    per_fold_df = pd.DataFrame(per_fold_records)
    per_fold_df.to_csv(output_dir / "per_fold_metrics.csv", index=False)

    summary_df = aggregate_metrics(per_fold_df)
    summary_df.to_csv(output_dir / "summary_metrics.csv", index=False)

    save_json(best_params_records, output_dir / "best_hyperparameters.json")

    return per_fold_df


def run_hyperparameter_tuning(config: Dict[str, Any]) -> Dict[str, pd.DataFrame]:
    seed_everything(int(config.get("random_seed", 42)))
    results = {}
    for representation in config["representations"]:
        logger.info(f"Starting nested-CV tuning for {representation['name']}...")
        results[representation["name"]] = run_tuned_evaluation_for_representation(
            representation, config["classifiers"], config
        )
    return results
