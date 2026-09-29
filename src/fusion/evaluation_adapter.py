"""
136D Fusion -> Existing ANOVA + Classifier Evaluation Adapter (Decision 022B)
=============================================================================
Thin adapter connecting the frozen 136D fused representation
(src/fusion/concat_fusion.py) to the EXISTING, unmodified leakage-safe
StandardScaler -> ANOVA -> PCA -> SMOTE -> Classifier evaluation pipeline
already implemented for the Fundus branch
(src/evaluation/fundus_evaluation_pipeline.py::run_single_fold_classifier).

This module does NOT duplicate that pipeline, its preprocessing order, its
classifier whitelist (src/classifiers/classifier_factory.py:
decision_tree/random_forest/svm/knn only), or its metric set
(src/evaluation/metrics.py) -- it only supplies the already-fused
(X_train, y_train, X_val, y_val) matrices `run_single_fold_classifier`
expects, exactly as the existing Fundus/Echo branches already do.

ANOVA k FOR THE FUSED REPRESENTATION (Decision 022C, resolved -- previously
flagged unresolved in Decision 022B): SelectKBest uses k=68 for the 136D
fused representation, recorded in `configs/optimization/anova_fusion.yaml`.
This extends the same dimensionality-based convention already used for the
62D Echo representation (Decision 013, k=31 = half of 62) to the fused
representation (136 / 2 = 68). k=68 is a predefined methodology parameter,
NOT selected using validation/test performance, and is a NEW fusion-stage
decision -- it is not implied by, and does not reuse, Fundus's k=15
(Decision 008, sized around the 16-patient ICU validation cohort, not the
Fundus feature space itself). See CLAUDE.md Decision 022C and
`docs/07_feature_fusion.md` for the full rationale. Callers may still
override `config["feature_selection"]["anova"]["config_path"]` (e.g. to
disable ANOVA entirely) -- this module does not force ANOVA on, it only
provides `FUSION_ANOVA_CONFIG_PATH` as the frozen default reference.
"""
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from src.evaluation.fundus_evaluation_pipeline import run_single_fold_classifier

# Decision 022C: frozen ANOVA k=68 for the 136D fused representation.
FUSION_ANOVA_CONFIG_PATH = "configs/optimization/anova_fusion.yaml"
FUSION_ANOVA_K = 68


def run_fused_fold_classifier(
    X_train_fused: np.ndarray,
    y_train: np.ndarray,
    X_val_fused: np.ndarray,
    y_val: np.ndarray,
    val_patient_ids: List[str],
    classifier_name: str,
    classifier_params: Dict[str, Any],
    config: Dict[str, Any],
    seed: int,
) -> Tuple[Dict[str, float], np.ndarray, pd.DataFrame, pd.DataFrame]:
    """
    Runs the existing, unmodified StandardScaler -> ANOVA -> PCA -> SMOTE ->
    Classifier evaluation pipeline on already-fused 136D feature matrices.

    Inputs must already be fold-valid: `X_train_fused`/`X_val_fused` are
    expected to be produced by `src.fusion.concat_fusion.fuse_patient_features`
    per Decision 022A -- `[Fundus Baseline 12D | Normal Echo estimate 62D |
    Abnormal Echo estimate 62D]` -- for this fold's training/validation
    Fundus patients, using only this fold's own fitted GW/Ridge mappings
    (never a validation patient's own label, never Echo T_test, never
    AIIMS). This function performs no GW, Ridge, or fusion computation
    itself: it is a direct call-through to the existing evaluation
    pipeline's fit/transform/predict/metric logic, which already enforces
    train-only fitting for the scaler, ANOVA, PCA, and SMOTE steps.
    """
    return run_single_fold_classifier(
        X_train_fused, y_train, X_val_fused, y_val, val_patient_ids,
        classifier_name, classifier_params, config, seed,
    )
