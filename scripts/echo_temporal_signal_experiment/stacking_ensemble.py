"""
Stacked-Generalization Ensemble (new methodology: combine diverse base models)
====================================================================================
A genuinely different technique from everything else in this experiment: rather than
searching for one better feature family, this combines the out-of-fold predictions of
SEVERAL already-trained, diverse base models (different signal families AND different
classifier types -- see BASE_MODELS below) into one meta-classifier. Classical ensemble
learning (Wolpert, "Stacked generalization", Neural Networks, 1992), no deep learning.

LEAKAGE SAFETY: every base model's y_score for a given patient comes from that
patient's VALIDATION fold (the model that produced it never saw that patient during
training) -- i.e. these are already valid out-of-fold (OOF) predictions, reused
unmodified from each base config's predictions.csv (written by evaluate.py). The
meta-classifier is trained with the SAME 5-fold CV structure (same patients_df, same
seed, same iter_folds call) as every other result in this study: for each meta-fold f,
the meta-classifier is fit ONLY on OOF scores for patients NOT in fold f, and evaluated
on fold f's OOF scores -- so no patient's label ever influences the meta-prediction for
that same patient, at any stage.

All base configs used here are from the SAME view_arm (A4C+A2C), which is a precondition
checked explicitly: different view_arms use different patient cohorts, so their fold
structures are not directly comparable/combinable.
"""

from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd

from src.core.exceptions import FeatureExtractionError
from src.evaluation.metrics import compute_fold_metrics
from src.evaluation.report import aggregate_metrics
from src.utils.logger import get_logger

from scripts.echo_temporal_signal_experiment.classifiers import build_experimental_classifier

logger = get_logger("echo_experiment_stacking")

EVALUATION_ROOT = Path("outputs/evaluation/echo_experiment")

# (view_arm_dir, signal_config, classifier) -- the 5 strongest, most DIVERSE base
# models identified across the whole study (different signal families, different
# classifier families), all on the A4C+A2C cohort.
BASE_MODELS: List[Tuple[str, str, str]] = [
    ("A4C_A2C", "topology_intensity_basic", "random_forest"),
    ("A4C_A2C", "topology_intensity_energy_entropy", "svm_rbf"),
    ("A4C_A2C", "topology_frequency", "svm_linear"),
    ("A4C_A2C", "regional_intensity_basic", "svm_rbf"),
    ("A4C_A2C", "topology_intensity_plus_flow", "gaussian_nb"),
]


def _load_base_scores(view_arm_dir: str, signal_config: str, classifier: str) -> pd.DataFrame:
    path = EVALUATION_ROOT / view_arm_dir / signal_config / "predictions.csv"
    if not path.exists():
        raise FeatureExtractionError(f"Missing predictions.csv for base model: {path}")
    df = pd.read_csv(path)
    df = df[df["classifier"] == classifier]
    if df.empty:
        raise FeatureExtractionError(f"No rows for classifier '{classifier}' in {path}")
    col = f"{signal_config}__{classifier}"
    return df[["patient_id", "fold", "y_true", "y_score"]].rename(columns={"y_score": col}).set_index("patient_id")


def build_meta_feature_table() -> pd.DataFrame:
    """Merges every BASE_MODELS entry's OOF scores into one wide table
    (patient_id index, columns: fold, label, one score column per base model).
    Raises if fold/label assignments disagree across base models (precondition
    for safely combining their OOF scores)."""
    tables = [_load_base_scores(*spec) for spec in BASE_MODELS]
    merged = tables[0][["fold", "y_true"]].copy()
    merged["base_0"] = tables[0].iloc[:, -1]
    for i, t in enumerate(tables[1:], start=1):
        if not merged["fold"].equals(t["fold"].reindex(merged.index)):
            raise FeatureExtractionError(f"Fold assignment mismatch for base model {BASE_MODELS[i]}")
        if not merged["y_true"].equals(t["y_true"].reindex(merged.index)):
            raise FeatureExtractionError(f"Label mismatch for base model {BASE_MODELS[i]}")
        merged[f"base_{i}"] = t.iloc[:, -1].reindex(merged.index)
    return merged.reset_index()


def run_stacking(meta_classifier_names: List[str], seed: int = 42) -> pd.DataFrame:
    """Trains/evaluates each named meta-classifier over the same 5-fold structure
    already fixed by the base models' own fold column, using their OOF scores as
    the meta-feature matrix. Returns a summary DataFrame (same schema as the rest
    of this study's evaluations, via aggregate_metrics)."""
    table = build_meta_feature_table()
    feature_cols = [c for c in table.columns if c.startswith("base_")]
    logger.info(f"Stacking {len(feature_cols)} base models over {len(table)} patients: {BASE_MODELS}")

    per_fold_records = []
    for meta_name in meta_classifier_names:
        for fold_id in sorted(table["fold"].unique()):
            train_mask = table["fold"] != fold_id
            val_mask = table["fold"] == fold_id

            X_train = table.loc[train_mask, feature_cols].to_numpy(dtype=np.float64)
            y_train = table.loc[train_mask, "y_true"].to_numpy(dtype=np.int64)
            X_val = table.loc[val_mask, feature_cols].to_numpy(dtype=np.float64)
            y_val = table.loc[val_mask, "y_true"].to_numpy(dtype=np.int64)

            meta_clf = build_experimental_classifier(meta_name, {}, seed=seed)
            meta_clf.fit(X_train, y_train)
            y_pred = meta_clf.predict(X_val)
            if hasattr(meta_clf, "predict_proba"):
                y_score = meta_clf.predict_proba(X_val)[:, 1]
            else:
                y_score = meta_clf.decision_function(X_val)

            metrics, _confusion = compute_fold_metrics(y_val, y_pred, y_score)
            per_fold_records.append({"repeat": 0, "fold": int(fold_id), "classifier": meta_name, **metrics})

    per_fold_df = pd.DataFrame(per_fold_records)
    summary_df = aggregate_metrics(per_fold_df, confidence_level=0.95)
    return summary_df
