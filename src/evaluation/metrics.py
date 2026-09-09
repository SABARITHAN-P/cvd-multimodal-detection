"""
Clinical Evaluation Metrics
============================
Computes the standard classification metrics for a single cross-validation
fold's validation predictions: Accuracy, Precision, Recall (Sensitivity),
Specificity, F1-score, ROC-AUC, Balanced Accuracy, MCC, and the confusion
matrix.
"""

from typing import Dict, Tuple

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.utils.logger import get_logger

logger = get_logger("evaluation_metrics")


def compute_fold_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: np.ndarray,
) -> Tuple[Dict[str, float], np.ndarray]:
    """
    Computes classification metrics for one fold's validation predictions.

    Args:
        y_true: ground-truth binary labels (0=Normal, 1=Abnormal).
        y_pred: predicted binary labels.
        y_score: predicted probability/score for the positive (Abnormal) class.

    Returns:
        Tuple[Dict[str, float], np.ndarray]: metric name -> value, and the
        2x2 confusion matrix ([[TN, FP], [FN, TP]], labels=[0, 1]).
    """
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0

    if len(np.unique(y_true)) < 2:
        logger.warning("Only one class present in validation fold; ROC-AUC is undefined, recording NaN.")
        roc_auc = float("nan")
    else:
        roc_auc = float(roc_auc_score(y_true, y_score))

    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "specificity": specificity,
        "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": roc_auc,
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)) if len(np.unique(y_pred)) > 1 else 0.0,
    }

    return metrics, cm
