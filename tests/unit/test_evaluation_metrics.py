"""
Unit Tests: Clinical Evaluation Metrics
==========================================
Validates compute_fold_metrics against hand-computed expected values for a
known confusion matrix, plus edge cases (single-class validation fold,
single-class predictions).
"""

import numpy as np

from src.evaluation.metrics import compute_fold_metrics


def test_compute_fold_metrics_known_confusion_matrix():
    # 10 patients: TN=4, FP=1, FN=2, TP=3
    y_true = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
    y_pred = np.array([0, 0, 0, 0, 1, 0, 0, 1, 1, 1])
    y_score = np.array([0.1, 0.2, 0.1, 0.3, 0.6, 0.4, 0.45, 0.7, 0.8, 0.9])

    metrics, cm = compute_fold_metrics(y_true, y_pred, y_score)

    tn, fp, fn, tp = cm.ravel()
    assert (tn, fp, fn, tp) == (4, 1, 2, 3)

    assert np.isclose(metrics["accuracy"], 7 / 10)
    assert np.isclose(metrics["precision"], 3 / 4)
    assert np.isclose(metrics["recall"], 3 / 5)
    assert np.isclose(metrics["specificity"], 4 / 5)
    expected_f1 = 2 * (3 / 4) * (3 / 5) / ((3 / 4) + (3 / 5))
    assert np.isclose(metrics["f1_score"], expected_f1)
    assert np.isclose(metrics["balanced_accuracy"], ((3 / 5) + (4 / 5)) / 2)
    assert 0.0 <= metrics["roc_auc"] <= 1.0
    assert -1.0 <= metrics["mcc"] <= 1.0


def test_compute_fold_metrics_perfect_predictions():
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 0, 1, 1])
    y_score = np.array([0.1, 0.2, 0.8, 0.9])

    metrics, cm = compute_fold_metrics(y_true, y_pred, y_score)

    assert metrics["accuracy"] == 1.0
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0
    assert metrics["specificity"] == 1.0
    assert metrics["f1_score"] == 1.0
    assert metrics["roc_auc"] == 1.0
    assert metrics["mcc"] == 1.0


def test_compute_fold_metrics_single_class_validation_fold_returns_nan_auc():
    y_true = np.array([0, 0, 0, 0])
    y_pred = np.array([0, 0, 1, 0])
    y_score = np.array([0.1, 0.2, 0.6, 0.3])

    metrics, _ = compute_fold_metrics(y_true, y_pred, y_score)

    assert np.isnan(metrics["roc_auc"])
    assert not np.isnan(metrics["accuracy"])


def test_compute_fold_metrics_no_positive_predictions_zero_division_safe():
    y_true = np.array([0, 1, 0, 1])
    y_pred = np.array([0, 0, 0, 0])
    y_score = np.array([0.1, 0.2, 0.1, 0.3])

    metrics, _ = compute_fold_metrics(y_true, y_pred, y_score)

    assert metrics["precision"] == 0.0
    assert metrics["recall"] == 0.0
    assert metrics["f1_score"] == 0.0
    assert metrics["mcc"] == 0.0  # single-class predictions -> defined as 0.0, not NaN/warning


def test_compute_fold_metrics_never_returns_infinite_values():
    y_true = np.array([0, 1, 0, 1, 1, 0])
    y_pred = np.array([0, 1, 1, 1, 0, 0])
    y_score = np.array([0.2, 0.9, 0.6, 0.7, 0.3, 0.1])

    metrics, _ = compute_fold_metrics(y_true, y_pred, y_score)

    for name, value in metrics.items():
        assert not np.isinf(value), f"{name} is infinite"
