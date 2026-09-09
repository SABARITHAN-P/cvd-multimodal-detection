"""
Unit Tests: Cross-Fold Aggregation & Reporting
=================================================
Validates aggregate_metrics' mean/std/95% CI arithmetic against hand
computation, and that confusion matrix / ROC plot outputs are written
correctly.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from src.evaluation.report import aggregate_metrics, plot_roc_curves, save_confusion_matrices


def test_aggregate_metrics_mean_std_ci_hand_computed():
    values = [0.6, 0.7, 0.8, 0.65, 0.75]
    per_fold_df = pd.DataFrame(
        {
            "classifier": ["decision_tree"] * 5,
            "accuracy": values,
            "precision": values,
            "recall": values,
            "specificity": values,
            "f1_score": values,
            "roc_auc": values,
            "balanced_accuracy": values,
            "mcc": values,
        }
    )

    summary = aggregate_metrics(per_fold_df, confidence_level=0.95)

    row = summary.iloc[0]
    expected_mean = float(np.mean(values))
    expected_std = float(np.std(values, ddof=1))
    sem = expected_std / np.sqrt(len(values))
    margin = sem * stats.t.ppf(0.975, df=len(values) - 1)

    assert row["classifier"] == "decision_tree"
    assert row["n_folds"] == 5
    assert np.isclose(row["accuracy_mean"], expected_mean)
    assert np.isclose(row["accuracy_std"], expected_std)
    assert np.isclose(row["accuracy_ci_lower"], expected_mean - margin)
    assert np.isclose(row["accuracy_ci_upper"], expected_mean + margin)


def test_aggregate_metrics_handles_nan_roc_auc():
    per_fold_df = pd.DataFrame(
        {
            "classifier": ["knn"] * 3,
            "accuracy": [0.5, 0.6, 0.7],
            "precision": [0.5, 0.6, 0.7],
            "recall": [0.5, 0.6, 0.7],
            "specificity": [0.5, 0.6, 0.7],
            "f1_score": [0.5, 0.6, 0.7],
            "roc_auc": [np.nan, 0.6, 0.7],
            "balanced_accuracy": [0.5, 0.6, 0.7],
            "mcc": [0.1, 0.2, 0.3],
        }
    )

    summary = aggregate_metrics(per_fold_df)
    assert not np.isnan(summary.iloc[0]["roc_auc_mean"])  # NaN dropped, mean of remaining 2


def test_aggregate_metrics_separates_classifiers():
    per_fold_df = pd.DataFrame(
        {
            "classifier": ["decision_tree", "knn"],
            "accuracy": [0.9, 0.5],
            "precision": [0.9, 0.5],
            "recall": [0.9, 0.5],
            "specificity": [0.9, 0.5],
            "f1_score": [0.9, 0.5],
            "roc_auc": [0.9, 0.5],
            "balanced_accuracy": [0.9, 0.5],
            "mcc": [0.9, 0.5],
        }
    )

    summary = aggregate_metrics(per_fold_df)
    assert set(summary["classifier"]) == {"decision_tree", "knn"}
    dt_row = summary[summary["classifier"] == "decision_tree"].iloc[0]
    assert np.isclose(dt_row["accuracy_mean"], 0.9)


def test_save_confusion_matrices_writes_expected_rows(tmp_path: Path):
    records = [
        {"repeat": 0, "fold": 0, "classifier": "decision_tree", "tn": 4, "fp": 1, "fn": 2, "tp": 3},
        {"repeat": 0, "fold": 1, "classifier": "decision_tree", "tn": 5, "fp": 0, "fn": 1, "tp": 4},
    ]
    out_path = save_confusion_matrices(records, tmp_path / "confusion_matrix.csv")

    assert out_path.exists()
    df = pd.read_csv(out_path)
    assert len(df) == 2
    assert list(df.columns) == ["repeat", "fold", "classifier", "tn", "fp", "fn", "tp"]


def test_plot_roc_curves_writes_one_png_per_classifier(tmp_path: Path):
    rng = np.random.default_rng(0)
    rows = []
    for classifier in ["decision_tree", "knn"]:
        for fold in range(2):
            fpr = np.sort(rng.random(10))
            tpr = np.sort(rng.random(10))
            for f, t in zip(fpr, tpr):
                rows.append({"classifier": classifier, "repeat": 0, "fold": fold, "fpr": f, "tpr": t})

    roc_df = pd.DataFrame(rows)
    saved = plot_roc_curves(roc_df, tmp_path / "plots")

    assert len(saved) == 2
    for path in saved:
        assert path.exists()
        assert path.suffix == ".png"
