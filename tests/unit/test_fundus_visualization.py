"""
Unit Tests: Fundus Evaluation Visualization & Reporting
==========================================================
Validates that run_visualization (a pure reporting layer over already
computed evaluation CSVs) generates every required file, that generated
PNGs are valid images, and that run_manifest.json is updated with the
generated file list -- without touching evaluation logic, metrics, or
preprocessing.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from src.evaluation.fundus_visualization import run_visualization

FEATURE_COLUMNS = [f"{v}_{b}" for v in ["OD", "OS", "DG", "SG"] for b in ["low", "mid", "high"]]
CLASSIFIERS = ["decision_tree", "random_forest", "svm", "knn"]

EXPECTED_FILES = (
    ["summary_metrics_table.png", "roc_curve_comparison.png", "overall_performance_radar.png", "accuracy_per_fold.png"]
    + [f"confusion_matrix_{c}.png" for c in CLASSIFIERS]
    + [f"classification_report_{c}.png" for c in CLASSIFIERS]
    + ["feature_importance_decision_tree.png", "feature_importance_random_forest.png"]
    + [
        "accuracy_comparison.png",
        "precision_comparison.png",
        "recall_comparison.png",
        "specificity_comparison.png",
        "f1_comparison.png",
        "roc_auc_comparison.png",
        "balanced_accuracy_comparison.png",
    ]
)


@pytest.fixture
def evaluation_outputs(tmp_path: Path) -> Path:
    """Builds a synthetic outputs/evaluation/fundus/-shaped directory with a real Phase 1 fold behind it."""
    features_root = tmp_path / "features"
    output_dir = tmp_path / "evaluation"

    rng = np.random.default_rng(0)
    per_fold_rows, confusion_rows, prediction_rows, roc_rows = [], [], [], []

    for repeat in range(2):
        for fold in range(2):
            fold_dir = features_root / f"repeat_{repeat}" / f"fold_{fold}"
            fold_dir.mkdir(parents=True, exist_ok=True)

            def make_split(n_normal, n_abnormal, seed):
                y = np.array([0] * n_normal + [1] * n_abnormal)
                X = rng.random((len(y), 12))
                X[:, 0] += y * 4.0
                ids = [f"SRM{seed}{i:03d}" for i in range(len(y))]
                df = pd.DataFrame(X, columns=FEATURE_COLUMNS)
                df.insert(0, "label", y)
                df.insert(0, "patient_id", ids)
                return df

            train_df = make_split(35, 10, seed=repeat * 10 + fold)
            val_df = make_split(9, 3, seed=100 + fold)
            train_df.to_csv(fold_dir / "train_features.csv", index=False)
            val_df.to_csv(fold_dir / "val_features.csv", index=False)

            for classifier in CLASSIFIERS:
                per_fold_rows.append(
                    {
                        "repeat": repeat,
                        "fold": fold,
                        "classifier": classifier,
                        "accuracy": rng.uniform(0.4, 0.7),
                        "precision": rng.uniform(0.2, 0.5),
                        "recall": rng.uniform(0.2, 0.6),
                        "specificity": rng.uniform(0.4, 0.8),
                        "f1_score": rng.uniform(0.2, 0.5),
                        "roc_auc": rng.uniform(0.4, 0.7),
                        "balanced_accuracy": rng.uniform(0.4, 0.6),
                        "mcc": rng.uniform(-0.1, 0.3),
                    }
                )
                confusion_rows.append({"repeat": repeat, "fold": fold, "classifier": classifier, "tn": 8, "fp": 1, "fn": 2, "tp": 1})
                for _, row in val_df.iterrows():
                    prediction_rows.append(
                        {
                            "patient_id": row["patient_id"],
                            "y_true": row["label"],
                            "y_pred": rng.integers(0, 2),
                            "y_score": rng.random(),
                            "repeat": repeat,
                            "fold": fold,
                            "classifier": classifier,
                        }
                    )
                fpr = np.sort(rng.random(5))
                tpr = np.sort(rng.random(5))
                for f, t in zip(fpr, tpr):
                    roc_rows.append({"fpr": f, "tpr": t, "repeat": repeat, "fold": fold, "classifier": classifier})

    output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(per_fold_rows).to_csv(output_dir / "per_fold_metrics.csv", index=False)
    pd.DataFrame(confusion_rows).to_csv(output_dir / "confusion_matrix.csv", index=False)
    pd.DataFrame(prediction_rows).to_csv(output_dir / "predictions.csv", index=False)
    pd.DataFrame(roc_rows).to_csv(output_dir / "roc_curve_data.csv", index=False)

    from src.evaluation.report import aggregate_metrics

    summary_df = aggregate_metrics(pd.DataFrame(per_fold_rows))
    summary_df.to_csv(output_dir / "summary_metrics.csv", index=False)

    (output_dir / "run_manifest.json").write_text(json.dumps({"n_folds": 4, "n_classifiers": 4, "seed": 42}))

    return output_dir, features_root


@pytest.fixture
def visualization_config(evaluation_outputs):
    output_dir, features_root = evaluation_outputs
    return {
        "paths": {"features_root": str(features_root), "output_dir": str(output_dir)},
        "feature_selection": {"anova": {"enabled": True, "config_path": "configs/optimization/anova.yaml"}, "pca": {"enabled": True, "config_path": "configs/optimization/pca.yaml"}},
        "classifiers": [
            {"name": "decision_tree", "params": {"max_depth": 3, "random_state": 42}},
            {"name": "random_forest", "params": {"n_estimators": 20, "max_depth": 3, "random_state": 42}},
            {"name": "svm", "params": {"kernel": "rbf", "probability": True, "random_state": 42}},
            {"name": "knn", "params": {"n_neighbors": 3}},
        ],
    }


def test_run_visualization_generates_all_expected_files(visualization_config):
    result = run_visualization(visualization_config)
    generated_names = {p.name for p in result["generated_files"]}

    for expected in EXPECTED_FILES:
        assert expected in generated_names, f"missing expected visualization: {expected}"


def test_run_visualization_pngs_are_valid_images(visualization_config):
    result = run_visualization(visualization_config)
    for path in result["generated_files"]:
        assert path.exists()
        img = Image.open(path)
        img.verify()


def test_run_visualization_updates_manifest(visualization_config):
    result = run_visualization(visualization_config)
    manifest = json.loads(result["manifest_path"].read_text())

    assert "visualizations" in manifest
    assert manifest["n_folds"] == 4  # pre-existing evaluation-run fields must survive untouched
    assert len(manifest["visualizations"]) == len(EXPECTED_FILES)


def test_run_visualization_does_not_alter_existing_csv_outputs(visualization_config, evaluation_outputs):
    output_dir, _ = evaluation_outputs
    before = {p.name: p.read_bytes() for p in output_dir.glob("*.csv")}

    run_visualization(visualization_config)

    after = {p.name: p.read_bytes() for p in output_dir.glob("*.csv")}
    assert before == after, "visualization step must never modify the existing CSV outputs"


def test_feature_importance_skipped_for_svm_and_knn(visualization_config):
    result = run_visualization(visualization_config)
    names = {p.name for p in result["generated_files"]}
    assert "feature_importance_svm.png" not in names
    assert "feature_importance_knn.png" not in names
