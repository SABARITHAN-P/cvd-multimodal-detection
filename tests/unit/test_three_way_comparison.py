"""
Unit Tests: Three-Way Representation Comparison
==================================================
Validates that run_three_way_comparison generates every expected figure
from already-completed evaluation outputs only (never re-running feature
extraction or evaluation), and fails loudly when an input representation's
outputs are missing.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from src.core.exceptions import FeatureExtractionError
from src.evaluation.three_way_comparison import get_feature_dimensionality, run_three_way_comparison

CLASSIFIERS = ["decision_tree", "random_forest", "svm", "knn"]
METRICS = ["accuracy", "precision", "recall", "specificity", "f1_score", "roc_auc", "balanced_accuracy", "mcc"]

EXPECTED_FILES = {
    "roc_auc_three_way_comparison.png",
    "mcc_three_way_comparison.png",
    "balanced_accuracy_three_way_comparison.png",
    "runtime_comparison.png",
    "feature_dimensionality_comparison.png",
    "statistical_significance_summary.png",
    "radar_three_way_knn.png",
    "critical_difference_diagram.png",
}


def _make_representation(base_dir: Path, name_dir: str, n_features: int, seed: int) -> str:
    """Builds a synthetic outputs/evaluation/<name_dir>/ + outputs/features/<name_dir>/ pair."""
    rng = np.random.default_rng(seed)
    eval_dir = base_dir / "evaluation" / name_dir
    features_dir = base_dir / "features" / name_dir / "repeat_0" / "fold_0"
    eval_dir.mkdir(parents=True, exist_ok=True)
    features_dir.mkdir(parents=True, exist_ok=True)

    per_fold_rows = []
    for repeat in range(2):
        for fold in range(2):
            for clf in CLASSIFIERS:
                row = {"repeat": repeat, "fold": fold, "classifier": clf}
                for m in METRICS:
                    row[m] = float(np.clip(rng.normal(0.55, 0.1), 0, 1))
                per_fold_rows.append(row)
    per_fold_df = pd.DataFrame(per_fold_rows)
    per_fold_df.to_csv(eval_dir / "per_fold_metrics.csv", index=False)

    summary_rows = []
    for clf in CLASSIFIERS:
        sub = per_fold_df[per_fold_df.classifier == clf]
        row = {"classifier": clf, "n_folds": len(sub)}
        for m in METRICS:
            row[f"{m}_mean"] = sub[m].mean()
            row[f"{m}_std"] = sub[m].std()
            row[f"{m}_ci_lower"] = sub[m].mean() - 0.05
            row[f"{m}_ci_upper"] = sub[m].mean() + 0.05
        summary_rows.append(row)
    pd.DataFrame(summary_rows).to_csv(eval_dir / "summary_metrics.csv", index=False)

    feat_cols = [f"feat_{i}" for i in range(n_features)]
    sample_df = pd.DataFrame(rng.random((5, n_features)), columns=feat_cols)
    sample_df.insert(0, "label", [0, 0, 1, 0, 1])
    sample_df.insert(0, "patient_id", [f"SRM{i}" for i in range(5)])
    sample_df.to_csv(features_dir / "train_features.csv", index=False)

    return str(eval_dir)


@pytest.fixture
def three_reps_config(tmp_path: Path):
    baseline_dir = _make_representation(tmp_path, "baseline", n_features=12, seed=1)
    hybrid_dir = _make_representation(tmp_path, "hybrid", n_features=24, seed=2)
    rgb_dir = _make_representation(tmp_path, "rgb", n_features=36, seed=3)

    return {
        "representations": [
            {"name": "Baseline (12D)", "color": "#7f7f7f", "evaluation_dir": baseline_dir},
            {"name": "Hybrid (24D)", "color": "#1f77b4", "evaluation_dir": hybrid_dir},
            {"name": "RGB (36D)", "color": "#d62728", "evaluation_dir": rgb_dir},
        ],
        "runtime_minutes": {"Baseline (12D)": 8.78, "Hybrid (24D)": 19.68, "RGB (36D)": 49.48},
        "radar_classifier": "knn",
        "significance_metrics": ["roc_auc", "mcc", "balanced_accuracy", "recall"],
        "nemenyi_metric": "roc_auc",
        "output_dir": str(tmp_path / "comparison_out"),
    }


def test_get_feature_dimensionality_reads_from_existing_csvs(three_reps_config):
    dims = get_feature_dimensionality(three_reps_config["representations"])
    assert dims == {"Baseline (12D)": 12, "Hybrid (24D)": 24, "RGB (36D)": 36}


def test_run_three_way_comparison_generates_all_expected_files(three_reps_config):
    result = run_three_way_comparison(three_reps_config)
    generated_names = {p.name for p in result["generated_files"]}
    assert generated_names == EXPECTED_FILES
    assert result["dimensionality"] == {"Baseline (12D)": 12, "Hybrid (24D)": 24, "RGB (36D)": 36}


def test_run_three_way_comparison_pngs_are_valid_images(three_reps_config):
    result = run_three_way_comparison(three_reps_config)
    for path in result["generated_files"]:
        assert path.exists()
        img = Image.open(path)
        img.verify()


def test_run_three_way_comparison_raises_on_missing_representation(three_reps_config, tmp_path: Path):
    three_reps_config["representations"][1]["evaluation_dir"] = str(tmp_path / "does_not_exist")
    with pytest.raises(FeatureExtractionError):
        run_three_way_comparison(three_reps_config)


def test_run_three_way_comparison_does_not_touch_source_evaluation_csvs(three_reps_config):
    baseline_csv = Path(three_reps_config["representations"][0]["evaluation_dir"]) / "summary_metrics.csv"
    before = baseline_csv.read_bytes()

    run_three_way_comparison(three_reps_config)

    after = baseline_csv.read_bytes()
    assert before == after, "comparison figures must never modify the source evaluation CSVs"
