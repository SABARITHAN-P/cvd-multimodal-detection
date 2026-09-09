"""
Unit Tests: Per-Classifier Hyperparameter Tuning Summary Figures
======================================================================
Validates that run_classifier_tuning_figures generates exactly one figure
per classifier (in PNG/PDF/SVG), that each figure is written into every
requested plots/ directory identically, and that it fails loudly rather
than silently on missing representation outputs.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from src.core.exceptions import FeatureExtractionError
from src.evaluation.hyperparameter_tuning_classifier_figures import (
    FIGURE_BASENAMES,
    run_classifier_tuning_figures,
)

CLASSIFIERS = ["decision_tree", "random_forest", "svm", "knn"]
METRICS = ["accuracy", "precision", "recall", "specificity", "f1_score", "roc_auc", "balanced_accuracy", "mcc"]


def _write_summary(eval_dir: Path, seed: int):
    eval_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    rows = []
    for clf in CLASSIFIERS:
        row = {"classifier": clf, "n_folds": 25}
        for m in METRICS:
            base = 0.6 if m != "mcc" else 0.1
            mean = float(np.clip(rng.normal(base, 0.05), -1, 1))
            row[f"{m}_mean"] = mean
            row[f"{m}_std"] = 0.1
            row[f"{m}_ci_lower"] = mean - 0.05
            row[f"{m}_ci_upper"] = mean + 0.05
        rows.append(row)
    pd.DataFrame(rows).to_csv(eval_dir / "summary_metrics.csv", index=False)


@pytest.fixture
def classifier_fig_config(tmp_path: Path):
    reps = []
    for i, name in enumerate(["baseline", "hybrid", "rgb"]):
        pre_dir = tmp_path / "evaluation" / name
        post_dir = tmp_path / "evaluation" / f"{name}_tuned"
        _write_summary(pre_dir, seed=i)
        _write_summary(post_dir, seed=i + 100)
        reps.append({"name": name, "pre_dir": str(pre_dir), "post_dir": str(post_dir)})

    plot_dirs = [str(tmp_path / "evaluation" / f"{n}_tuned" / "plots") for n in ["baseline", "hybrid", "rgb"]]
    return {
        "representations": reps,
        "classifiers": CLASSIFIERS,
        "metrics": ["roc_auc", "mcc", "balanced_accuracy"],
        "plot_output_dirs": plot_dirs,
    }


def test_generates_exactly_one_figure_per_classifier(classifier_fig_config):
    result = run_classifier_tuning_figures(classifier_fig_config)
    basenames = {p.stem for p in result["generated_files"]}
    assert basenames == set(FIGURE_BASENAMES.values())


def test_each_figure_written_to_every_plot_dir_in_every_format(classifier_fig_config):
    result = run_classifier_tuning_figures(classifier_fig_config)
    n_classifiers = len(classifier_fig_config["classifiers"])
    n_dirs = len(classifier_fig_config["plot_output_dirs"])
    n_formats = 3  # png, pdf, svg
    assert len(result["generated_files"]) == n_classifiers * n_dirs * n_formats

    for plot_dir in classifier_fig_config["plot_output_dirs"]:
        pd_ = Path(plot_dir)
        for basename in FIGURE_BASENAMES.values():
            for ext in ("png", "pdf", "svg"):
                assert (pd_ / f"{basename}.{ext}").exists()


def test_same_figure_is_byte_identical_across_all_three_plot_dirs(classifier_fig_config):
    run_classifier_tuning_figures(classifier_fig_config)
    basename = FIGURE_BASENAMES["knn"]
    contents = [
        (Path(d) / f"{basename}.png").read_bytes() for d in classifier_fig_config["plot_output_dirs"]
    ]
    assert contents[0] == contents[1] == contents[2]


def test_pngs_are_valid_high_dpi_images(classifier_fig_config):
    result = run_classifier_tuning_figures(classifier_fig_config)
    for path in result["generated_files"]:
        if path.suffix == ".png":
            img = Image.open(path)
            img.verify()
            img2 = Image.open(path)
            dpi = img2.info.get("dpi", (300, 300))
            assert dpi[0] >= 299.9


def test_raises_on_missing_representation_output(classifier_fig_config, tmp_path: Path):
    classifier_fig_config["representations"][0]["post_dir"] = str(tmp_path / "does_not_exist")
    with pytest.raises(FeatureExtractionError):
        run_classifier_tuning_figures(classifier_fig_config)


def test_does_not_modify_source_evaluation_csvs(classifier_fig_config):
    pre_csv = Path(classifier_fig_config["representations"][0]["pre_dir"]) / "summary_metrics.csv"
    before = pre_csv.read_bytes()
    run_classifier_tuning_figures(classifier_fig_config)
    after = pre_csv.read_bytes()
    assert before == after
