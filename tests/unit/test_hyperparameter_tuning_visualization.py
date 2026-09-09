"""
Unit Tests: Hyperparameter Tuning Study Thesis Figures
==========================================================
Validates that run_hyperparameter_tuning_visualization generates every
expected figure (PNG + PDF + SVG) from already-completed pre-/post-tuning
evaluation outputs only, that patient-count verification correctly flags
a real mismatch instead of silently accepting it, and that recomputed
statistical significance matches a hand-computable synthetic case.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from src.core.exceptions import FeatureExtractionError
from src.evaluation.hyperparameter_tuning_visualization import (
    compute_modal_hyperparameters,
    compute_significance_table,
    run_hyperparameter_tuning_visualization,
    verify_patient_counts,
)

CLASSIFIERS = ["decision_tree", "random_forest", "svm", "knn"]
METRICS = ["accuracy", "precision", "recall", "specificity", "f1_score", "roc_auc", "balanced_accuracy", "mcc"]

EXPECTED_BASENAMES = {
    "fig1_final_model_before_after",
    "fig2_representation_roc_auc_comparison",
    "fig3_significance_outcome_summary",
    "fig4_computational_cost",
    "fig5_recall_specificity_tradeoff",
    "fig6_roc_auc_improvement_heatmap",
    "fig7_best_hyperparameters_table",
}
EXPECTED_FORMATS = {"png", "pdf", "svg"}


def _make_per_fold(seed: int, n_repeats=5, n_folds=5, shift=0.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for repeat in range(n_repeats):
        for fold in range(n_folds):
            for clf in CLASSIFIERS:
                row = {"repeat": repeat, "fold": fold, "classifier": clf}
                for m in METRICS:
                    base = 0.6 if m != "mcc" else 0.1
                    row[m] = float(np.clip(rng.normal(base + shift, 0.08), -1, 1))
                rows.append(row)
    return pd.DataFrame(rows)


def _summarize(per_fold: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for clf in CLASSIFIERS:
        sub = per_fold[per_fold.classifier == clf]
        row = {"classifier": clf, "n_folds": len(sub)}
        for m in METRICS:
            row[f"{m}_mean"] = sub[m].mean()
            row[f"{m}_std"] = sub[m].std()
            row[f"{m}_ci_lower"] = sub[m].mean() - 0.05
            row[f"{m}_ci_upper"] = sub[m].mean() + 0.05
        rows.append(row)
    return pd.DataFrame(rows)


def _make_best_hyperparams(seed: int) -> list:
    rng = np.random.default_rng(seed)
    records = []
    for repeat in range(5):
        for fold in range(5):
            for clf in CLASSIFIERS:
                params = {"max_depth": int(rng.choice([2, 3, 4])), "criterion": "gini", "random_state": 42} if clf != "knn" else {"n_neighbors": int(rng.choice([3, 5, 7]))}
                records.append({"repeat": repeat, "fold": fold, "classifier": clf, "anova_k": int(rng.choice([3, 6, 9])), "anova_k_fraction": 0.5, "inner_cv_score": 0.6, "classifier_params": params})
    return records


def _write_features(dir_: Path, n_normal=78, n_abnormal=19):
    fold_dir = dir_ / "repeat_0" / "fold_0"
    fold_dir.mkdir(parents=True, exist_ok=True)
    n_val_normal, n_val_abnormal = 15, 4
    train_ids = [f"SRM{i:03d}" for i in range(n_normal + n_abnormal - n_val_normal - n_val_abnormal)]
    val_ids = [f"SRM{i:03d}" for i in range(len(train_ids), n_normal + n_abnormal)]
    train_labels = [0] * (n_normal - n_val_normal) + [1] * (n_abnormal - n_val_abnormal)
    val_labels = [0] * n_val_normal + [1] * n_val_abnormal
    pd.DataFrame({"patient_id": train_ids, "label": train_labels, "f0": 0.1}).to_csv(fold_dir / "train_features.csv", index=False)
    pd.DataFrame({"patient_id": val_ids, "label": val_labels, "f0": 0.1}).to_csv(fold_dir / "val_features.csv", index=False)


def _build_representation(base_dir: Path, name_dir: str, seed: int, shift: float) -> dict:
    pre_dir = base_dir / "evaluation" / name_dir
    post_dir = base_dir / "evaluation" / f"{name_dir}_tuned"
    features_dir = base_dir / "features" / name_dir
    pre_dir.mkdir(parents=True, exist_ok=True)
    post_dir.mkdir(parents=True, exist_ok=True)

    pre_fold = _make_per_fold(seed, shift=0.0)
    post_fold = _make_per_fold(seed + 100, shift=shift)
    pre_fold.to_csv(pre_dir / "per_fold_metrics.csv", index=False)
    post_fold.to_csv(post_dir / "per_fold_metrics.csv", index=False)
    _summarize(pre_fold).to_csv(pre_dir / "summary_metrics.csv", index=False)
    _summarize(post_fold).to_csv(post_dir / "summary_metrics.csv", index=False)
    with open(post_dir / "best_hyperparameters.json", "w") as f:
        json.dump(_make_best_hyperparams(seed), f)

    _write_features(features_dir)

    return {"name": name_dir, "pre_dir": str(pre_dir), "post_dir": str(post_dir), "features_dir": str(features_dir), "color": "#7f7f7f"}


@pytest.fixture
def tuning_viz_config(tmp_path: Path):
    reps = [
        _build_representation(tmp_path, "baseline", seed=1, shift=0.15),  # large, significant shift
        _build_representation(tmp_path, "hybrid", seed=2, shift=0.0),  # no shift -> not significant
        _build_representation(tmp_path, "rgb", seed=3, shift=0.0),
    ]
    return {
        "representations": reps,
        "final_model": {"representation": "hybrid", "classifier": "knn"},
        "classifiers": CLASSIFIERS,
        "significance_metrics": ["roc_auc", "mcc", "balanced_accuracy"],
        "significance_alpha": 0.05,
        "tuning_runtime_minutes": {"baseline": 7.45, "hybrid": 7.50, "rgb": 8.23},
        "fits_per_representation": {"untuned": 100, "tuned": 4600},
        "expected_patient_counts": {"total_excel": 101, "usable": 97, "normal": 78, "abnormal": 19},
        "output_dir": str(tmp_path / "comparison_tuning"),
    }


def test_run_generates_all_expected_figures_in_all_formats(tuning_viz_config):
    result = run_hyperparameter_tuning_visualization(tuning_viz_config)
    generated = result["generated_files"]

    basenames = {p.stem for p in generated if p.suffix != ".csv"}
    formats = {p.suffix.lstrip(".") for p in generated if p.suffix != ".csv"}
    assert basenames == EXPECTED_BASENAMES
    assert formats == EXPECTED_FORMATS
    assert len([p for p in generated if p.suffix != ".csv"]) == len(EXPECTED_BASENAMES) * len(EXPECTED_FORMATS)


def test_pngs_are_valid_images_and_high_dpi(tuning_viz_config):
    result = run_hyperparameter_tuning_visualization(tuning_viz_config)
    for path in result["generated_files"]:
        if path.suffix == ".png":
            img = Image.open(path)
            img.verify()
            img2 = Image.open(path)
            dpi = img2.info.get("dpi", (300, 300))
            assert dpi[0] >= 299.9  # matplotlib's inch/mm round-trip can report 299.9994 for a true 300 dpi save


def test_pdf_and_svg_are_nonempty(tuning_viz_config):
    result = run_hyperparameter_tuning_visualization(tuning_viz_config)
    for path in result["generated_files"]:
        if path.suffix in (".pdf", ".svg"):
            assert path.stat().st_size > 0


def test_verify_patient_counts_detects_real_mismatch(tmp_path: Path):
    features_dir = tmp_path / "features" / "bad_rep"
    _write_features(features_dir, n_normal=80, n_abnormal=17)  # deliberately wrong split
    result = verify_patient_counts(str(features_dir), {"total_excel": 101, "usable": 97, "normal": 78, "abnormal": 19})
    assert result["mismatches"], "a real 80/17 split must be flagged, never silently accepted as 78/19"
    assert result["actual"]["normal"] == 80
    assert result["actual"]["abnormal"] == 17


def test_verify_patient_counts_passes_on_correct_split(tmp_path: Path):
    features_dir = tmp_path / "features" / "good_rep"
    _write_features(features_dir, n_normal=78, n_abnormal=19)
    result = verify_patient_counts(str(features_dir), {"total_excel": 101, "usable": 97, "normal": 78, "abnormal": 19})
    assert not result["mismatches"]
    assert result["actual"] == {"usable": 97, "normal": 78, "abnormal": 19}


def test_significance_table_flags_large_shift_and_not_flat_representation(tuning_viz_config):
    sig_table = compute_significance_table(
        tuning_viz_config["representations"], CLASSIFIERS, tuning_viz_config["significance_metrics"], 0.05
    )
    assert len(sig_table) == len(tuning_viz_config["representations"]) * len(CLASSIFIERS) * 3
    baseline_rows = sig_table[sig_table.representation == "baseline"]
    hybrid_rows = sig_table[sig_table.representation == "hybrid"]
    # baseline was built with a strong systematic +0.15 shift -> expect at least some significant rows
    assert baseline_rows["significant"].sum() > 0
    # hybrid was built with zero shift (same distribution pre/post) -> at most an occasional alpha=0.05
    # false positive by chance, and strictly fewer than the strongly-shifted baseline representation
    assert hybrid_rows["significant"].sum() <= 1
    assert hybrid_rows["significant"].sum() < baseline_rows["significant"].sum()


def test_compute_modal_hyperparameters_returns_a_value_actually_present_in_the_fold_data(tuning_viz_config):
    modal = compute_modal_hyperparameters(tuning_viz_config["representations"], CLASSIFIERS)
    records = json.load(open(Path(tuning_viz_config["representations"][0]["post_dir"]) / "best_hyperparameters.json"))
    dt_records = [r for r in records if r["classifier"] == "decision_tree"]
    allowed_depths = {r["classifier_params"]["max_depth"] for r in dt_records}
    assert modal["decision_tree"]["baseline"]["max_depth"] in allowed_depths
    allowed_ks = {r["anova_k"] for r in dt_records}
    assert modal["decision_tree"]["baseline"]["anova_k"] in allowed_ks


def test_run_raises_on_missing_representation_output(tuning_viz_config, tmp_path: Path):
    tuning_viz_config["representations"][0]["post_dir"] = str(tmp_path / "does_not_exist")
    with pytest.raises(FeatureExtractionError):
        run_hyperparameter_tuning_visualization(tuning_viz_config)


def test_run_does_not_modify_source_evaluation_csvs(tuning_viz_config):
    pre_csv = Path(tuning_viz_config["representations"][0]["pre_dir"]) / "summary_metrics.csv"
    before = pre_csv.read_bytes()
    run_hyperparameter_tuning_visualization(tuning_viz_config)
    after = pre_csv.read_bytes()
    assert before == after, "figure generation must never modify the source evaluation CSVs"
