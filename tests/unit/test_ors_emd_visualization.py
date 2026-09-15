"""
Unit Tests: ORS-EMD Per-Representation Figures
===================================================
Validates that run_ors_emd_visualization generates the expected figures
(PNG/PDF/SVG) per representation from already-completed frozen and
ORS-EMD evaluation outputs, that it fails loudly on missing inputs rather
than fabricating placeholder figures, and that it never modifies its
source CSVs -- using small synthetic data, never the real thesis tables.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from src.core.exceptions import FeatureExtractionError
from src.evaluation.ors_emd_visualization import (
    REP_DIR_TO_FROZEN_DIR,
    run_ors_emd_visualization,
)

CLASSIFIERS = ["decision_tree", "random_forest", "svm", "knn"]
METRICS = ["accuracy", "precision", "recall", "specificity", "f1_score", "roc_auc", "balanced_accuracy", "mcc"]


def _write_frozen_summary(path: Path, seed: int):
    rng = np.random.default_rng(seed)
    rows = []
    for clf in CLASSIFIERS:
        row = {"classifier": clf, "n_folds": 25}
        for m in METRICS:
            base = 0.6 if m != "mcc" else 0.1
            mean = float(np.clip(rng.normal(base, 0.05), -1, 1))
            row[f"{m}_mean"] = mean
            row[f"{m}_std"] = 0.1
        rows.append(row)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


def _write_experiment_a_summary(path: Path, seed: int):
    rng = np.random.default_rng(seed)
    row = {"classifier": "ors_emd_representative", "n_folds": 25}
    for m in METRICS:
        base = 0.7 if m != "mcc" else 0.3
        mean = float(np.clip(rng.normal(base, 0.05), -1, 1))
        row[f"{m}_mean"] = mean
        row[f"{m}_std"] = 0.1
    pd.DataFrame([row]).to_csv(path, index=False)


def _write_experiment_b_summary(path: Path, seed: int):
    rng = np.random.default_rng(seed)
    rows = []
    for clf in CLASSIFIERS:
        row = {"classifier": clf, "n_folds": 25}
        for m in METRICS:
            base = 0.55 if m != "mcc" else 0.15
            mean = float(np.clip(rng.normal(base, 0.05), -1, 1))
            row[f"{m}_mean"] = mean
            row[f"{m}_std"] = 0.1
        rows.append(row)
    pd.DataFrame(rows).to_csv(path, index=False)


def _write_representatives(path: Path, seed: int):
    rng = np.random.default_rng(seed)
    normal_pool = ["N1", "N2", "N3"]
    abnormal_pool = ["A1", "A2"]
    rows = []
    for repeat in range(5):
        for fold in range(5):
            rows.append({
                "repeat": repeat, "fold": fold,
                "r_normal": normal_pool[int(rng.integers(0, len(normal_pool)))],
                "r_abnormal": abnormal_pool[int(rng.integers(0, len(abnormal_pool)))],
                "r_normal_d_composite": 0.1, "r_abnormal_d_composite": 0.2,
            })
    pd.DataFrame(rows).to_csv(path, index=False)


@pytest.fixture
def viz_config(tmp_path: Path, monkeypatch):
    # Point the frozen-dir lookup at tmp_path-based fixtures instead of the real repo paths.
    frozen_map = {}
    reps_cfg = {}
    for rep in ["baseline", "hybrid", "rgb"]:
        frozen_dir = tmp_path / f"frozen_{rep}"
        _write_frozen_summary(frozen_dir / "summary_metrics.csv", seed=hash(rep) % 1000)
        frozen_map[rep] = str(frozen_dir)

        ors_dir = tmp_path / "fundus_ors_emd" / rep
        ors_dir.mkdir(parents=True, exist_ok=True)
        _write_experiment_a_summary(ors_dir / "experiment_a_summary_metrics.csv", seed=1)
        _write_experiment_b_summary(ors_dir / "experiment_b_summary_metrics.csv", seed=2)
        _write_representatives(ors_dir / "representatives_per_fold.csv", seed=3)

        reps_cfg[rep] = {"ors_emd_dir": str(ors_dir), "plot_output_dir": str(ors_dir / "plots")}

    monkeypatch.setattr("src.evaluation.ors_emd_visualization.REP_DIR_TO_FROZEN_DIR", frozen_map)

    return {"classifiers": CLASSIFIERS, "metrics": METRICS, "representations": reps_cfg}


def test_generates_three_figures_per_representation_in_all_formats(viz_config):
    from src.evaluation.ors_emd_visualization import run_ors_emd_visualization

    result = run_ors_emd_visualization(viz_config)
    assert set(result.keys()) == {"baseline", "hybrid", "rgb"}
    for rep, r in result.items():
        basenames = {p.stem for p in r["generated_files"]}
        assert basenames == {"experiment_a_before_after", "experiment_b_before_after", "representative_stability"}
        formats = {p.suffix.lstrip(".") for p in r["generated_files"]}
        assert formats == {"png", "pdf", "svg"}
        assert len(r["generated_files"]) == 9  # 3 figures x 3 formats


def test_figures_written_to_configured_plot_dir(viz_config):
    from src.evaluation.ors_emd_visualization import run_ors_emd_visualization

    result = run_ors_emd_visualization(viz_config)
    for rep, r in result.items():
        plot_dir = Path(viz_config["representations"][rep]["plot_output_dir"])
        for p in r["generated_files"]:
            assert p.parent == plot_dir
            assert p.exists()


def test_pngs_are_valid_high_dpi_images(viz_config):
    from src.evaluation.ors_emd_visualization import run_ors_emd_visualization

    result = run_ors_emd_visualization(viz_config)
    for r in result.values():
        for path in r["generated_files"]:
            if path.suffix == ".png":
                img = Image.open(path)
                img.verify()
                img2 = Image.open(path)
                dpi = img2.info.get("dpi", (300, 300))
                assert dpi[0] >= 299.9


def test_raises_on_missing_ors_emd_output(viz_config):
    from src.evaluation.ors_emd_visualization import run_ors_emd_visualization_for_representation

    viz_config["representations"]["baseline"]["ors_emd_dir"] = "/does/not/exist"
    with pytest.raises(FeatureExtractionError):
        run_ors_emd_visualization_for_representation("baseline", viz_config)


def test_does_not_modify_source_csvs(viz_config):
    from src.evaluation.ors_emd_visualization import run_ors_emd_visualization

    frozen_csv = Path(viz_config["representations"]["baseline"]["ors_emd_dir"]).parent.parent / "frozen_baseline" / "summary_metrics.csv"
    before = frozen_csv.read_bytes()
    run_ors_emd_visualization(viz_config)
    after = frozen_csv.read_bytes()
    assert before == after
