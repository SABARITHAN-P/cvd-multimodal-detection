"""
Unit tests for the ORS-EMD-augmented Fundus GW cost matrix
(src/fusion/gw/costs.py::compute_fundus_cost_matrix_ors_emd_augmented,
compute_ors_emd_representative_distances).

NEW EXPERIMENT -- not part of the frozen Decision 018/020 pipeline. Real
Fundus image preprocessing (and the RGB pseudo-view materialization
directory in particular) is unavailable in this environment -- see
test_gw_costs_and_class_conditional.py's module docstring -- so these tests
use small synthetic band histograms (same convention as test_ors_emd.py),
with `costs.compute_all_histograms` monkeypatched to avoid real image I/O.
This validates the augmented-cost math and leakage guards as a code-path
test; it does not constitute real-Fundus-data validation.
"""
import numpy as np
import pandas as pd
import pytest

from src.core.exceptions import FeatureExtractionError
from src.fusion.gw import costs as costs_module
from src.fusion.gw.costs import (
    compute_fundus_cost_matrix,
    compute_fundus_cost_matrix_ors_emd_augmented,
    compute_ors_emd_representative_distances,
)


def _hist_at(center: float, spread: float = 0.02, n: int = 20) -> tuple:
    centers = np.clip(np.linspace(center - spread, center + spread, n), 0.0, 1.0)
    weights = np.ones(n) / n
    return centers, weights


def _patient_hist(center: float) -> dict:
    """4 Baseline views (OD/OS/DG/SG) x 3 bands (low/mid/high), all centered
    at `center` for simplicity -- matches FUNDUS_BASELINE_VIEWS/FUNDUS_BAND_NAMES."""
    return {
        view: {band: _hist_at(center) for band in costs_module.FUNDUS_BAND_NAMES}
        for view in costs_module.FUNDUS_BASELINE_VIEWS
    }


@pytest.fixture
def synthetic_patients_df():
    ids = ["F1", "F2", "F3", "F4"]
    return pd.DataFrame({"patient_id": ids})


@pytest.fixture
def synthetic_histograms():
    # Distinct centers so pairwise EMD terms are non-degenerate.
    return {"F1": _patient_hist(0.1), "F2": _patient_hist(0.3), "F3": _patient_hist(0.6), "F4": _patient_hist(0.9)}


@pytest.fixture(autouse=True)
def _patch_histogram_loading(monkeypatch, synthetic_histograms):
    """Bypasses real image loading: baseline_view_paths/compute_all_histograms
    are replaced so compute_fundus_cost_matrix[_ors_emd_augmented] operate on
    the synthetic histograms above instead of reading real Fundus images."""
    monkeypatch.setattr(costs_module, "baseline_view_paths", lambda df, rgb_dir: {pid: {} for pid in df["patient_id"]})
    monkeypatch.setattr(costs_module, "compute_all_histograms", lambda paths, bands, views: {
        pid: synthetic_histograms[pid] for pid in paths
    })


# --- compute_fundus_cost_matrix_ors_emd_augmented: shape/symmetry ----------

def test_augmented_cost_matrix_shape_symmetric_zero_diagonal(synthetic_patients_df):
    ors_emd_distances = {
        "F1": {"d_normal": 0.1, "d_abnormal": 0.8},
        "F2": {"d_normal": 0.2, "d_abnormal": 0.7},
        "F3": {"d_normal": 0.5, "d_abnormal": 0.4},
        "F4": {"d_normal": 0.9, "d_abnormal": 0.1},
    }
    ids = ["F1", "F2", "F3", "F4"]
    C_X = compute_fundus_cost_matrix_ors_emd_augmented(ids, synthetic_patients_df, [], ors_emd_distances)
    assert C_X.shape == (4, 4)
    assert np.allclose(C_X, C_X.T)
    assert np.all(np.diag(C_X) == 0.0)
    assert np.all(C_X >= 0.0)


# --- the ORS-EMD terms actually change the cost vs. the un-augmented C_X ---

def test_augmented_cost_differs_from_baseline_only_cost(synthetic_patients_df):
    ids = ["F1", "F2", "F3", "F4"]
    C_X_baseline = compute_fundus_cost_matrix(ids, synthetic_patients_df, [])

    ors_emd_distances_flat = {pid: {"d_normal": 0.5, "d_abnormal": 0.5} for pid in ids}  # no variation -> 0 contribution
    C_X_flat = compute_fundus_cost_matrix_ors_emd_augmented(ids, synthetic_patients_df, [], ors_emd_distances_flat)

    ors_emd_distances_varied = {
        "F1": {"d_normal": 0.0, "d_abnormal": 1.0},
        "F2": {"d_normal": 0.3, "d_abnormal": 0.7},
        "F3": {"d_normal": 0.6, "d_abnormal": 0.4},
        "F4": {"d_normal": 1.0, "d_abnormal": 0.0},
    }
    C_X_varied = compute_fundus_cost_matrix_ors_emd_augmented(ids, synthetic_patients_df, [], ors_emd_distances_varied)

    # Flat (identical) ORS-EMD distances contribute a zero term everywhere,
    # so the 14-term mean equals the 12-term baseline scaled by 12/14.
    assert np.allclose(C_X_flat, C_X_baseline * (12.0 / 14.0))
    # Varied distances must change the matrix relative to the flat case.
    assert not np.allclose(C_X_varied, C_X_flat)


# --- leakage / contract guard: missing ors_emd_distances entry -------------

def test_missing_ors_emd_entry_raises(synthetic_patients_df):
    ids = ["F1", "F2", "F3"]
    incomplete = {"F1": {"d_normal": 0.1, "d_abnormal": 0.9}, "F2": {"d_normal": 0.2, "d_abnormal": 0.8}}
    with pytest.raises(FeatureExtractionError, match="ors_emd_distances missing"):
        compute_fundus_cost_matrix_ors_emd_augmented(ids, synthetic_patients_df, [], incomplete)


def test_missing_patient_in_patients_df_raises(synthetic_patients_df):
    ors_emd_distances = {pid: {"d_normal": 0.5, "d_abnormal": 0.5} for pid in ["F1", "F2", "GHOST"]}
    with pytest.raises(FeatureExtractionError, match="not found in patients_df"):
        compute_fundus_cost_matrix_ors_emd_augmented(["F1", "F2", "GHOST"], synthetic_patients_df, [], ors_emd_distances)


# --- compute_ors_emd_representative_distances: partition + leakage guards --

def test_representative_distances_requires_exact_partition(monkeypatch, synthetic_patients_df):
    def fake_rgb_view_paths(df, rgb_dir):
        return {pid: {"OD": ""} for pid in df["patient_id"]}
    monkeypatch.setattr(costs_module, "rgb_view_paths", fake_rgb_view_paths)

    fold_train_ids = ["F1", "F2", "F3", "F4"]
    with pytest.raises(FeatureExtractionError, match="must partition"):
        compute_ors_emd_representative_distances(
            fold_train_ids, synthetic_patients_df, [], "", normal_train_ids=["F1"], abnormal_train_ids=["F3", "F4"],
        )  # F2 missing from either partition


def test_representative_distances_returns_entry_per_patient(monkeypatch, synthetic_patients_df):
    monkeypatch.setattr(costs_module, "rgb_view_paths", lambda df, rgb_dir: {pid: {"OD": ""} for pid in df["patient_id"]})
    fold_train_ids = ["F1", "F2", "F3", "F4"]
    result = compute_ors_emd_representative_distances(
        fold_train_ids, synthetic_patients_df, [], "", normal_train_ids=["F1", "F2"], abnormal_train_ids=["F3", "F4"],
    )
    assert set(result.keys()) == set(fold_train_ids)
    for pid, d in result.items():
        assert set(d.keys()) == {"d_normal", "d_abnormal"}
        assert d["d_normal"] >= 0.0
        assert d["d_abnormal"] >= 0.0
    # the Normal representative's own distance-to-itself is 0
    normal_reps = [pid for pid in ["F1", "F2"] if result[pid]["d_normal"] == 0.0]
    assert len(normal_reps) == 1
