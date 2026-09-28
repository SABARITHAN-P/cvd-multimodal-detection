"""
Unit tests for the Echo CV orchestration layer
(src/feature_extraction/echo/echo_cv_feature_pipeline.py).

These tests exercise fold construction, duplicate-group enforcement, disjointness
assertions, the leakage assertion, and reproducibility WITHOUT decoding any real video
(the heavy preprocessing/feature-extraction path, already covered by the frozen modules'
own test suites, is not re-tested here). Fold-construction tests use the real Echo
manifest (read-only CSV access only) so Decision 010's actual duplicate pairs
(ES000080/ES000178, ES000072/ES000196) are verified against real data, not a fabricated
fixture. The output round-trip test uses a small synthetic fold (no manifest/videos
needed).
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.core.exceptions import FeatureExtractionError
from src.evaluation.cross_validation import iter_fold_dirs, load_fold_features
from src.feature_extraction.echo.echo_cv_feature_pipeline import (
    assert_reference_not_leaked,
    assert_train_val_disjoint,
    iter_folds,
)
from src.feature_extraction.echo.echo_patient_universe import load_patient_universe

REAL_MANIFEST_PATH = Path("outputs/reports/echo_hmcqu/patient_manifest.csv")

pytestmark = pytest.mark.skipif(
    not REAL_MANIFEST_PATH.exists(),
    reason="real Echo patient manifest not present in this checkout",
)


@pytest.fixture(scope="module")
def real_universe():
    return load_patient_universe(REAL_MANIFEST_PATH)


# ---------------------------------------------------------------------------
# Test 2: duplicate groups
# ---------------------------------------------------------------------------


def test_duplicate_pairs_share_group_id(real_universe):
    by_id = real_universe.set_index("patient_id")
    assert by_id.loc["ES000080", "group_id"] == by_id.loc["ES000178", "group_id"]
    assert by_id.loc["ES000072", "group_id"] == by_id.loc["ES000196", "group_id"]


def test_non_duplicate_patients_have_singleton_group_id(real_universe):
    by_id = real_universe.set_index("patient_id")
    non_dup_patients = real_universe.loc[real_universe["dup_group_id"].isna(), "patient_id"]
    for patient_id in non_dup_patients:
        assert by_id.loc[patient_id, "group_id"] == patient_id


def test_duplicate_pairs_never_split_across_folds(real_universe):
    for fold_id, train_df, val_df in iter_folds(real_universe, n_splits=5, seed=42):
        train_groups = set(train_df["group_id"])
        val_groups = set(val_df["group_id"])
        assert not (train_groups & val_groups), f"fold {fold_id}: group split across train/val"

        # The two known in-cohort duplicate pairs must land together every fold: both
        # members in train, or both in validation -- never one in each.
        train_ids = set(train_df["patient_id"])
        val_ids = set(val_df["patient_id"])
        for pair in (("ES000080", "ES000178"), ("ES000072", "ES000196")):
            both_train = all(pid in train_ids for pid in pair)
            both_val = all(pid in val_ids for pid in pair)
            assert both_train or both_val, f"fold {fold_id}: duplicate pair {pair} split across train/val"


# ---------------------------------------------------------------------------
# Test 3: train/validation disjointness
# ---------------------------------------------------------------------------


def test_assert_train_val_disjoint_passes_for_disjoint_folds(real_universe):
    for fold_id, train_df, val_df in iter_folds(real_universe, n_splits=5, seed=42):
        assert_train_val_disjoint(train_df, val_df, repeat_id=0, fold_id=fold_id)  # must not raise


def test_assert_train_val_disjoint_raises_on_patient_overlap():
    train_df = pd.DataFrame({"patient_id": ["P1", "P2"], "group_id": ["P1", "P2"]})
    val_df = pd.DataFrame({"patient_id": ["P2", "P3"], "group_id": ["P2", "P3"]})
    with pytest.raises(FeatureExtractionError):
        assert_train_val_disjoint(train_df, val_df, repeat_id=0, fold_id=0)


def test_assert_train_val_disjoint_raises_on_group_overlap_without_patient_overlap():
    # Different patients, but the same duplicate group -- must still be rejected.
    train_df = pd.DataFrame({"patient_id": ["P1"], "group_id": ["DUP01"]})
    val_df = pd.DataFrame({"patient_id": ["P2"], "group_id": ["DUP01"]})
    with pytest.raises(FeatureExtractionError):
        assert_train_val_disjoint(train_df, val_df, repeat_id=0, fold_id=0)


# ---------------------------------------------------------------------------
# Test 4: healthy-reference leakage assertion
# ---------------------------------------------------------------------------


def test_reference_leakage_assertion_raises_when_val_patient_in_reference():
    train_df = pd.DataFrame({"patient_id": ["P1", "P2"], "group_id": ["P1", "P2"]})
    reference_patient_ids = {"P1", "P3"}  # P3 is (incorrectly) a validation patient
    val_patient_ids = {"P3", "P4"}
    val_group_ids = {"P3", "P4"}
    with pytest.raises(AssertionError):
        assert_reference_not_leaked(
            reference_patient_ids, train_df, val_patient_ids, val_group_ids, repeat_id=0, fold_id=0
        )


def test_reference_leakage_assertion_raises_when_val_shares_group_with_reference_patient():
    # Reference patient P1 (in train_df) shares a duplicate group with a val patient.
    train_df = pd.DataFrame({"patient_id": ["P1"], "group_id": ["DUP01"]})
    reference_patient_ids = {"P1"}
    val_patient_ids = {"P2"}
    val_group_ids = {"DUP01"}  # P2's group happens to equal P1's group
    with pytest.raises(AssertionError):
        assert_reference_not_leaked(
            reference_patient_ids, train_df, val_patient_ids, val_group_ids, repeat_id=0, fold_id=0
        )


def test_reference_leakage_assertion_passes_for_clean_fold():
    train_df = pd.DataFrame({"patient_id": ["P1", "P2"], "group_id": ["P1", "P2"]})
    reference_patient_ids = {"P1"}
    val_patient_ids = {"P3"}
    val_group_ids = {"P3"}
    assert_reference_not_leaked(
        reference_patient_ids, train_df, val_patient_ids, val_group_ids, repeat_id=0, fold_id=0
    )  # must not raise


# ---------------------------------------------------------------------------
# Test 5: reproducibility
# ---------------------------------------------------------------------------


def test_fold_construction_is_reproducible_with_same_seed(real_universe):
    run_1 = iter_folds(real_universe, n_splits=5, seed=42)
    run_2 = iter_folds(real_universe, n_splits=5, seed=42)

    assert len(run_1) == len(run_2)
    for (fold_id_1, train_1, val_1), (fold_id_2, train_2, val_2) in zip(run_1, run_2):
        assert fold_id_1 == fold_id_2
        assert list(train_1["patient_id"]) == list(train_2["patient_id"])
        assert list(val_1["patient_id"]) == list(val_2["patient_id"])
        assert list(train_1["group_id"]) == list(train_2["group_id"])


def test_fold_construction_differs_with_different_seed(real_universe):
    run_seed_42 = iter_folds(real_universe, n_splits=5, seed=42)
    run_seed_7 = iter_folds(real_universe, n_splits=5, seed=7)
    val_ids_42 = [sorted(val_df["patient_id"]) for _, _, val_df in run_seed_42]
    val_ids_7 = [sorted(val_df["patient_id"]) for _, _, val_df in run_seed_7]
    assert val_ids_42 != val_ids_7


# ---------------------------------------------------------------------------
# Test 6: output round trip (no video decoding; synthetic small fold)
# ---------------------------------------------------------------------------


def _real_62_feature_names():
    from src.feature_extraction.echo.frame_features import extract_temporal_feature_sequences
    from src.utils.config_parser import load_yaml_config

    config = load_yaml_config("configs/features/echo_frame_features.yaml")
    stub_frame = np.zeros((64, 64), dtype=np.float64)
    sequences = extract_temporal_feature_sequences(
        [stub_frame], config, intensity_range=(0.0, 1.0), bins=64
    )
    channel_names = list(sequences.keys())
    assert len(channel_names) == 31
    return [f"A4C_{name}" for name in channel_names] + [f"A2C_{name}" for name in channel_names]


def test_synthetic_fold_output_round_trips_through_cross_validation_loader(tmp_path):
    feature_names = _real_62_feature_names()
    assert len(feature_names) == 62

    rng = np.random.default_rng(0)

    def make_df(patient_ids):
        data = {"patient_id": patient_ids, "label": [i % 2 for i in range(len(patient_ids))]}
        for name in feature_names:
            data[name] = rng.random(len(patient_ids))
        return pd.DataFrame(data)

    fold_dir = tmp_path / "repeat_0" / "fold_0"
    fold_dir.mkdir(parents=True)
    make_df(["P1", "P2", "P3"]).to_csv(fold_dir / "train_features.csv", index=False)
    make_df(["P4", "P5"]).to_csv(fold_dir / "val_features.csv", index=False)

    fold_dirs = iter_fold_dirs(tmp_path)
    assert fold_dirs == [fold_dir]

    X_train, y_train, X_val, y_val, names = load_fold_features(fold_dir)
    assert X_train.shape == (3, 62)
    assert X_val.shape == (2, 62)
    assert names == feature_names
    assert set(names[:31]) == {n for n in feature_names if n.startswith("A4C_")}
    assert set(names[31:]) == {n for n in feature_names if n.startswith("A2C_")}
