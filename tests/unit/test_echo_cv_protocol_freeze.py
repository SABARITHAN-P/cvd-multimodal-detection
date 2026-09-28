"""
Protocol-freeze tests for CLAUDE.md Decision 012: Echo cross-validation is 5-fold
patient-level StratifiedGroupKFold, single repeat, seed 42
(configs/features/echo_cv.yaml).

These tests read the CV parameters from the actual frozen config file (not hardcoded
literals), so a future accidental change to n_splits/n_repeats/seed without a superseding
CLAUDE.md decision is caught here. They operate only on the real Echo patient manifest
(fast, patient-level DataFrame logic) -- no video decoding, no feature extraction, no
frozen Echo module other than the orchestration layer's own fold/leakage helpers.
"""

from collections import Counter
from pathlib import Path

import pytest

from src.feature_extraction.echo.echo_cv_feature_pipeline import (
    assert_reference_not_leaked,
    assert_train_val_disjoint,
    iter_folds,
)
from src.feature_extraction.echo.echo_patient_universe import load_patient_universe
from src.utils.config_parser import load_yaml_config

REAL_MANIFEST_PATH = Path("outputs/reports/echo_hmcqu/patient_manifest.csv")
ECHO_CV_CONFIG_PATH = "configs/features/echo_cv.yaml"

pytestmark = pytest.mark.skipif(
    not REAL_MANIFEST_PATH.exists(),
    reason="real Echo patient manifest not present in this checkout",
)


@pytest.fixture(scope="module")
def cv_config():
    return load_yaml_config(ECHO_CV_CONFIG_PATH)["cross_validation"]


@pytest.fixture(scope="module")
def real_universe():
    return load_patient_universe(REAL_MANIFEST_PATH)


@pytest.fixture(scope="module")
def frozen_folds(real_universe, cv_config):
    return iter_folds(
        real_universe, n_splits=cv_config["n_splits"], seed=cv_config["seed"], repeat_id=0
    )


# ---------------------------------------------------------------------------
# Decision 012 parameter values themselves
# ---------------------------------------------------------------------------


def test_frozen_cv_config_matches_decision_012(cv_config):
    assert cv_config["n_splits"] == 5
    assert cv_config["n_repeats"] == 1
    assert cv_config["seed"] == 42


# ---------------------------------------------------------------------------
# Primary cohort
# ---------------------------------------------------------------------------


def test_primary_cohort_exactly_130_patients(real_universe):
    assert len(real_universe) == 130
    assert real_universe["patient_id"].is_unique


def test_no_tau_only_or_a4c_only_patient_in_primary_cohort(real_universe):
    ids = set(real_universe["patient_id"])
    # ES000026 / ES000130: A4C-only (no A2C at all).
    assert "ES000026" not in ids
    assert "ES000130" not in ids
    # ES000174: A2C present only as a TAU extension.
    assert "ES000174" not in ids


# ---------------------------------------------------------------------------
# Fold count and validation coverage
# ---------------------------------------------------------------------------


def test_exactly_5_folds_produced(frozen_folds, cv_config):
    assert len(frozen_folds) == cv_config["n_splits"] == 5


def test_every_primary_cohort_patient_in_exactly_one_validation_fold(frozen_folds, real_universe):
    val_id_occurrences = Counter()
    for _, _, val_df in frozen_folds:
        for pid in val_df["patient_id"]:
            val_id_occurrences[pid] += 1

    all_cohort_ids = set(real_universe["patient_id"])
    assert set(val_id_occurrences.keys()) == all_cohort_ids
    assert all(count == 1 for count in val_id_occurrences.values())


# ---------------------------------------------------------------------------
# Disjointness / duplicate-group constraint, every fold
# ---------------------------------------------------------------------------


def test_train_val_disjoint_every_fold(frozen_folds):
    for fold_id, train_df, val_df in frozen_folds:
        assert_train_val_disjoint(train_df, val_df, repeat_id=0, fold_id=fold_id)  # must not raise


def test_duplicate_groups_never_cross_train_val_every_fold(frozen_folds):
    for fold_id, train_df, val_df in frozen_folds:
        train_groups = set(train_df["group_id"])
        val_groups = set(val_df["group_id"])
        assert not (train_groups & val_groups), f"fold {fold_id}: group crossed train/val"

    # Concretely confirm the two known in-cohort duplicate pairs, across all 5 folds.
    for fold_id, train_df, val_df in frozen_folds:
        train_ids, val_ids = set(train_df["patient_id"]), set(val_df["patient_id"])
        for pair in (("ES000080", "ES000178"), ("ES000072", "ES000196")):
            both_train = all(pid in train_ids for pid in pair)
            both_val = all(pid in val_ids for pid in pair)
            assert both_train or both_val, f"fold {fold_id}: duplicate pair {pair} split"


# ---------------------------------------------------------------------------
# Determinism with the frozen seed
# ---------------------------------------------------------------------------


def test_fold_construction_deterministic_with_frozen_seed(real_universe, cv_config):
    run_1 = iter_folds(real_universe, n_splits=cv_config["n_splits"], seed=cv_config["seed"])
    run_2 = iter_folds(real_universe, n_splits=cv_config["n_splits"], seed=cv_config["seed"])

    assert len(run_1) == len(run_2) == 5
    for (fold_id_1, train_1, val_1), (fold_id_2, train_2, val_2) in zip(run_1, run_2):
        assert fold_id_1 == fold_id_2
        assert list(train_1["patient_id"]) == list(train_2["patient_id"])
        assert list(val_1["patient_id"]) == list(val_2["patient_id"])


# ---------------------------------------------------------------------------
# Healthy-reference candidate scoping (DataFrame level -- no video decode)
# ---------------------------------------------------------------------------


def test_healthy_reference_candidates_only_from_training_normal_patients(frozen_folds):
    for fold_id, train_df, val_df in frozen_folds:
        healthy_train_df = train_df[train_df["label"] == 0]
        train_ids = set(train_df["patient_id"])
        val_ids = set(val_df["patient_id"])

        candidate_ids = set(healthy_train_df["patient_id"])
        assert candidate_ids <= train_ids, f"fold {fold_id}: a reference candidate is not a training patient"
        assert not (candidate_ids & val_ids), f"fold {fold_id}: a reference candidate is a validation patient"
        assert (healthy_train_df["label"] == 0).all(), f"fold {fold_id}: a non-Normal patient is a reference candidate"


def test_no_validation_patient_can_enter_reference_selection(frozen_folds):
    for fold_id, train_df, val_df in frozen_folds:
        val_patient_ids = set(val_df["patient_id"])
        val_group_ids = set(val_df["group_id"])

        # Attempted leak: pretend every validation patient also contributed to the reference.
        with pytest.raises(AssertionError):
            assert_reference_not_leaked(
                val_patient_ids, train_df, val_patient_ids, val_group_ids, repeat_id=0, fold_id=fold_id
            )

        # The real candidate set (Normal training patients) must never trigger this assertion.
        healthy_train_df = train_df[train_df["label"] == 0]
        assert_reference_not_leaked(
            set(healthy_train_df["patient_id"]), train_df, val_patient_ids, val_group_ids,
            repeat_id=0, fold_id=fold_id,
        )  # must not raise
