"""
Unit tests for the Echo primary two-view patient universe loader
(src/feature_extraction/echo/echo_patient_universe.py).

Uses a small synthetic manifest fixture (not the real 162-row manifest) covering every
cohort-membership case: primary two-view, A4C-only, TAU-A2C-only, and the two in-cohort
duplicate pairs approved in CLAUDE.md Decision 010.
"""

import csv
from pathlib import Path

import pytest

from src.core.exceptions import FeatureExtractionError
from src.feature_extraction.echo.echo_patient_universe import load_patient_universe

MANIFEST_COLUMNS = [
    "patient_id", "a4c_available", "a4c_path", "a4c_video_label",
    "a2c_available", "a2c_path", "a2c_video_label", "a2c_tau_extension",
    "dup_group_ids",
]


def _row(patient_id, a4c_available, a2c_available, a2c_tau_extension, a4c_label="non-MI",
         a2c_label="non-MI", dup_group_ids=""):
    return {
        "patient_id": patient_id,
        "a4c_available": str(a4c_available),
        "a4c_path": f"datasets/HMC-QU/A4C/{patient_id}.avi" if a4c_available else "",
        "a4c_video_label": a4c_label,
        "a2c_available": str(a2c_available),
        "a2c_path": f"datasets/HMC-QU/A2C/{patient_id}.avi" if a2c_available else "",
        "a2c_video_label": a2c_label,
        "a2c_tau_extension": str(a2c_tau_extension),
        "dup_group_ids": dup_group_ids,
    }


def _write_manifest(path: Path, rows) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


@pytest.fixture
def synthetic_manifest(tmp_path):
    rows = [
        # 4 primary two-view patients, 2 of them a genuine in-cohort duplicate pair
        _row("ES000001", True, True, False, a4c_label="non-MI"),
        _row("ES000002", True, True, False, a4c_label="MI"),
        _row("ES000080", True, True, False, a4c_label="MI", dup_group_ids="DUP02"),
        _row("ES000178", True, True, False, a4c_label="MI", dup_group_ids="DUP02"),
        # A4C-only (no A2C at all) -- must be excluded
        _row("ES000026", True, False, False),
        # A2C available only as a TAU extension -- must be excluded
        _row("ES000174", True, True, True, dup_group_ids="DUP01"),
    ]
    path = tmp_path / "patient_manifest.csv"
    _write_manifest(path, rows)
    return path


def test_primary_cohort_filter_excludes_a4c_only_and_tau_only(synthetic_manifest):
    universe = load_patient_universe(synthetic_manifest, expected_cohort_size=4)
    assert set(universe["patient_id"]) == {"ES000001", "ES000002", "ES000080", "ES000178"}
    assert "ES000026" not in set(universe["patient_id"])  # A4C-only
    assert "ES000174" not in set(universe["patient_id"])  # TAU A2C-only


def test_expected_cohort_size_mismatch_raises(synthetic_manifest):
    with pytest.raises(FeatureExtractionError):
        load_patient_universe(synthetic_manifest, expected_cohort_size=130)


def test_expected_cohort_size_none_skips_check(synthetic_manifest):
    universe = load_patient_universe(synthetic_manifest, expected_cohort_size=None)
    assert len(universe) == 4


def test_labels_mapped_from_a4c_video_label_only(synthetic_manifest):
    universe = load_patient_universe(synthetic_manifest, expected_cohort_size=4)
    by_id = universe.set_index("patient_id")
    assert by_id.loc["ES000001", "label"] == 0  # non-MI
    assert by_id.loc["ES000002", "label"] == 1  # MI


def test_group_id_uses_dup_group_id_when_present(synthetic_manifest):
    universe = load_patient_universe(synthetic_manifest, expected_cohort_size=4)
    by_id = universe.set_index("patient_id")
    assert by_id.loc["ES000080", "group_id"] == "DUP02"
    assert by_id.loc["ES000178", "group_id"] == "DUP02"
    assert by_id.loc["ES000080", "group_id"] == by_id.loc["ES000178", "group_id"]


def test_group_id_falls_back_to_patient_id_for_non_duplicates(synthetic_manifest):
    universe = load_patient_universe(synthetic_manifest, expected_cohort_size=4)
    by_id = universe.set_index("patient_id")
    assert by_id.loc["ES000001", "group_id"] == "ES000001"
    assert by_id.loc["ES000002", "group_id"] == "ES000002"


def test_dup_group_computed_after_cohort_filter_not_before(synthetic_manifest):
    """ES000174 (DUP01) is excluded from the primary cohort (TAU-only A2C); its exclusion
    must not affect any other patient's group_id."""
    universe = load_patient_universe(synthetic_manifest, expected_cohort_size=4)
    assert "ES000174" not in set(universe["patient_id"])
    # No remaining patient should carry DUP01 as a group_id -- it never had an in-cohort partner.
    assert "DUP01" not in set(universe["group_id"])


def test_no_null_group_ids(synthetic_manifest):
    universe = load_patient_universe(synthetic_manifest, expected_cohort_size=4)
    assert universe["group_id"].notna().all()
    assert (universe["group_id"].astype(str).str.strip() != "").all()


def test_missing_manifest_raises(tmp_path):
    with pytest.raises(FeatureExtractionError):
        load_patient_universe(tmp_path / "does_not_exist.csv")


def test_duplicate_patient_id_rows_raise(tmp_path):
    rows = [
        _row("ES000001", True, True, False),
        _row("ES000001", True, True, False),
    ]
    path = tmp_path / "patient_manifest.csv"
    _write_manifest(path, rows)
    with pytest.raises(FeatureExtractionError):
        load_patient_universe(path, expected_cohort_size=None)


def test_missing_a4c_path_raises(tmp_path):
    rows = [_row("ES000001", True, True, False)]
    rows[0]["a4c_path"] = ""
    path = tmp_path / "patient_manifest.csv"
    _write_manifest(path, rows)
    with pytest.raises(FeatureExtractionError):
        load_patient_universe(path, expected_cohort_size=None)


def test_unrecognized_label_raises(tmp_path):
    rows = [_row("ES000001", True, True, False, a4c_label="unknown")]
    path = tmp_path / "patient_manifest.csv"
    _write_manifest(path, rows)
    with pytest.raises(FeatureExtractionError):
        load_patient_universe(path, expected_cohort_size=None)
