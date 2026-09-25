"""
Unit tests for the Echo patient-level 62-D feature vector module
(src/feature_extraction/echo/patient_feature_vector.py).

Covers only the A4C+A2C concatenation/eligibility logic. Does not exercise
frame-level feature extraction, resampling, HVG/HIM, healthy-reference
selection, CV, or classification -- none of those are touched by this
module.
"""

import numpy as np
import pytest

from src.core.exceptions import FeatureExtractionError
from src.feature_extraction.echo.view_feature_vector import PatientViewHIMFeatures
from src.feature_extraction.echo.patient_feature_vector import (
    EXPECTED_VIEW_LENGTH,
    PatientEchoFeatureVector,
    PatientEchoIneligible,
    combine_patient_view_features,
)

_FEATURE_NAMES = [f"channel_{i}" for i in range(EXPECTED_VIEW_LENGTH)]


def _view_record(
    patient_id: str,
    view: str,
    seed: int,
    label=None,
    feature_names=None,
) -> PatientViewHIMFeatures:
    rng = np.random.default_rng(seed)
    return PatientViewHIMFeatures(
        patient_id=patient_id,
        view=view,
        label=label,
        feature_names=list(feature_names or _FEATURE_NAMES),
        values=rng.uniform(0.0, 1.0, size=EXPECTED_VIEW_LENGTH),
        xi_used=1.0,
        gamma_used=0.4752742,
    )


# ---------------------------------------------------------------------------
# 1. Valid A4C + A2C
# ---------------------------------------------------------------------------


def test_valid_combination_has_exactly_sixty_two_values():
    a4c = _view_record("P001", "A4C", seed=1)
    a2c = _view_record("P001", "A2C", seed=2)
    result = combine_patient_view_features(a4c, a2c)
    assert isinstance(result, PatientEchoFeatureVector)
    assert result.values.shape == (62,)
    assert len(result.feature_names) == 62


def test_first_thirty_one_equal_a4c_input():
    a4c = _view_record("P001", "A4C", seed=1)
    a2c = _view_record("P001", "A2C", seed=2)
    result = combine_patient_view_features(a4c, a2c)
    np.testing.assert_array_equal(result.values[:31], a4c.values)


def test_last_thirty_one_equal_a2c_input():
    a4c = _view_record("P001", "A4C", seed=1)
    a2c = _view_record("P001", "A2C", seed=2)
    result = combine_patient_view_features(a4c, a2c)
    np.testing.assert_array_equal(result.values[31:], a2c.values)


# ---------------------------------------------------------------------------
# 2. Feature-name ordering
# ---------------------------------------------------------------------------


def test_a4c_names_come_first_with_prefix_and_original_order():
    a4c = _view_record("P001", "A4C", seed=1)
    a2c = _view_record("P001", "A2C", seed=2)
    result = combine_patient_view_features(a4c, a2c)
    assert result.feature_names[:31] == [f"A4C_{n}" for n in a4c.feature_names]


def test_a2c_names_come_second_with_prefix_and_original_order():
    a4c = _view_record("P001", "A4C", seed=1)
    a2c = _view_record("P001", "A2C", seed=2)
    result = combine_patient_view_features(a4c, a2c)
    assert result.feature_names[31:] == [f"A2C_{n}" for n in a2c.feature_names]


def test_feature_names_never_sorted_alphabetically():
    unordered_names = ["zeta", "alpha", "mu"] + [f"channel_{i}" for i in range(28)]
    a4c = _view_record("P001", "A4C", seed=1, feature_names=unordered_names)
    a2c = _view_record("P001", "A2C", seed=2, feature_names=unordered_names)
    result = combine_patient_view_features(a4c, a2c)
    assert result.feature_names[:3] == ["A4C_zeta", "A4C_alpha", "A4C_mu"]
    assert result.feature_names[:31] != sorted(result.feature_names[:31])


# ---------------------------------------------------------------------------
# 3. Patient identity
# ---------------------------------------------------------------------------


def test_matching_patient_ids_accepted():
    a4c = _view_record("P001", "A4C", seed=1)
    a2c = _view_record("P001", "A2C", seed=2)
    result = combine_patient_view_features(a4c, a2c)
    assert result.patient_id == "P001"


def test_mismatched_patient_ids_rejected():
    a4c = _view_record("P001", "A4C", seed=1)
    a2c = _view_record("P002", "A2C", seed=2)
    with pytest.raises(FeatureExtractionError):
        combine_patient_view_features(a4c, a2c)


def test_conflicting_labels_rejected():
    a4c = _view_record("P001", "A4C", seed=1, label="Normal")
    a2c = _view_record("P001", "A2C", seed=2, label="Abnormal")
    with pytest.raises(FeatureExtractionError):
        combine_patient_view_features(a4c, a2c)


def test_label_preserved_when_consistent():
    a4c = _view_record("P001", "A4C", seed=1, label="Normal")
    a2c = _view_record("P001", "A2C", seed=2, label="Normal")
    result = combine_patient_view_features(a4c, a2c)
    assert result.label == "Normal"


# ---------------------------------------------------------------------------
# 4. View identity
# ---------------------------------------------------------------------------


def test_a4c_with_wrong_view_label_rejected():
    wrong = _view_record("P001", "A2C", seed=1)  # mislabelled as A2C
    a2c = _view_record("P001", "A2C", seed=2)
    with pytest.raises(FeatureExtractionError):
        combine_patient_view_features(wrong, a2c)


def test_a2c_with_wrong_view_label_rejected():
    a4c = _view_record("P001", "A4C", seed=1)
    wrong = _view_record("P001", "A4C", seed=2)  # mislabelled as A4C
    with pytest.raises(FeatureExtractionError):
        combine_patient_view_features(a4c, wrong)


def test_empty_view_label_rejected():
    a4c = _view_record("P001", "", seed=1)
    a2c = _view_record("P001", "A2C", seed=2)
    with pytest.raises(FeatureExtractionError):
        combine_patient_view_features(a4c, a2c)


# ---------------------------------------------------------------------------
# 5. Vector dimensionality
# ---------------------------------------------------------------------------


def test_a4c_wrong_length_rejected():
    a4c = _view_record("P001", "A4C", seed=1)
    short_a4c = PatientViewHIMFeatures(
        patient_id=a4c.patient_id,
        view=a4c.view,
        label=a4c.label,
        feature_names=a4c.feature_names[:30],
        values=a4c.values[:30],
        xi_used=a4c.xi_used,
        gamma_used=a4c.gamma_used,
    )
    a2c = _view_record("P001", "A2C", seed=2)
    with pytest.raises(FeatureExtractionError):
        combine_patient_view_features(short_a4c, a2c)


def test_a2c_wrong_length_rejected():
    a4c = _view_record("P001", "A4C", seed=1)
    a2c = _view_record("P001", "A2C", seed=2)
    short_a2c = PatientViewHIMFeatures(
        patient_id=a2c.patient_id,
        view=a2c.view,
        label=a2c.label,
        feature_names=a2c.feature_names + ["extra"],
        values=np.append(a2c.values, 0.5),
        xi_used=a2c.xi_used,
        gamma_used=a2c.gamma_used,
    )
    with pytest.raises(FeatureExtractionError):
        combine_patient_view_features(a4c, short_a2c)


# ---------------------------------------------------------------------------
# 6. Non-finite values
# ---------------------------------------------------------------------------


def test_nan_in_a4c_rejected():
    a4c = _view_record("P001", "A4C", seed=1)
    bad_values = a4c.values.copy()
    bad_values[0] = np.nan
    bad_a4c = PatientViewHIMFeatures(
        patient_id=a4c.patient_id, view=a4c.view, label=a4c.label,
        feature_names=a4c.feature_names, values=bad_values,
        xi_used=a4c.xi_used, gamma_used=a4c.gamma_used,
    )
    a2c = _view_record("P001", "A2C", seed=2)
    with pytest.raises(FeatureExtractionError):
        combine_patient_view_features(bad_a4c, a2c)


def test_inf_in_a2c_rejected():
    a4c = _view_record("P001", "A4C", seed=1)
    a2c = _view_record("P001", "A2C", seed=2)
    bad_values = a2c.values.copy()
    bad_values[-1] = np.inf
    bad_a2c = PatientViewHIMFeatures(
        patient_id=a2c.patient_id, view=a2c.view, label=a2c.label,
        feature_names=a2c.feature_names, values=bad_values,
        xi_used=a2c.xi_used, gamma_used=a2c.gamma_used,
    )
    with pytest.raises(FeatureExtractionError):
        combine_patient_view_features(a4c, bad_a2c)


# ---------------------------------------------------------------------------
# 7. Missing A2C
# ---------------------------------------------------------------------------


def test_missing_a2c_produces_ineligible_not_a_vector():
    a4c = _view_record("P001", "A4C", seed=1)
    result = combine_patient_view_features(a4c, None)
    assert isinstance(result, PatientEchoIneligible)
    assert not isinstance(result, PatientEchoFeatureVector)


def test_missing_a2c_no_zeros_no_duplication():
    a4c = _view_record("P001", "A4C", seed=1)
    result = combine_patient_view_features(a4c, None)
    # PatientEchoIneligible carries no `values`/`feature_names` array at
    # all -- there is no 62-D (or any-D) numeric vector to inspect for
    # zeros or duplicated A4C content, by construction.
    assert not hasattr(result, "values")
    assert result.available_view == "A4C"
    assert "not" in result.reason.lower() or "no a2c" in result.reason.lower()


def test_missing_a2c_patient_identity_preserved():
    a4c = _view_record("P042", "A4C", seed=7, label="Abnormal")
    result = combine_patient_view_features(a4c, None)
    assert result.patient_id == "P042"
    assert result.label == "Abnormal"


# ---------------------------------------------------------------------------
# 8. ES000026 and ES000130 (the known HMC-QU A4C-only patients)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("patient_id", ["ES000026", "ES000130"])
def test_known_a4c_only_hmcqu_patients_remain_ineligible_not_synthetic(patient_id):
    # No manifest-loading code exists yet in this repository to fetch these
    # patients' real A4C data, so this test constructs an A4C-only record
    # for each known ID directly and confirms the module's behavior is
    # "ineligible", never a fabricated 62-D row -- exactly the guarantee
    # that must hold once real manifest-driven data flows through this
    # same function.
    a4c = _view_record(patient_id, "A4C", seed=99)
    result = combine_patient_view_features(a4c, None)
    assert isinstance(result, PatientEchoIneligible)
    assert result.patient_id == patient_id
    assert result.available_view == "A4C"


# ---------------------------------------------------------------------------
# Additional: no mutation, determinism
# ---------------------------------------------------------------------------


def test_inputs_not_mutated():
    a4c = _view_record("P001", "A4C", seed=1)
    a2c = _view_record("P001", "A2C", seed=2)
    a4c_values_copy = a4c.values.copy()
    a2c_values_copy = a2c.values.copy()
    result = combine_patient_view_features(a4c, a2c)
    result.values[0] = -999.0
    np.testing.assert_array_equal(a4c.values, a4c_values_copy)
    np.testing.assert_array_equal(a2c.values, a2c_values_copy)


def test_deterministic_repeated_execution():
    a4c = _view_record("P001", "A4C", seed=1)
    a2c = _view_record("P001", "A2C", seed=2)
    first = combine_patient_view_features(a4c, a2c)
    second = combine_patient_view_features(a4c, a2c)
    assert first.feature_names == second.feature_names
    np.testing.assert_array_equal(first.values, second.values)
