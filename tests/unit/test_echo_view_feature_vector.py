"""
Unit tests for the Echo patient-view HIM feature vector orchestration module
(src/feature_extraction/echo/view_feature_vector.py).

Covers only the composition of temporal_resampling -> hvg -> him_distance
for ONE (patient, view) pair's 31 channels. Does not exercise A4C/A2C
combination, missing-view handling, CV, classifiers, or fusion -- none of
those are implemented here or by this module (see its docstring for the
explicit, repository-verified reason those are out of scope).
"""

import numpy as np
import pytest

from src.core.exceptions import FeatureExtractionError
from src.feature_extraction.echo.hvg import SEQUENCE_LENGTH, build_hvg
from src.feature_extraction.echo.him_distance import DEFAULT_GAMMA, DEFAULT_XI
from src.feature_extraction.echo.view_feature_vector import (
    PatientViewHIMFeatures,
    compute_patient_view_him_features,
)

# The exact 31-channel names/order frame_features.py itself produces (7
# first-order metrics, then 24 GLCM channels: distances=[1,2] x
# angles=[0,90] x properties=[contrast,homogeneity,energy,correlation,
# dissimilarity,ASM]). Reproduced here only to build test fixtures --
# never re-derived or asserted as "the" canonical source; the module under
# test takes its channel order directly from the caller-supplied dict.
_FIRST_ORDER = ["mean", "variance", "std", "skewness", "kurtosis", "energy", "entropy"]
_GLCM_PROPERTIES = ["contrast", "homogeneity", "energy", "correlation", "dissimilarity", "ASM"]
_GLCM_SUFFIXES = ["d1_a0", "d1_a90", "d2_a0", "d2_a90"]
_ALL_CHANNELS = list(_FIRST_ORDER) + [
    f"glcm_{prop}_{suffix}" for suffix in _GLCM_SUFFIXES for prop in _GLCM_PROPERTIES
]


def _rng_sequence(seed: int, n: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.normal(size=n)


def _make_temporal_sequences(base_seed: int, n_frames: int = 13) -> dict:
    return {
        name: _rng_sequence(base_seed + i, n_frames) for i, name in enumerate(_ALL_CHANNELS)
    }


def _make_healthy_representatives(base_seed: int) -> dict:
    return {
        name: build_hvg(_rng_sequence(base_seed + 1000 + i, SEQUENCE_LENGTH))
        for i, name in enumerate(_ALL_CHANNELS)
    }


# ---------------------------------------------------------------------------
# 1. One video + one view produces exactly 31 HIM values
# ---------------------------------------------------------------------------


def test_produces_exactly_thirty_one_values():
    sequences = _make_temporal_sequences(1)
    representatives = _make_healthy_representatives(1)
    result = compute_patient_view_him_features(
        "ES000001", "A4C", sequences, representatives
    )
    assert len(result.feature_names) == 31
    assert result.values.shape == (31,)


# ---------------------------------------------------------------------------
# 2. All 31 expected feature names are present
# ---------------------------------------------------------------------------


def test_all_expected_feature_names_present():
    sequences = _make_temporal_sequences(2)
    representatives = _make_healthy_representatives(2)
    result = compute_patient_view_him_features(
        "ES000002", "A4C", sequences, representatives
    )
    assert set(result.feature_names) == set(_ALL_CHANNELS)


# ---------------------------------------------------------------------------
# 3. Feature ordering is deterministic (matches input dict order)
# ---------------------------------------------------------------------------


def test_feature_ordering_matches_input_dict_order():
    sequences = _make_temporal_sequences(3)
    representatives = _make_healthy_representatives(3)
    result = compute_patient_view_him_features(
        "ES000003", "A4C", sequences, representatives
    )
    assert result.feature_names == list(sequences.keys())


# ---------------------------------------------------------------------------
# 4. Every feature is processed independently (one channel's sequence
#    cannot influence another channel's HIM value)
# ---------------------------------------------------------------------------


def test_channels_processed_independently():
    sequences = _make_temporal_sequences(4)
    representatives = _make_healthy_representatives(4)
    baseline = compute_patient_view_him_features("P", "A4C", sequences, representatives)

    mutated_sequences = dict(sequences)
    mutated_sequences["mean"] = _rng_sequence(9999, 13)  # change only one channel
    mutated_result = compute_patient_view_him_features(
        "P", "A4C", mutated_sequences, representatives
    )

    mean_idx = baseline.feature_names.index("mean")
    other_idx = baseline.feature_names.index("variance")
    assert not np.isclose(baseline.values[mean_idx], mutated_result.values[mean_idx])
    assert np.isclose(baseline.values[other_idx], mutated_result.values[other_idx])


# ---------------------------------------------------------------------------
# 5. Each feature uses its corresponding healthy representative
# ---------------------------------------------------------------------------


def test_each_channel_uses_its_own_representative():
    sequences = _make_temporal_sequences(5)
    representatives = _make_healthy_representatives(5)
    baseline = compute_patient_view_him_features("P", "A4C", sequences, representatives)

    swapped_representatives = dict(representatives)
    swapped_representatives["mean"] = representatives["variance"]
    swapped_result = compute_patient_view_him_features(
        "P", "A4C", sequences, swapped_representatives
    )

    mean_idx = baseline.feature_names.index("mean")
    other_idx = baseline.feature_names.index("variance")
    assert not np.isclose(baseline.values[mean_idx], swapped_result.values[mean_idx])
    assert np.isclose(baseline.values[other_idx], swapped_result.values[other_idx])


# ---------------------------------------------------------------------------
# 6. Resulting HIM values are finite
# ---------------------------------------------------------------------------


def test_all_values_finite():
    sequences = _make_temporal_sequences(6)
    representatives = _make_healthy_representatives(6)
    result = compute_patient_view_him_features("P", "A4C", sequences, representatives)
    assert np.all(np.isfinite(result.values))


# ---------------------------------------------------------------------------
# 7. Known synthetic case produces the expected HIM feature value
# ---------------------------------------------------------------------------


def test_identical_patient_and_representative_gives_zero_him():
    # A patient whose resampled+HVG'd sequence is *identical* to the
    # representative graph must have HIM == 0 for that channel exactly.
    sequences = {"mean": np.linspace(0.0, 1.0, num=SEQUENCE_LENGTH)}
    representative_graph = build_hvg(sequences["mean"])
    result = compute_patient_view_him_features(
        "P", "A4C", sequences, {"mean": representative_graph}
    )
    assert result.values[0] == pytest.approx(0.0, abs=1e-6)


# ---------------------------------------------------------------------------
# 8. Patient identity is preserved
# ---------------------------------------------------------------------------


def test_patient_identity_and_view_preserved():
    sequences = _make_temporal_sequences(8)
    representatives = _make_healthy_representatives(8)
    result = compute_patient_view_him_features(
        "ES000008", "A2C", sequences, representatives, label="Normal"
    )
    assert result.patient_id == "ES000008"
    assert result.view == "A2C"
    assert result.label == "Normal"


# ---------------------------------------------------------------------------
# 9. No input graph/sequence is mutated
# ---------------------------------------------------------------------------


def test_inputs_not_mutated():
    sequences = _make_temporal_sequences(9)
    representatives = _make_healthy_representatives(9)
    sequences_copy = {k: v.copy() for k, v in sequences.items()}
    representatives_copy = {k: v.copy() for k, v in representatives.items()}

    compute_patient_view_him_features("P", "A4C", sequences, representatives)

    for name in sequences:
        assert np.array_equal(sequences[name], sequences_copy[name])
    for name in representatives:
        assert np.array_equal(representatives[name], representatives_copy[name])


# ---------------------------------------------------------------------------
# 11. A4C and A2C are not accidentally mixed before per-feature HVG
#     construction (verified at the API level: each call is scoped to
#     exactly one view's own sequences/representatives; there is no
#     mechanism here that could pull in another view's data).
# ---------------------------------------------------------------------------


def test_a4c_and_a2c_calls_are_independent():
    a4c_sequences = _make_temporal_sequences(11)
    a2c_sequences = _make_temporal_sequences(12)
    representatives = _make_healthy_representatives(11)

    a4c_result = compute_patient_view_him_features(
        "P", "A4C", a4c_sequences, representatives
    )
    a2c_result = compute_patient_view_him_features(
        "P", "A2C", a2c_sequences, representatives
    )

    assert a4c_result.view == "A4C"
    assert a2c_result.view == "A2C"
    assert not np.allclose(a4c_result.values, a2c_result.values)


# ---------------------------------------------------------------------------
# 12. Repeated execution is deterministic
# ---------------------------------------------------------------------------


def test_deterministic_repeated_execution():
    sequences = _make_temporal_sequences(13)
    representatives = _make_healthy_representatives(13)
    first = compute_patient_view_him_features("P", "A4C", sequences, representatives)
    second = compute_patient_view_him_features("P", "A4C", sequences, representatives)
    assert first.feature_names == second.feature_names
    np.testing.assert_array_equal(first.values, second.values)


# ---------------------------------------------------------------------------
# Validation / error handling
# ---------------------------------------------------------------------------


def test_rejects_empty_patient_id():
    sequences = _make_temporal_sequences(14)
    representatives = _make_healthy_representatives(14)
    with pytest.raises(FeatureExtractionError):
        compute_patient_view_him_features("", "A4C", sequences, representatives)


def test_rejects_empty_view():
    sequences = _make_temporal_sequences(15)
    representatives = _make_healthy_representatives(15)
    with pytest.raises(FeatureExtractionError):
        compute_patient_view_him_features("P", "", sequences, representatives)


def test_rejects_empty_temporal_sequences():
    representatives = _make_healthy_representatives(16)
    with pytest.raises(FeatureExtractionError):
        compute_patient_view_him_features("P", "A4C", {}, representatives)


def test_rejects_missing_representative_for_a_channel():
    sequences = _make_temporal_sequences(17)
    representatives = _make_healthy_representatives(17)
    del representatives["mean"]
    with pytest.raises(FeatureExtractionError):
        compute_patient_view_him_features("P", "A4C", sequences, representatives)


def test_propagates_invalid_representative_shape():
    sequences = _make_temporal_sequences(18)
    representatives = _make_healthy_representatives(18)
    representatives["mean"] = np.zeros((49, 49), dtype=np.int64)
    with pytest.raises(FeatureExtractionError):
        compute_patient_view_him_features("P", "A4C", sequences, representatives)


# ---------------------------------------------------------------------------
# Integration-style test: real resampling -> HVG -> HIM, end to end, using
# actual (non-mocked) frame_features-shaped temporal sequences.
# ---------------------------------------------------------------------------


def test_end_to_end_integration_real_pipeline():
    sequences = {
        "mean": _rng_sequence(21, 37),  # variable length, not pre-resampled
        "entropy": _rng_sequence(22, 8),
    }
    representatives = {
        "mean": build_hvg(_rng_sequence(1021, SEQUENCE_LENGTH)),
        "entropy": build_hvg(_rng_sequence(1022, SEQUENCE_LENGTH)),
    }
    result = compute_patient_view_him_features(
        "ES000099", "A4C", sequences, representatives, label="Abnormal"
    )
    assert result.feature_names == ["mean", "entropy"]
    assert result.values.shape == (2,)
    assert np.all(np.isfinite(result.values))
    assert result.xi_used == DEFAULT_XI
    assert result.gamma_used == DEFAULT_GAMMA
    assert isinstance(result, PatientViewHIMFeatures)
