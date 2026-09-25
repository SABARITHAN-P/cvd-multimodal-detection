"""
Unit tests for the Echo temporal resampling module
(src/feature_extraction/echo/temporal_resampling.py).

Covers only variable-length -> fixed-50-length linear interpolation, per the
locked methodology in that module's docstring. Does not exercise frame
feature extraction or HVG/HIM construction -- those are separate modules.
"""

import numpy as np
import pytest

from src.core.exceptions import FeatureExtractionError
from src.feature_extraction.echo.temporal_resampling import (
    SEQUENCE_LENGTH,
    resample_to_fixed_length,
)


# ---------------------------------------------------------------------------
# 1. Empty input
# ---------------------------------------------------------------------------


def test_rejects_empty_input():
    with pytest.raises(FeatureExtractionError):
        resample_to_fixed_length([])


# ---------------------------------------------------------------------------
# 2. NaN input
# ---------------------------------------------------------------------------


def test_rejects_nan_input():
    sequence = [1.0, 2.0, float("nan"), 4.0]
    with pytest.raises(FeatureExtractionError):
        resample_to_fixed_length(sequence)


# ---------------------------------------------------------------------------
# 3. Inf input
# ---------------------------------------------------------------------------


def test_rejects_inf_input():
    sequence = [1.0, float("inf"), 3.0]
    with pytest.raises(FeatureExtractionError):
        resample_to_fixed_length(sequence)


def test_rejects_negative_inf_input():
    sequence = [1.0, float("-inf"), 3.0]
    with pytest.raises(FeatureExtractionError):
        resample_to_fixed_length(sequence)


# ---------------------------------------------------------------------------
# 4. Single value -> 50 repeated values
# ---------------------------------------------------------------------------


def test_single_value_repeated_fifty_times():
    result = resample_to_fixed_length([7.0])
    assert result.shape == (SEQUENCE_LENGTH,)
    assert np.all(result == 7.0)


# ---------------------------------------------------------------------------
# 5. Exactly 50 values -> identity/equivalent output
# ---------------------------------------------------------------------------


def test_fifty_values_returns_equivalent_sequence():
    sequence = np.arange(SEQUENCE_LENGTH, dtype=np.float64) * 1.5
    result = resample_to_fixed_length(sequence)
    assert np.array_equal(result, sequence)


# ---------------------------------------------------------------------------
# 6. Fewer than 50 values -> correct length and endpoint preservation
# ---------------------------------------------------------------------------


def test_upsampling_correct_length_and_endpoints():
    sequence = [1.0, 5.0, 2.0, 9.0, 3.0]  # n = 5 < 50
    result = resample_to_fixed_length(sequence)
    assert result.shape == (SEQUENCE_LENGTH,)
    assert result[0] == 1.0
    assert result[-1] == 3.0


# ---------------------------------------------------------------------------
# 7. Greater than 50 values -> correct length and endpoint preservation
# ---------------------------------------------------------------------------


def test_downsampling_correct_length_and_endpoints():
    sequence = np.linspace(0.0, 100.0, num=137, dtype=np.float64)  # n = 137 > 50
    result = resample_to_fixed_length(sequence)
    assert result.shape == (SEQUENCE_LENGTH,)
    assert result[0] == 0.0
    assert result[-1] == 100.0


# ---------------------------------------------------------------------------
# 8. Known simple linear sequence -> expected interpolated values
# ---------------------------------------------------------------------------


def test_linear_ramp_upsample_matches_expected_values():
    # y = x for x in [0, 1, 2] (n=3). Normalized input positions: [0, 0.5, 1].
    # Resampling to 5 output points at normalized positions [0, .25, .5, .75, 1]
    # over a linear ramp must exactly match those positions scaled to [0, 2].
    sequence = [0.0, 1.0, 2.0]
    original_positions = np.linspace(0.0, 1.0, num=3)
    target_positions = np.linspace(0.0, 1.0, num=5)
    expected = np.interp(target_positions, original_positions, sequence)

    # Verify against the temporal_resampling module's own 50-length behavior
    # by checking the underlying linear relationship directly (y == 2 * t).
    result = resample_to_fixed_length(sequence)
    t = np.linspace(0.0, 1.0, num=SEQUENCE_LENGTH)
    np.testing.assert_allclose(result, 2.0 * t, atol=1e-12)
    # Sanity-check the 5-point hand-derivation used to justify the formula.
    np.testing.assert_allclose(expected, [0.0, 0.5, 1.0, 1.5, 2.0], atol=1e-12)


# ---------------------------------------------------------------------------
# 9. Constant sequence -> remains constant
# ---------------------------------------------------------------------------


def test_constant_sequence_remains_constant():
    sequence = np.full(17, 4.25, dtype=np.float64)
    result = resample_to_fixed_length(sequence)
    assert np.all(result == 4.25)


# ---------------------------------------------------------------------------
# 10. Output contains only finite values
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n", [1, 5, 50, 200])
def test_output_is_always_finite(n):
    rng = np.random.default_rng(0)
    sequence = rng.normal(size=n)
    result = resample_to_fixed_length(sequence)
    assert np.all(np.isfinite(result))


# ---------------------------------------------------------------------------
# 11. Output shape is exactly (50,)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n", [1, 2, 13, 49, 50, 51, 137])
def test_output_shape_is_always_fifty(n):
    rng = np.random.default_rng(1)
    sequence = rng.normal(size=n)
    result = resample_to_fixed_length(sequence)
    assert result.shape == (SEQUENCE_LENGTH,)
    assert result.dtype == np.float64


# ---------------------------------------------------------------------------
# 12. Input is not unexpectedly mutated
# ---------------------------------------------------------------------------


def test_input_not_mutated():
    sequence = np.array([1.0, 5.0, 2.0, 9.0, 3.0], dtype=np.float64)
    original = sequence.copy()
    resample_to_fixed_length(sequence)
    assert np.array_equal(sequence, original)


def test_fifty_length_input_not_mutated():
    sequence = np.arange(SEQUENCE_LENGTH, dtype=np.float64)
    original = sequence.copy()
    result = resample_to_fixed_length(sequence)
    result[0] = 999.0
    assert sequence[0] == original[0]


# ---------------------------------------------------------------------------
# Additional: rejection of non-1D / non-numeric input, determinism
# ---------------------------------------------------------------------------


def test_rejects_non_1d_input():
    with pytest.raises(FeatureExtractionError):
        resample_to_fixed_length(np.zeros((5, 2)))


def test_rejects_non_numeric_input():
    with pytest.raises(FeatureExtractionError):
        resample_to_fixed_length(["a", "b", "c"])


def test_deterministic():
    rng = np.random.default_rng(99)
    sequence = rng.normal(size=13)
    first = resample_to_fixed_length(sequence)
    second = resample_to_fixed_length(sequence)
    assert np.array_equal(first, second)
