"""
Unit tests for src/feature_extraction/echo/frame_features.py.

Every call below explicitly supplies `intensity_range`/`bins` -- this is a
TEST-ONLY convention (0.0-255.0, 64 bins), chosen only because these tests
need *some* concrete values to exercise the module; it is NOT a claim about
what the real Echo preprocessing pipeline's output range will be, which
remains an open project decision (see the module's own docstring).
"""

import numpy as np
import pytest

from src.core.exceptions import FeatureExtractionError
from src.feature_extraction.echo.frame_features import (
    compute_first_order_features,
    compute_glcm_features,
    extract_temporal_feature_sequences,
)

INTENSITY_RANGE = (0.0, 255.0)
BINS = 64


def _config(distances=(1, 2), angles=(0.0, np.pi / 2), properties=None, levels=64):
    if properties is None:
        properties = ["contrast", "homogeneity", "energy", "correlation", "dissimilarity", "ASM"]
    return {
        "first_order_stats": {
            "enabled": True,
            "metrics": ["mean", "variance", "std", "skewness", "kurtosis", "energy", "entropy"],
        },
        "glcm_texture": {
            "enabled": True,
            "distances": list(distances),
            "angles": list(angles),
            "properties": properties,
            "levels": levels,
        },
    }


def _constant_frame(value: float, shape=(8, 8)) -> np.ndarray:
    return np.full(shape, value, dtype=np.float64)


def _gradient_frame(shape=(8, 8)) -> np.ndarray:
    row = np.linspace(0, 255, shape[1])
    return np.tile(row, (shape[0], 1))


# ---------------------------------------------------------------------------
# 1. Exact feature count
# ---------------------------------------------------------------------------


def test_exact_feature_count():
    frame = _gradient_frame()
    config = _config()
    result = extract_temporal_feature_sequences(
        [frame], config, intensity_range=INTENSITY_RANGE, bins=BINS
    )
    assert len(result) == 31

    fo = compute_first_order_features(frame, intensity_range=INTENSITY_RANGE, bins=BINS)
    assert len(fo) == 7
    glcm = compute_glcm_features(frame, config, intensity_range=INTENSITY_RANGE)
    assert len(glcm) == 24


# ---------------------------------------------------------------------------
# 2. Channel names
# ---------------------------------------------------------------------------


def test_channel_names_unique_and_expected():
    frame = _gradient_frame()
    config = _config()
    result = extract_temporal_feature_sequences(
        [frame], config, intensity_range=INTENSITY_RANGE, bins=BINS
    )
    names = set(result.keys())
    assert len(names) == 31  # no collisions

    expected_first_order = {"mean", "variance", "std", "skewness", "kurtosis", "energy", "entropy"}
    assert expected_first_order.issubset(names)

    for prop in ["contrast", "homogeneity", "energy", "correlation", "dissimilarity", "ASM"]:
        for d in [1, 2]:
            for a in ["a0", "a90"]:
                assert f"glcm_{prop}_d{d}_{a}" in names


# ---------------------------------------------------------------------------
# 3. Temporal length
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n_frames", [1, 5, 13, 46])
def test_temporal_length_matches_input(n_frames):
    frames = [_gradient_frame() for _ in range(n_frames)]
    config = _config()
    result = extract_temporal_feature_sequences(
        frames, config, intensity_range=INTENSITY_RANGE, bins=BINS
    )
    for name, seq in result.items():
        assert seq.shape == (n_frames,), f"channel '{name}' has shape {seq.shape}, expected ({n_frames},)"


# ---------------------------------------------------------------------------
# 4. Frame order preserved
# ---------------------------------------------------------------------------


def test_frame_order_preserved():
    low = _constant_frame(10.0)
    high = _constant_frame(200.0)
    config = _config()

    seq_low_high = extract_temporal_feature_sequences(
        [low, high], config, intensity_range=INTENSITY_RANGE, bins=BINS
    )
    seq_high_low = extract_temporal_feature_sequences(
        [high, low], config, intensity_range=INTENSITY_RANGE, bins=BINS
    )

    assert seq_low_high["mean"][0] == pytest.approx(10.0)
    assert seq_low_high["mean"][1] == pytest.approx(200.0)
    assert seq_high_low["mean"][0] == pytest.approx(200.0)
    assert seq_high_low["mean"][1] == pytest.approx(10.0)


# ---------------------------------------------------------------------------
# 5. Constant image -- mathematically well-defined properties
# ---------------------------------------------------------------------------


def test_constant_frame_deterministic_properties():
    frame = _constant_frame(100.0)
    config = _config()

    fo = compute_first_order_features(frame, intensity_range=INTENSITY_RANGE, bins=BINS)
    assert fo["variance"] == pytest.approx(0.0)
    assert fo["std"] == pytest.approx(0.0)
    assert fo["mean"] == pytest.approx(100.0)
    # skewness/kurtosis are mathematically undefined (0/0) for a constant
    # distribution; scipy correctly returns NaN rather than an arbitrary value.
    assert np.isnan(fo["skewness"])
    assert np.isnan(fo["kurtosis"])
    # Entropy of a single-valued distribution is exactly 0 (all mass in one bin);
    # energy of a one-hot probability vector is exactly 1.
    assert fo["entropy"] == pytest.approx(0.0)
    assert fo["energy"] == pytest.approx(1.0)

    glcm = compute_glcm_features(frame, config, intensity_range=INTENSITY_RANGE)
    # A constant frame's co-occurrence matrix has all mass on one diagonal
    # entry, for every distance/angle -- these are exact, not approximate.
    for d in [1, 2]:
        for a in ["a0", "a90"]:
            assert glcm[f"glcm_contrast_d{d}_{a}"] == pytest.approx(0.0)
            assert glcm[f"glcm_dissimilarity_d{d}_{a}"] == pytest.approx(0.0)
            assert glcm[f"glcm_homogeneity_d{d}_{a}"] == pytest.approx(1.0)
            assert glcm[f"glcm_ASM_d{d}_{a}"] == pytest.approx(1.0)
            assert glcm[f"glcm_energy_d{d}_{a}"] == pytest.approx(1.0)
            assert glcm[f"glcm_correlation_d{d}_{a}"] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# 6. Determinism
# ---------------------------------------------------------------------------


def test_determinism():
    frames = [_gradient_frame(), _constant_frame(50.0), _gradient_frame()]
    config = _config()
    first = extract_temporal_feature_sequences(frames, config, intensity_range=INTENSITY_RANGE, bins=BINS)
    second = extract_temporal_feature_sequences(frames, config, intensity_range=INTENSITY_RANGE, bins=BINS)
    for name in first:
        # equal_nan=True: skewness/kurtosis of the constant frame are
        # mathematically NaN (0/0) on both runs; NaN == NaN must count as
        # "identical" for a determinism check, unlike default array_equal.
        assert np.array_equal(first[name], second[name], equal_nan=True)


# ---------------------------------------------------------------------------
# 7. Dimension validation
# ---------------------------------------------------------------------------


def test_rejects_inconsistent_frame_dimensions():
    frames = [_gradient_frame(shape=(8, 8)), _gradient_frame(shape=(10, 10))]
    with pytest.raises(FeatureExtractionError):
        extract_temporal_feature_sequences(frames, _config(), intensity_range=INTENSITY_RANGE, bins=BINS)


# ---------------------------------------------------------------------------
# 8. Multi-channel input rejected
# ---------------------------------------------------------------------------


def test_rejects_multichannel_frame():
    rgb_frame = np.zeros((8, 8, 3), dtype=np.float64)
    with pytest.raises(FeatureExtractionError):
        compute_first_order_features(rgb_frame, intensity_range=INTENSITY_RANGE, bins=BINS)
    with pytest.raises(FeatureExtractionError):
        extract_temporal_feature_sequences(
            [rgb_frame], _config(), intensity_range=INTENSITY_RANGE, bins=BINS
        )


# ---------------------------------------------------------------------------
# 9. Empty input rejected
# ---------------------------------------------------------------------------


def test_rejects_empty_frame_sequence():
    with pytest.raises(FeatureExtractionError):
        extract_temporal_feature_sequences([], _config(), intensity_range=INTENSITY_RANGE, bins=BINS)


def test_rejects_empty_frame():
    with pytest.raises(FeatureExtractionError):
        compute_first_order_features(
            np.zeros((0, 0)), intensity_range=INTENSITY_RANGE, bins=BINS
        )


# ---------------------------------------------------------------------------
# 10. NaN/Inf rejected
# ---------------------------------------------------------------------------


def test_rejects_nan_frame():
    frame = _gradient_frame()
    frame[0, 0] = np.nan
    with pytest.raises(FeatureExtractionError):
        compute_first_order_features(frame, intensity_range=INTENSITY_RANGE, bins=BINS)


def test_rejects_inf_frame():
    frame = _gradient_frame()
    frame[0, 0] = np.inf
    with pytest.raises(FeatureExtractionError):
        compute_glcm_features(frame, _config(), intensity_range=INTENSITY_RANGE)


# ---------------------------------------------------------------------------
# 11. GLCM config changes -> channel set changes
# ---------------------------------------------------------------------------


def test_glcm_channel_set_follows_config():
    frame = _gradient_frame()
    small_config = _config(distances=(1,), angles=(0.0,), properties=["contrast"])
    glcm = compute_glcm_features(frame, small_config, intensity_range=INTENSITY_RANGE)
    assert set(glcm.keys()) == {"glcm_contrast_d1_a0"}


def test_invalid_glcm_property_rejected():
    frame = _gradient_frame()
    bad_config = _config(properties=["not_a_real_property"])
    with pytest.raises(FeatureExtractionError):
        compute_glcm_features(frame, bad_config, intensity_range=INTENSITY_RANGE)


def test_invalid_levels_rejected():
    frame = _gradient_frame()
    bad_config = _config(levels=1)
    with pytest.raises(FeatureExtractionError):
        compute_glcm_features(frame, bad_config, intensity_range=INTENSITY_RANGE)


def test_unsupported_first_order_metric_rejected():
    frame = _gradient_frame()
    with pytest.raises(FeatureExtractionError):
        compute_first_order_features(
            frame, metrics=["not_a_real_metric"], intensity_range=INTENSITY_RANGE, bins=BINS
        )


# ---------------------------------------------------------------------------
# 12. No temporal resampling
# ---------------------------------------------------------------------------


def test_thirteen_frames_produce_thirteen_values_not_fifty():
    frames = [_gradient_frame() for _ in range(13)]
    result = extract_temporal_feature_sequences(
        frames, _config(), intensity_range=INTENSITY_RANGE, bins=BINS
    )
    for name, seq in result.items():
        assert len(seq) == 13
        assert len(seq) != 50


# ---------------------------------------------------------------------------
# 13. Known-input sanity
# ---------------------------------------------------------------------------


def test_known_input_first_order_sanity():
    # A small, hand-computable frame: half zeros, half at 255.
    frame = np.array(
        [
            [0.0, 0.0, 255.0, 255.0],
            [0.0, 0.0, 255.0, 255.0],
        ]
    )
    fo = compute_first_order_features(frame, intensity_range=(0.0, 255.0), bins=2)
    # Direct hand calculation: 4 zeros, 4 values of 255 -> mean = 127.5,
    # variance = mean((x-127.5)^2) = 127.5^2 = 16256.25.
    assert fo["mean"] == pytest.approx(127.5)
    assert fo["variance"] == pytest.approx(127.5 ** 2)
    assert fo["std"] == pytest.approx(127.5)
    # With bins=2 spanning [0,255], all zeros fall in bin 0 and all 255s in
    # bin 1 -> p = [0.5, 0.5] exactly -> energy = 0.5, entropy = 1 bit.
    assert fo["energy"] == pytest.approx(0.5)
    assert fo["entropy"] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Required-parameter contract: intensity_range/bins have no default anywhere.
# ---------------------------------------------------------------------------


def test_intensity_range_and_bins_are_mandatory_no_default():
    frame = _gradient_frame()
    with pytest.raises(TypeError):
        compute_first_order_features(frame)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        compute_glcm_features(frame, _config())  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        extract_temporal_feature_sequences([frame], _config())  # type: ignore[call-arg]


# ---------------------------------------------------------------------------
# 14. Mask-aware feature extraction (sector validity mask)
#
# True = valid (sector) pixel, included in every metric below (including
# the histogram). False = ignored (outside-sector/background) pixel,
# excluded. mask=None reproduces the exact prior unmasked behavior.
# ---------------------------------------------------------------------------


def test_mask_none_preserves_existing_output():
    frame = _gradient_frame()
    without_mask = compute_first_order_features(frame, intensity_range=INTENSITY_RANGE, bins=BINS)
    with_none = compute_first_order_features(
        frame, intensity_range=INTENSITY_RANGE, bins=BINS, mask=None
    )
    assert without_mask == with_none


def test_all_true_mask_equals_mask_none():
    frame = _gradient_frame()
    mask = np.ones(frame.shape, dtype=bool)
    unmasked = compute_first_order_features(frame, intensity_range=INTENSITY_RANGE, bins=BINS)
    masked = compute_first_order_features(
        frame, intensity_range=INTENSITY_RANGE, bins=BINS, mask=mask
    )
    for key in unmasked:
        assert masked[key] == pytest.approx(unmasked[key])

    unmasked_glcm = compute_glcm_features(frame, _config(), intensity_range=INTENSITY_RANGE)
    masked_glcm = compute_glcm_features(frame, _config(), intensity_range=INTENSITY_RANGE, mask=mask)
    for key in unmasked_glcm:
        assert masked_glcm[key] == pytest.approx(unmasked_glcm[key])


def test_all_false_mask_rejected():
    frame = _gradient_frame()
    mask = np.zeros(frame.shape, dtype=bool)
    with pytest.raises(FeatureExtractionError):
        compute_first_order_features(frame, intensity_range=INTENSITY_RANGE, bins=BINS, mask=mask)
    with pytest.raises(FeatureExtractionError):
        compute_glcm_features(frame, _config(), intensity_range=INTENSITY_RANGE, mask=mask)


def test_mask_shape_mismatch_rejected():
    frame = _gradient_frame(shape=(8, 8))
    bad_mask = np.ones((8, 7), dtype=bool)
    with pytest.raises(FeatureExtractionError):
        compute_first_order_features(frame, intensity_range=INTENSITY_RANGE, bins=BINS, mask=bad_mask)
    with pytest.raises(FeatureExtractionError):
        compute_glcm_features(frame, _config(), intensity_range=INTENSITY_RANGE, mask=bad_mask)


def test_mask_dtype_validation():
    frame = _gradient_frame()
    non_bool_mask = np.ones(frame.shape, dtype=np.int64)
    with pytest.raises(FeatureExtractionError):
        compute_first_order_features(
            frame, intensity_range=INTENSITY_RANGE, bins=BINS, mask=non_bool_mask
        )


def test_nan_still_rejected_with_mask_supplied():
    frame = _gradient_frame()
    frame = frame.copy()
    frame[0, 0] = np.nan
    mask = np.ones(frame.shape, dtype=bool)
    with pytest.raises(FeatureExtractionError):
        compute_first_order_features(frame, intensity_range=INTENSITY_RANGE, bins=BINS, mask=mask)


def test_inf_still_rejected_with_mask_supplied():
    frame = _gradient_frame()
    frame = frame.copy()
    frame[0, 0] = np.inf
    mask = np.ones(frame.shape, dtype=bool)
    with pytest.raises(FeatureExtractionError):
        compute_first_order_features(frame, intensity_range=INTENSITY_RANGE, bins=BINS, mask=mask)


def test_masked_mean_equals_direct_calculation():
    frame = _gradient_frame(shape=(6, 6))
    mask = np.zeros(frame.shape, dtype=bool)
    mask[:3, :] = True  # top half only
    fo = compute_first_order_features(frame, intensity_range=INTENSITY_RANGE, bins=BINS, mask=mask)
    assert fo["mean"] == pytest.approx(frame[mask].mean())


def test_masked_variance_and_std_equal_direct_calculation():
    frame = _gradient_frame(shape=(6, 6))
    mask = np.zeros(frame.shape, dtype=bool)
    mask[:, :3] = True  # left half only
    fo = compute_first_order_features(frame, intensity_range=INTENSITY_RANGE, bins=BINS, mask=mask)
    assert fo["variance"] == pytest.approx(frame[mask].var())
    assert fo["std"] == pytest.approx(frame[mask].std())


def test_masked_histogram_matches_direct_histogram_and_sums_to_one():
    # Small hand-computable frame: mask selects only the four 0-valued
    # pixels and one 255-valued pixel -> 4 zeros + 1 value of 255.
    frame = np.array(
        [
            [0.0, 0.0, 255.0, 255.0],
            [0.0, 0.0, 255.0, 255.0],
        ]
    )
    mask = np.array(
        [
            [True, True, True, False],
            [True, True, False, False],
        ]
    )
    # Selected values: 0, 0, 255, 0, 0 -> 4 zeros, 1 value of 255.
    fo = compute_first_order_features(frame, intensity_range=(0.0, 255.0), bins=2, mask=mask)
    values = frame[mask]
    counts, _ = np.histogram(values, bins=2, range=(0.0, 255.0))
    p = counts.astype(np.float64) / counts.sum()
    assert p.sum() == pytest.approx(1.0)
    expected_energy = float(np.sum(p ** 2))
    expected_entropy = float(-np.sum(p[p > 0] * np.log2(p[p > 0])))
    assert fo["energy"] == pytest.approx(expected_energy)
    assert fo["entropy"] == pytest.approx(expected_entropy)
    assert fo["mean"] == pytest.approx(values.mean())


def test_masked_glcm_exact_valid_pair_semantics():
    # Hand-constructed 3x3 frame/mask (per the task's own worked example):
    #   frame:            mask (True = valid):
    #     0 1 2              T T F
    #     3 4 5              T T F
    #     6 7 8              F F F
    # For offset (distance=1, angle=0): dy=0, dx=+1. Ordered pairs before
    # masking (row-major): (0,1) (1,2) (3,4) (4,5) (6,7) (7,8).
    # Pair (0,1): both pixels valid -> counted (entirely inside True region).
    # Pair (1,2): source valid, destination invalid -> excluded (crosses
    #   into the False region).
    # Pair (3,4): both valid -> counted.
    # Pair (4,5): destination invalid -> excluded.
    # Pair (6,7), (7,8): both pixels invalid (background/background) -> excluded.
    # intensity_range=(0,8), levels=9 maps integers 0..8 to themselves
    # exactly, so the expected co-occurrence pairs are (0,1) and (3,4).
    # Symmetrized: P[0,1]=P[1,0]=P[3,4]=P[4,3]=0.25 (4 total entries).
    #   contrast    = 0.25*(0-1)^2*2 + 0.25*(3-4)^2*2 = 1.0
    #   homogeneity = 4 * 0.25/(1+1^2) = 0.5
    frame = np.array([[0.0, 1.0, 2.0], [3.0, 4.0, 5.0], [6.0, 7.0, 8.0]])
    mask = np.array([[True, True, False], [True, True, False], [False, False, False]])
    config = _config(distances=(1,), angles=(0.0,), properties=["contrast", "homogeneity"], levels=9)
    result = compute_glcm_features(frame, config, intensity_range=(0.0, 8.0), mask=mask)
    assert result["glcm_contrast_d1_a0"] == pytest.approx(1.0)
    assert result["glcm_homogeneity_d1_a0"] == pytest.approx(0.5)


def test_masked_glcm_zero_valid_pairs_raises():
    # A checkerboard-style mask where no two horizontally adjacent pixels
    # are ever both valid -> zero valid pairs for the (distance=1, angle=0)
    # offset specifically.
    frame = np.arange(16, dtype=np.float64).reshape(4, 4)
    mask = np.array(
        [
            [True, False, True, False],
            [True, False, True, False],
            [True, False, True, False],
            [True, False, True, False],
        ]
    )
    config = _config(distances=(1,), angles=(0.0,), properties=["contrast"], levels=16)
    with pytest.raises(FeatureExtractionError):
        compute_glcm_features(frame, config, intensity_range=(0.0, 15.0), mask=mask)


def test_masked_glcm_constant_valid_intensity_preserves_correlation_convention():
    frame = np.array([[5.0, 5.0, 9.0], [5.0, 5.0, 9.0], [9.0, 9.0, 9.0]])
    mask = np.array([[True, True, False], [True, True, False], [False, False, False]])
    config = _config(distances=(1,), angles=(0.0,), properties=["correlation"], levels=10)
    result = compute_glcm_features(frame, config, intensity_range=(0.0, 10.0), mask=mask)
    # Only the constant-valued (5,5) top-left block participates -> the
    # existing "constant image" convention (correlation = 1.0) applies.
    assert result["glcm_correlation_d1_a0"] == pytest.approx(1.0)


def test_masked_feature_names_and_order_unchanged():
    frame = _gradient_frame()
    mask = np.ones(frame.shape, dtype=bool)
    unmasked = compute_first_order_features(frame, intensity_range=INTENSITY_RANGE, bins=BINS)
    masked = compute_first_order_features(frame, intensity_range=INTENSITY_RANGE, bins=BINS, mask=mask)
    assert list(unmasked.keys()) == list(masked.keys())

    unmasked_glcm = compute_glcm_features(frame, _config(), intensity_range=INTENSITY_RANGE)
    masked_glcm = compute_glcm_features(frame, _config(), intensity_range=INTENSITY_RANGE, mask=mask)
    assert list(unmasked_glcm.keys()) == list(masked_glcm.keys())


def test_temporal_extraction_accepts_mask():
    frames = [_gradient_frame() for _ in range(5)]
    mask = np.ones(frames[0].shape, dtype=bool)
    mask[:, -1] = False  # exclude the rightmost column
    result = extract_temporal_feature_sequences(
        frames, _config(), intensity_range=INTENSITY_RANGE, bins=BINS, mask=mask
    )
    for seq in result.values():
        assert seq.shape == (5,)
        assert np.all(np.isfinite(seq))


def test_temporal_extraction_masked_output_same_keys_and_order_as_unmasked():
    frames = [_gradient_frame() for _ in range(3)]
    mask = np.ones(frames[0].shape, dtype=bool)
    unmasked = extract_temporal_feature_sequences(
        frames, _config(), intensity_range=INTENSITY_RANGE, bins=BINS
    )
    masked = extract_temporal_feature_sequences(
        frames, _config(), intensity_range=INTENSITY_RANGE, bins=BINS, mask=mask
    )
    assert list(unmasked.keys()) == list(masked.keys())
