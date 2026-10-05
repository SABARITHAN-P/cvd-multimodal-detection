"""Unit tests for the experimental Echo temporal-signal constructors."""

import numpy as np
import pytest

from scripts.echo_temporal_signal_experiment.temporal_signals import (
    ATOMIC_SIGNALS,
    SIGNAL_CONFIGS,
    compute_temporal_sequences,
    edge_density,
    roi_mean_intensity,
)
from src.core.exceptions import FeatureExtractionError


@pytest.fixture
def frames_and_mask():
    rng = np.random.default_rng(42)
    frames = rng.random((6, 32, 32))
    mask = np.zeros((32, 32), dtype=bool)
    mask[8:24, 8:24] = True
    return frames, mask


def test_every_atomic_signal_returns_one_value_per_frame(frames_and_mask):
    frames, mask = frames_and_mask
    for name, fn in ATOMIC_SIGNALS.items():
        out = fn(frames, mask)
        assert out.shape == (frames.shape[0],), f"{name} returned shape {out.shape}"
        assert np.isfinite(out).all(), f"{name} produced non-finite value(s)"


def test_roi_mean_intensity_matches_manual_computation(frames_and_mask):
    frames, mask = frames_and_mask
    out = roi_mean_intensity(frames, mask)
    expected = np.array([frame[mask].mean() for frame in frames])
    np.testing.assert_allclose(out, expected)


def test_edge_density_is_a_fraction(frames_and_mask):
    frames, mask = frames_and_mask
    out = edge_density(frames, mask)
    assert (out >= 0).all() and (out <= 1).all()


def test_rejects_empty_mask():
    frames = np.random.default_rng(0).random((3, 16, 16))
    mask = np.zeros((16, 16), dtype=bool)
    with pytest.raises(FeatureExtractionError):
        roi_mean_intensity(frames, mask)


def test_rejects_mismatched_mask_shape():
    frames = np.random.default_rng(0).random((3, 16, 16))
    mask = np.ones((8, 8), dtype=bool)
    with pytest.raises(FeatureExtractionError):
        roi_mean_intensity(frames, mask)


def test_compute_temporal_sequences_known_config(frames_and_mask):
    frames, mask = frames_and_mask
    result = compute_temporal_sequences(frames, mask, "intensity_basic")
    assert set(result.keys()) == {"roi_mean_intensity", "roi_median_intensity", "roi_std_intensity"}
    for seq in result.values():
        assert seq.shape == (frames.shape[0],)


def test_compute_temporal_sequences_unknown_config_raises(frames_and_mask):
    frames, mask = frames_and_mask
    with pytest.raises(FeatureExtractionError):
        compute_temporal_sequences(frames, mask, "not_a_real_config")


def test_signal_configs_are_internally_consistent():
    for config_name, channels in SIGNAL_CONFIGS.items():
        assert len(channels) >= 1, f"{config_name} has no channels"
        for channel_name in channels:
            assert channel_name in ATOMIC_SIGNALS, f"{config_name} references unknown channel '{channel_name}'"
