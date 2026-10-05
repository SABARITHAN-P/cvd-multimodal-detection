"""
Alternative Temporal-Signal Constructors (experimental, not frozen)
=======================================================================
Each function here computes ONE scalar per preprocessed Echo frame (so, for
an (M, H, W) preprocessed video, returns a shape-(M,) array) from the frame's
raw pixel values and the video's sector-validity mask -- the exact same
"one channel, variable-length-N sequence" contract the frozen
src/feature_extraction/echo/frame_features.py module uses for its own
first-order/GLCM channels, so these outputs feed directly, unmodified, into
the frozen resample_to_fixed_length -> build_hvg -> HIM chain.

None of these are claims from Chavan et al., Jurman et al., or Ipsen &
Mikhailov -- they are this experiment's own classical image/signal
descriptors, scoped to the same ROI-masking discipline the frozen
preprocessing module already establishes (True = valid sector pixel).

Input contract for every atomic signal function:
    frames: (M, H, W) float64 array in [0, 1] (PreprocessedEchoVideo.frames)
    mask:   (H, W) bool array, True = valid sector pixel (PreprocessedEchoVideo.mask)
Output: (M,) float64 array, one value per frame, in temporal (frame) order --
EXCEPT the two optical-flow channels below, which are defined between
consecutive frame PAIRS and so return (M-1,) values; temporal_resampling.py's
resample_to_fixed_length accepts any length >= 1, and view_feature_vector.py
resamples each channel independently, so a shorter flow-channel sequence
needs no special-casing anywhere downstream.
"""

from typing import Callable, Dict

import cv2
import numpy as np

from src.core.exceptions import FeatureExtractionError
from scripts.echo_temporal_signal_experiment.regional_masks import build_regional_masks

HISTOGRAM_BINS = 64
HISTOGRAM_RANGE = (0.0, 1.0)


def _validate_inputs(frames: np.ndarray, mask: np.ndarray) -> None:
    if frames.ndim != 3:
        raise FeatureExtractionError(f"frames must be (M, H, W); got shape {frames.shape}")
    if mask.shape != frames.shape[1:]:
        raise FeatureExtractionError(f"mask shape {mask.shape} does not match frame shape {frames.shape[1:]}")
    if mask.dtype != np.bool_:
        raise FeatureExtractionError(f"mask must be boolean; got dtype {mask.dtype}")
    if not mask.any():
        raise FeatureExtractionError("mask contains no valid (True) pixels")


# ---------------------------------------------------------------------------
# ROI intensity statistics
# ---------------------------------------------------------------------------


def roi_mean_intensity(frames: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Mean sector-pixel intensity per frame (classical first-order signal)."""
    _validate_inputs(frames, mask)
    return np.array([float(frame[mask].mean()) for frame in frames], dtype=np.float64)


def roi_median_intensity(frames: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Median sector-pixel intensity per frame (robust to speckle outliers)."""
    _validate_inputs(frames, mask)
    return np.array([float(np.median(frame[mask])) for frame in frames], dtype=np.float64)


def roi_std_intensity(frames: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Standard deviation of sector-pixel intensity per frame (speckle/texture spread)."""
    _validate_inputs(frames, mask)
    return np.array([float(frame[mask].std(ddof=0)) for frame in frames], dtype=np.float64)


def roi_variance_intensity(frames: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Variance of sector-pixel intensity per frame."""
    _validate_inputs(frames, mask)
    return np.array([float(frame[mask].var(ddof=0)) for frame in frames], dtype=np.float64)


def temporal_signal_energy(frames: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Mean squared sector-pixel intensity per frame (classical signal energy,
    distinct from the frozen pipeline's histogram-probability-based 'energy')."""
    _validate_inputs(frames, mask)
    return np.array([float(np.mean(np.square(frame[mask]))) for frame in frames], dtype=np.float64)


def temporal_intensity_entropy(frames: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Shannon entropy (bits) of each frame's sector-pixel intensity histogram
    (64 bins over [0, 1]), independently reimplemented for this experiment."""
    _validate_inputs(frames, mask)
    out = np.empty(frames.shape[0], dtype=np.float64)
    for idx, frame in enumerate(frames):
        values = np.clip(frame[mask], *HISTOGRAM_RANGE)
        counts, _ = np.histogram(values, bins=HISTOGRAM_BINS, range=HISTOGRAM_RANGE)
        total = counts.sum()
        if total == 0:
            raise FeatureExtractionError("Frame histogram has zero total count; cannot normalize.")
        p = counts.astype(np.float64) / float(total)
        nonzero = p[p > 0]
        out[idx] = float(-np.sum(nonzero * np.log2(nonzero)))
    return out


# ---------------------------------------------------------------------------
# Gradient / edge (wall-motion-sensitive) signals
# ---------------------------------------------------------------------------


def gradient_magnitude_mean(frames: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Mean Sobel gradient magnitude over sector pixels per frame (edge
    sharpness / myocardial border contrast, classical gradient descriptor)."""
    _validate_inputs(frames, mask)
    out = np.empty(frames.shape[0], dtype=np.float64)
    for idx, frame in enumerate(frames):
        gx = cv2.Sobel(frame, cv2.CV_64F, 1, 0, ksize=3)
        gy = cv2.Sobel(frame, cv2.CV_64F, 0, 1, ksize=3)
        magnitude = np.sqrt(gx ** 2 + gy ** 2)
        out[idx] = float(magnitude[mask].mean())
    return out


def edge_density(frames: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Fraction of sector pixels flagged as an edge (Canny) per frame."""
    _validate_inputs(frames, mask)
    out = np.empty(frames.shape[0], dtype=np.float64)
    n_valid = int(mask.sum())
    for idx, frame in enumerate(frames):
        frame_u8 = np.clip(frame * 255.0, 0, 255).astype(np.uint8)
        edges = cv2.Canny(frame_u8, threshold1=50, threshold2=150)
        out[idx] = float((edges.astype(bool) & mask).sum()) / float(n_valid)
    return out


# ---------------------------------------------------------------------------
# Frequency-domain descriptors
# ---------------------------------------------------------------------------


def _radial_frequency_grid(shape) -> np.ndarray:
    h, w = shape
    cy, cx = h / 2.0, w / 2.0
    yy, xx = np.mgrid[0:h, 0:w]
    return np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)


def spectral_centroid(frames: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Radial-frequency-weighted centroid of each frame's 2D FFT magnitude
    spectrum (mask-zeroed outside the sector before transforming), a
    classical frequency-domain descriptor of the frame's spatial texture
    coarseness/fineness."""
    _validate_inputs(frames, mask)
    radius = _radial_frequency_grid(mask.shape)
    out = np.empty(frames.shape[0], dtype=np.float64)
    for idx, frame in enumerate(frames):
        masked_frame = np.where(mask, frame, 0.0)
        spectrum = np.abs(np.fft.fftshift(np.fft.fft2(masked_frame)))
        total = spectrum.sum()
        if total == 0:
            raise FeatureExtractionError("Zero-energy FFT spectrum; cannot compute centroid.")
        out[idx] = float(np.sum(spectrum * radius) / total)
    return out


def high_frequency_energy_ratio(frames: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Fraction of each frame's 2D FFT magnitude-squared energy lying outside
    a central low-frequency disk (radius = 1/8 of the smaller frame
    dimension), a classical coarse/fine texture-energy-ratio descriptor."""
    _validate_inputs(frames, mask)
    radius = _radial_frequency_grid(mask.shape)
    cutoff = min(mask.shape) / 8.0
    high_freq_region = radius > cutoff
    out = np.empty(frames.shape[0], dtype=np.float64)
    for idx, frame in enumerate(frames):
        masked_frame = np.where(mask, frame, 0.0)
        spectrum = np.abs(np.fft.fftshift(np.fft.fft2(masked_frame))) ** 2
        total = spectrum.sum()
        if total == 0:
            raise FeatureExtractionError("Zero-energy FFT spectrum; cannot compute ratio.")
        out[idx] = float(spectrum[high_freq_region].sum() / total)
    return out


# ---------------------------------------------------------------------------
# Optical flow (wall-motion/velocity signals, classical Farneback dense flow)
# ---------------------------------------------------------------------------
#
# Every signal above describes what a single frame LOOKS like (intensity,
# texture, edges, spectral content). None of them directly measure wall
# DISPLACEMENT between frames, which is the actual clinical criterion for MI
# (akinesis/hypokinesis of a wall segment). Dense optical flow (Farnebaeck,
# G. Farneback, "Two-Frame Motion Estimation Based on Polynomial Expansion",
# SCIA 2003) is the same classical, non-learned motion-estimation family used
# in echocardiography speckle-tracking wall-motion analysis: it solves a
# local brightness-constancy/polynomial-expansion equation per pixel, with no
# learned parameters -- still a handcrafted descriptor, not a deep model.
#
# Defined on consecutive frame PAIRS (see module docstring): channel length
# is (M-1,), not (M,).

_FARNEBACK_PARAMS = dict(pyr_scale=0.5, levels=3, winsize=15, iterations=3, poly_n=5, poly_sigma=1.2, flags=0)


def _flow_magnitudes(frames: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """(M-1, n_valid_pixels) per-pixel flow magnitude for every consecutive frame pair."""
    _validate_inputs(frames, mask)
    if frames.shape[0] < 2:
        raise FeatureExtractionError("Optical flow requires at least 2 frames")
    frames_u8 = np.clip(frames * 255.0, 0, 255).astype(np.uint8)
    magnitudes = []
    for i in range(frames_u8.shape[0] - 1):
        flow = cv2.calcOpticalFlowFarneback(frames_u8[i], frames_u8[i + 1], None, **_FARNEBACK_PARAMS)
        mag = np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2)
        magnitudes.append(mag[mask])
    return magnitudes


def optical_flow_magnitude_mean(frames: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Mean sector-pixel optical-flow magnitude per consecutive frame pair
    (low value -> that region barely moved between these two frames,
    consistent with akinesis; shape (M-1,))."""
    return np.array([float(m.mean()) for m in _flow_magnitudes(frames, mask)], dtype=np.float64)


def optical_flow_magnitude_std(frames: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Standard deviation of sector-pixel optical-flow magnitude per
    consecutive frame pair (motion heterogeneity within the region; shape
    (M-1,))."""
    return np.array([float(m.std(ddof=0)) for m in _flow_magnitudes(frames, mask)], dtype=np.float64)


# ---------------------------------------------------------------------------
# Registry: atomic signal name -> function
# ---------------------------------------------------------------------------

AtomicSignalFn = Callable[[np.ndarray, np.ndarray], np.ndarray]

ATOMIC_SIGNALS: Dict[str, AtomicSignalFn] = {
    "roi_mean_intensity": roi_mean_intensity,
    "roi_median_intensity": roi_median_intensity,
    "roi_std_intensity": roi_std_intensity,
    "roi_variance_intensity": roi_variance_intensity,
    "temporal_signal_energy": temporal_signal_energy,
    "temporal_intensity_entropy": temporal_intensity_entropy,
    "gradient_magnitude_mean": gradient_magnitude_mean,
    "edge_density": edge_density,
    "spectral_centroid": spectral_centroid,
    "high_frequency_energy_ratio": high_frequency_energy_ratio,
    "optical_flow_magnitude_mean": optical_flow_magnitude_mean,
    "optical_flow_magnitude_std": optical_flow_magnitude_std,
}

# Named experimental configurations: config name -> list of atomic signal
# names to combine into that configuration's multi-channel temporal
# sequence set (mirrors the frozen pipeline's "multiple channels per video"
# structure, just with a different, experimental channel set per config).
SIGNAL_CONFIGS: Dict[str, Dict[str, AtomicSignalFn]] = {
    "intensity_basic": {
        name: ATOMIC_SIGNALS[name]
        for name in ("roi_mean_intensity", "roi_median_intensity", "roi_std_intensity")
    },
    "intensity_energy_entropy": {
        name: ATOMIC_SIGNALS[name]
        for name in ("roi_mean_intensity", "temporal_signal_energy", "temporal_intensity_entropy")
    },
    "motion_edge": {
        name: ATOMIC_SIGNALS[name] for name in ("gradient_magnitude_mean", "edge_density")
    },
    "frequency": {
        name: ATOMIC_SIGNALS[name] for name in ("spectral_centroid", "high_frequency_energy_ratio")
    },
    "combined_classical": {
        name: ATOMIC_SIGNALS[name] for name in ATOMIC_SIGNALS if not name.startswith("optical_flow")
    },
    "motion_flow": {
        name: ATOMIC_SIGNALS[name] for name in ("optical_flow_magnitude_mean", "optical_flow_magnitude_std")
    },
    "intensity_plus_flow": {
        name: ATOMIC_SIGNALS[name]
        for name in (
            "roi_mean_intensity", "roi_std_intensity",
            "optical_flow_magnitude_mean", "optical_flow_magnitude_std",
        )
    },
}


def compute_temporal_sequences(
    frames: np.ndarray, mask: np.ndarray, signal_config_name: str
) -> Dict[str, np.ndarray]:
    """
    Computes every atomic channel in the named SIGNAL_CONFIGS entry for one
    preprocessed video, returning {channel_name: (M,) array} -- the same
    dict shape frame_features.extract_temporal_feature_sequences produces,
    so callers downstream (temporal_resampling, hvg, him_distance,
    healthy_reference, view_feature_vector) need no changes.
    """
    if signal_config_name not in SIGNAL_CONFIGS:
        raise FeatureExtractionError(
            f"Unknown temporal signal config '{signal_config_name}'; "
            f"expected one of {sorted(SIGNAL_CONFIGS)}"
        )
    channels = SIGNAL_CONFIGS[signal_config_name]
    return {name: fn(frames, mask) for name, fn in channels.items()}


def compute_regional_temporal_sequences(
    frames: np.ndarray, mask: np.ndarray, signal_config_name: str
) -> Dict[str, np.ndarray]:
    """
    Regional variant of compute_temporal_sequences: splits `mask` into the 6
    geometric regions from regional_masks.build_regional_masks (apex/mid/base
    x two angular halves), then computes every atomic channel in the named
    SIGNAL_CONFIGS entry SEPARATELY within each region, instead of averaging
    over the whole sector. Channel names are "{channel}__{region}", e.g.
    "roi_mean_intensity__apex_a" -- 6x as many channels as the whole-sector
    compute_temporal_sequences for the same signal_config_name.

    This targets the dataset's own regional (per-AHA-segment) MI/non-MI
    structure (see regional_masks.py module docstring) instead of averaging
    infarcted and healthy wall regions into one global signal.
    """
    if signal_config_name not in SIGNAL_CONFIGS:
        raise FeatureExtractionError(
            f"Unknown temporal signal config '{signal_config_name}'; "
            f"expected one of {sorted(SIGNAL_CONFIGS)}"
        )
    channels = SIGNAL_CONFIGS[signal_config_name]
    regions = build_regional_masks(mask)

    sequences: Dict[str, np.ndarray] = {}
    for channel_name, fn in channels.items():
        for region_name, region_mask in regions.items():
            sequences[f"{channel_name}__{region_name}"] = fn(frames, region_mask)
    return sequences
