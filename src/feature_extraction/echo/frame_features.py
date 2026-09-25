"""
Echo Frame-Level Handcrafted Feature Extraction
==================================================
Computes, per preprocessed Echo frame, the 31 handcrafted channels configured
in configs/features/echo_frame_features.yaml:

    7 first-order statistics (mean, variance, std, skewness, kurtosis,
    energy, entropy)
  + 24 GLCM (Gray-Level Co-occurrence Matrix) texture properties
    (contrast, homogeneity, energy, correlation, dissimilarity, ASM,
    each at 2 distances x 2 angles, kept separate -- never averaged)
  = 31 channels.

The config file has a duplicate-key defect (each of its two top-level blocks
repeats several keys); this module was written after loading it through
src.utils.config_parser.load_yaml_config and inspecting the *effective*
(post-duplicate-resolution) values directly, not by reading the file's
first-listed values. The effective config is: first_order_stats.metrics =
[mean, variance, std, skewness, kurtosis, energy, entropy] (7);
glcm_texture.distances = [1, 2], angles = [0.0, pi/2], properties =
[contrast, homogeneity, energy, correlation, dissimilarity, ASM] (6),
levels = 64 -- giving 7 + 6*2*2 = 31, exactly as locked in prior design
turns. No feature not present in this effective config is invented here.

PROJECT-ADAPTATION BOUNDARY: Chavan et al. establishes numeric sequence ->
HVG -> HIM for a flattened static image; it does not specify, use, or
require first-order/GLCM features at all. This 31-channel handcrafted-
feature stage is this project's own extension (per CLAUDE.md's Echo
methodology and the project's own locked design), producing the temporal
sequences that feed hvg.py's HVG construction -- it is not attributed to
Chavan, Jurman, or Ipsen & Mikhailov anywhere in this module.

This module does NOT perform temporal resampling: for an input video with N
decoded frames, every output channel has shape (N,), not (50,). Resampling
to the locked 50-sample length is a separate, not-yet-implemented module
(temporal_resampling.py). It also does NOT build HVGs or compute HIM/Hamming/
Ipsen-Mikhailov distances (hvg.py / him_distance.py), and does NOT perform
any upstream preprocessing (sector cropping, FOV detection, resizing,
overlay removal, grayscale conversion, normalization, denoising) -- frames
arriving here are assumed already preprocessed.

==============================================================================
INTENSITY-RANGE / BIN-COUNT CONTRACT (RESOLVED, locked in a later turn)
==============================================================================
Two of the 31 channels (first-order "energy" and "entropy") and all 24 GLCM
channels require converting a frame's pixel intensities into a finite number
of discrete bins (a histogram for energy/entropy; a co-occurrence matrix
quantized to `levels` gray levels for GLCM). This requires knowing the
intensity range those values span and how many bins to use.

**This is now a locked project decision** (docs/echo_preprocessing_design.md
Sec. 6 step 5, CONFIRMED; configs/features/echo_frame_features.yaml):
Echo preprocessing normalizes every frame with per-frame/per-video min-max
normalization to a fixed `[0, 1]` output range (never z-score, never an
adaptive per-frame histogram range). The first-order energy/entropy
histogram uses 64 bins over `[0, 1]`
(`first_order_stats.histogram.{bins,intensity_range}`); GLCM quantizes into
its existing `levels: 64` over the same fixed `[0, 1]`
(`glcm_texture.intensity_range`). These are fixed constants, identical
across every frame, video, view, and patient -- never recomputed per sample.

This module's own `intensity_range`/`bins` parameters remain REQUIRED
keyword-only arguments with **no default value in the function signatures**
(preserved exactly as originally implemented, and still exercised that way
by every existing test) -- the resolution above is a config-level/caller-
level decision about *what value callers should pass*, not a change to this
module's own contract of never silently assuming a value internally. A
future caller (e.g. temporal_resampling.py or echo_feature_pipeline.py)
reading configs/features/echo_frame_features.yaml is expected to pass
`intensity_range=(0.0, 1.0)` and the config's own `bins`/`levels` values
explicitly, exactly as this module's tests already do.
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import kurtosis as _scipy_kurtosis
from scipy.stats import skew as _scipy_skew

from src.core.exceptions import FeatureExtractionError

# The exact first-order metric names this module knows how to compute.
# Any config metric outside this set is rejected (Section 11: "unsupported
# feature name"), never silently skipped or substituted.
_SUPPORTED_FIRST_ORDER_METRICS = {
    "mean",
    "variance",
    "std",
    "skewness",
    "kurtosis",
    "energy",
    "entropy",
}

# The exact GLCM property names this module knows how to compute (the
# standard Haralick 1973 texture properties, as also used by the widely
# published skimage.feature.graycoprops formulas -- this project does not
# have scikit-image installed, so these are implemented directly here from
# the same standard, textbook definitions rather than importing it).
_SUPPORTED_GLCM_PROPERTIES = {
    "contrast",
    "homogeneity",
    "energy",
    "correlation",
    "dissimilarity",
    "ASM",
}


# ---------------------------------------------------------------------------
# Frame-contract validation (Section 6, 11)
# ---------------------------------------------------------------------------


def _validate_frame(frame: np.ndarray) -> np.ndarray:
    """Validates the single-frame contract: non-empty, single-channel, finite."""
    arr = np.asarray(frame)
    if arr.ndim != 2:
        raise FeatureExtractionError(
            f"Frame must be single-channel (2D grayscale); got shape {arr.shape} "
            f"(ndim={arr.ndim}). Multi-channel/RGB frames are rejected, not "
            f"silently converted -- grayscale conversion is an upstream "
            f"preprocessing responsibility."
        )
    if arr.size == 0:
        raise FeatureExtractionError("Frame must be non-empty")
    if np.isnan(arr).any():
        raise FeatureExtractionError("Frame contains NaN value(s); rejected.")
    if np.isinf(arr).any():
        raise FeatureExtractionError("Frame contains Inf value(s); rejected.")
    return arr


def _validate_frames(frames: Sequence[np.ndarray]) -> List[np.ndarray]:
    """Validates the whole-video frame-sequence contract: non-empty, consistent shape."""
    if frames is None or len(frames) == 0:
        raise FeatureExtractionError("Frame sequence must be non-empty")
    validated = [_validate_frame(f) for f in frames]
    first_shape = validated[0].shape
    for idx, f in enumerate(validated):
        if f.shape != first_shape:
            raise FeatureExtractionError(
                f"All frames in one video must share the same dimensions; "
                f"frame 0 has shape {first_shape}, frame {idx} has shape {f.shape}."
            )
    return validated


def _validate_intensity_range(intensity_range: Tuple[float, float]) -> Tuple[float, float]:
    lo, hi = intensity_range
    if not (hi > lo):
        raise FeatureExtractionError(
            f"intensity_range must satisfy max > min; got {intensity_range}"
        )
    return float(lo), float(hi)


def _validate_bins(bins: int) -> int:
    if not isinstance(bins, (int, np.integer)) or bins < 1:
        raise FeatureExtractionError(f"bins must be a positive integer; got {bins}")
    return int(bins)


def _validate_mask(mask: Optional[np.ndarray], frame_shape: Tuple[int, ...]) -> Optional[np.ndarray]:
    """
    Validates an optional sector validity mask: True = valid (sector) pixel,
    included in feature computation; False = ignored (outside-sector/
    background) pixel, excluded. `mask=None` means "no masking" -- every
    caller of this helper must preserve the exact existing unmasked
    behavior in that case, never silently falling back to it otherwise.
    """
    if mask is None:
        return None
    arr = np.asarray(mask)
    if arr.shape != frame_shape:
        raise FeatureExtractionError(
            f"mask shape {arr.shape} does not match frame shape {frame_shape}"
        )
    if arr.dtype != np.bool_:
        raise FeatureExtractionError(f"mask must be a boolean array; got dtype {arr.dtype}")
    if not arr.any():
        raise FeatureExtractionError("mask contains no valid (True) pixels; rejected.")
    return arr


@dataclass(frozen=True)
class GlcmConfig:
    """Validated, effective GLCM configuration (Section 5)."""

    distances: Tuple[int, ...]
    angles: Tuple[float, ...]
    properties: Tuple[str, ...]
    levels: int


def _parse_glcm_config(config: Dict[str, Any]) -> GlcmConfig:
    """
    Validates and extracts the effective glcm_texture block from an already-
    loaded config dict (e.g. via src.utils.config_parser.load_yaml_config on
    configs/features/echo_frame_features.yaml). Uses the caller-supplied
    dict as-is -- does not re-read or re-parse the YAML file, so whatever
    duplicate-key resolution Python's own yaml.safe_load already performed
    is what is used here (verified, by direct inspection, to yield distances
    [1,2], angles [0, pi/2], properties [contrast, homogeneity, energy,
    correlation, dissimilarity, ASM], levels=64).
    """
    glcm_cfg = config.get("glcm_texture")
    if not glcm_cfg:
        raise FeatureExtractionError("Config missing 'glcm_texture' block")

    distances = glcm_cfg.get("distances")
    angles = glcm_cfg.get("angles")
    properties = glcm_cfg.get("properties")
    levels = glcm_cfg.get("levels")

    if not distances or any(not isinstance(d, (int, np.integer)) or d < 1 for d in distances):
        raise FeatureExtractionError(f"Invalid GLCM 'distances': {distances}")
    if not angles:
        raise FeatureExtractionError(f"Invalid GLCM 'angles': {angles}")
    if not properties:
        raise FeatureExtractionError(f"Invalid GLCM 'properties': {properties}")
    unsupported = set(properties) - _SUPPORTED_GLCM_PROPERTIES
    if unsupported:
        raise FeatureExtractionError(
            f"Unsupported GLCM propert(y/ies) in config: {sorted(unsupported)}; "
            f"supported: {sorted(_SUPPORTED_GLCM_PROPERTIES)}"
        )
    if not isinstance(levels, (int, np.integer)) or levels < 2:
        raise FeatureExtractionError(f"Invalid GLCM 'levels' (must be int >= 2): {levels}")

    return GlcmConfig(
        distances=tuple(int(d) for d in distances),
        angles=tuple(float(a) for a in angles),
        properties=tuple(properties),
        levels=int(levels),
    )


def _parse_first_order_metrics(config: Dict[str, Any]) -> Tuple[str, ...]:
    fo_cfg = config.get("first_order_stats")
    if not fo_cfg:
        raise FeatureExtractionError("Config missing 'first_order_stats' block")
    metrics = fo_cfg.get("metrics")
    if not metrics:
        raise FeatureExtractionError(f"Invalid first-order 'metrics': {metrics}")
    unsupported = set(metrics) - _SUPPORTED_FIRST_ORDER_METRICS
    if unsupported:
        raise FeatureExtractionError(
            f"Unsupported first-order metric(s) in config: {sorted(unsupported)}; "
            f"supported: {sorted(_SUPPORTED_FIRST_ORDER_METRICS)}"
        )
    return tuple(metrics)


# ---------------------------------------------------------------------------
# First-order statistics (Section 4)
# ---------------------------------------------------------------------------


def _normalized_histogram(
    frame: np.ndarray,
    intensity_range: Tuple[float, float],
    bins: int,
    mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Probability histogram of the frame's pixel intensities over `bins` equal-width
    bins spanning `intensity_range`. Values outside the range are clipped into the
    edge bins (never silently dropped). If `mask` is given, only `frame[mask]`
    (True = valid) pixels contribute; the histogram still sums to 1 over that
    valid-pixel count, not the full frame size."""
    lo, hi = intensity_range
    values = frame[mask] if mask is not None else frame
    clipped = np.clip(values, lo, hi)
    counts, _ = np.histogram(clipped, bins=bins, range=(lo, hi))
    total = counts.sum()
    if total == 0:
        raise FeatureExtractionError("Frame histogram has zero total count; cannot normalize.")
    return counts.astype(np.float64) / float(total)


def compute_first_order_features(
    frame: np.ndarray,
    *,
    metrics: Sequence[str] = tuple(sorted(_SUPPORTED_FIRST_ORDER_METRICS)),
    intensity_range: Tuple[float, float],
    bins: int,
    mask: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """
    Computes the configured first-order statistics for one preprocessed
    frame. `mean`, `variance`, `std`, `skewness`, `kurtosis` are computed
    directly from the raw pixel values (no binning, no range assumption).

    `energy` and `entropy` require a histogram of the frame's pixel
    intensities -- see the module docstring's "INTENSITY-RANGE / BIN-COUNT
    CONTRACT" section: `intensity_range` and `bins` are REQUIRED, with no
    default in this function's own signature, even though the project has
    now locked the value callers should pass (`(0.0, 1.0)`, 64 bins).

        energy  = sum_i p_i^2                      (p_i = normalized histogram bin i)
        entropy = -sum_i p_i * log2(p_i)            (0 * log2(0) := 0, standard convention)

    `mask` (optional): True = valid (sector) pixel, included; False =
    ignored (outside-sector/background) pixel, excluded from every metric
    below, including the histogram. `mask=None` (the default) reproduces
    the exact prior unmasked behavior -- every pixel participates, as
    before. An all-False mask is rejected (FeatureExtractionError), never
    silently treated as "no mask".

    Returns exactly the requested `metrics` (defaults to all 7 supported
    ones); raises for any unsupported metric name.
    """
    arr = _validate_frame(frame)
    mask_arr = _validate_mask(mask, arr.shape)
    unsupported = set(metrics) - _SUPPORTED_FIRST_ORDER_METRICS
    if unsupported:
        raise FeatureExtractionError(f"Unsupported first-order metric(s): {sorted(unsupported)}")

    arr64 = arr.astype(np.float64)
    flat = arr64[mask_arr] if mask_arr is not None else arr64.ravel()
    results: Dict[str, float] = {}

    if "mean" in metrics:
        results["mean"] = float(np.mean(flat))
    if "variance" in metrics:
        results["variance"] = float(np.var(flat, ddof=0))
    if "std" in metrics:
        results["std"] = float(np.std(flat, ddof=0))
    if "skewness" in metrics:
        results["skewness"] = float(_scipy_skew(flat))
    if "kurtosis" in metrics:
        results["kurtosis"] = float(_scipy_kurtosis(flat))

    if "energy" in metrics or "entropy" in metrics:
        _validate_intensity_range(intensity_range)
        _validate_bins(bins)
        p = _normalized_histogram(arr, intensity_range, bins, mask=mask_arr)
        if "energy" in metrics:
            results["energy"] = float(np.sum(p ** 2))
        if "entropy" in metrics:
            nonzero = p[p > 0]
            results["entropy"] = float(-np.sum(nonzero * np.log2(nonzero)))

    return results


# ---------------------------------------------------------------------------
# GLCM texture (Section 5, 7)
# ---------------------------------------------------------------------------

# skimage-convention offsets: angle measured counter-clockwise from the
# positive x (column) axis; row index increases downward, so a positive
# angle moves toward decreasing row. 0 rad -> (dy=0, dx=+distance);
# pi/2 rad -> (dy=-distance, dx=0).
def _offset_for_angle(distance: int, angle_rad: float) -> Tuple[int, int]:
    dx = int(round(distance * np.cos(angle_rad)))
    dy = int(round(-distance * np.sin(angle_rad)))
    return dy, dx


def _quantize(frame: np.ndarray, levels: int, intensity_range: Tuple[float, float]) -> np.ndarray:
    """Linearly maps intensity_range into {0, ..., levels-1} integer gray levels."""
    lo, hi = intensity_range
    scaled = (frame.astype(np.float64) - lo) / (hi - lo) * levels
    quantized = np.floor(scaled).astype(np.int64)
    return np.clip(quantized, 0, levels - 1)


def _co_occurrence_matrix(
    quantized: np.ndarray, dy: int, dx: int, levels: int, mask: Optional[np.ndarray] = None
) -> np.ndarray:
    """
    Symmetric, normalized gray-level co-occurrence matrix for one
    (distance, angle) offset -- the standard construction (each ordered
    pixel pair counted, then symmetrized by adding the transpose, then
    normalized to sum to 1), matching the widely published GLCM convention.

    `mask` (optional): True = valid (sector) pixel. A pixel PAIR is counted
    only if BOTH its source and destination pixel are valid -- sector/
    background, background/sector, and background/background pairs are all
    excluded. No padding or erosion is applied around the mask: a valid
    pixel whose offset neighbor falls outside the mask simply contributes
    no pair for that offset, exactly as it would if that neighbor fell
    outside the frame entirely.
    """
    h, w = quantized.shape
    row_src = slice(max(0, -dy), h - max(0, dy))
    row_dst = slice(max(0, dy), h - max(0, -dy))
    col_src = slice(max(0, -dx), w - max(0, dx))
    col_dst = slice(max(0, dx), w - max(0, -dx))

    src_vals = quantized[row_src, col_src].ravel()
    dst_vals = quantized[row_dst, col_dst].ravel()

    if src_vals.size == 0:
        raise FeatureExtractionError(
            f"GLCM offset (dy={dy}, dx={dx}) is larger than the frame; no valid pixel pairs."
        )

    if mask is not None:
        pair_valid = mask[row_src, col_src].ravel() & mask[row_dst, col_dst].ravel()
        src_vals = src_vals[pair_valid]
        dst_vals = dst_vals[pair_valid]
        if src_vals.size == 0:
            raise FeatureExtractionError(
                f"GLCM offset (dy={dy}, dx={dx}) has zero valid sector-to-sector "
                f"pixel pairs under the supplied mask; rejected."
            )

    P = np.zeros((levels, levels), dtype=np.float64)
    np.add.at(P, (src_vals, dst_vals), 1.0)
    P = P + P.T  # symmetric convention
    total = P.sum()
    if total == 0:
        raise FeatureExtractionError("GLCM co-occurrence matrix is empty (zero total count).")
    return P / total


def _glcm_properties(P: np.ndarray, properties: Sequence[str]) -> Dict[str, float]:
    """Standard Haralick (1973) GLCM property formulas, computed from a
    normalized co-occurrence matrix P."""
    levels = P.shape[0]
    idx = np.arange(levels, dtype=np.float64)
    i_idx, j_idx = np.meshgrid(idx, idx, indexing="ij")

    results: Dict[str, float] = {}
    if "contrast" in properties:
        results["contrast"] = float(np.sum(P * (i_idx - j_idx) ** 2))
    if "dissimilarity" in properties:
        results["dissimilarity"] = float(np.sum(P * np.abs(i_idx - j_idx)))
    if "homogeneity" in properties:
        results["homogeneity"] = float(np.sum(P / (1.0 + (i_idx - j_idx) ** 2)))
    if "ASM" in properties or "energy" in properties:
        asm = float(np.sum(P ** 2))
        if "ASM" in properties:
            results["ASM"] = asm
        if "energy" in properties:
            results["energy"] = float(np.sqrt(asm))
    if "correlation" in properties:
        p_i = P.sum(axis=1)
        p_j = P.sum(axis=0)
        mu_i = float(np.sum(idx * p_i))
        mu_j = float(np.sum(idx * p_j))
        sigma_i = float(np.sqrt(np.sum(((idx - mu_i) ** 2) * p_i)))
        sigma_j = float(np.sqrt(np.sum(((idx - mu_j) ** 2) * p_j)))
        if sigma_i == 0.0 or sigma_j == 0.0:
            results["correlation"] = 1.0  # standard convention for a constant image
        else:
            results["correlation"] = float(
                np.sum(P * (i_idx - mu_i) * (j_idx - mu_j)) / (sigma_i * sigma_j)
            )
    return results


def _angle_suffix(angle_rad: float) -> str:
    degrees = int(round(np.degrees(angle_rad)))
    return f"a{degrees}"


def compute_glcm_features(
    frame: np.ndarray,
    config: Dict[str, Any],
    *,
    intensity_range: Tuple[float, float],
    mask: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """
    Computes the configured GLCM texture properties for one preprocessed
    frame, at every configured (distance, angle) combination, kept separate
    (never averaged) -- e.g. "glcm_contrast_d1_a0", "glcm_contrast_d1_a90",
    "glcm_contrast_d2_a0", "glcm_contrast_d2_a90".

    Quantizing the frame into `config['levels']` gray levels requires
    `intensity_range` -- see the module docstring's "INTENSITY-RANGE /
    BIN-COUNT CONTRACT" section: REQUIRED, no default in this function's own
    signature, even though the project has now locked the value callers
    should pass (`(0.0, 1.0)`, matching `glcm_texture.intensity_range`).

    `mask` (optional): True = valid (sector) pixel. See
    `_co_occurrence_matrix` -- a pixel pair is counted only when both its
    source and destination pixel are valid. `mask=None` (the default)
    reproduces the exact prior unmasked behavior.
    """
    arr = _validate_frame(frame)
    _validate_intensity_range(intensity_range)
    mask_arr = _validate_mask(mask, arr.shape)
    glcm_cfg = _parse_glcm_config(config)

    results: Dict[str, float] = {}
    for distance in glcm_cfg.distances:
        for angle in glcm_cfg.angles:
            quantized = _quantize(arr, glcm_cfg.levels, intensity_range)
            dy, dx = _offset_for_angle(distance, angle)
            P = _co_occurrence_matrix(quantized, dy, dx, glcm_cfg.levels, mask=mask_arr)
            props = _glcm_properties(P, glcm_cfg.properties)
            suffix = f"d{distance}_{_angle_suffix(angle)}"
            for prop_name, value in props.items():
                results[f"glcm_{prop_name}_{suffix}"] = value

    return results


# ---------------------------------------------------------------------------
# Temporal sequence extraction (Section 3, 9)
# ---------------------------------------------------------------------------


def extract_temporal_feature_sequences(
    frames: Sequence[np.ndarray],
    config: Dict[str, Any],
    *,
    intensity_range: Tuple[float, float],
    bins: int,
    mask: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    """
    Applies compute_first_order_features and compute_glcm_features to every
    frame, in order, assembling one float array per channel of shape (N,),
    where N is the input video's own decoded frame count -- NOT resampled
    to any fixed length (that is temporal_resampling.py's job, not
    implemented here). Frame order is preserved exactly as given; frames
    are never shuffled, aggregated over time, or reduced.

    `intensity_range` and `bins` are REQUIRED (no default in this function's
    own signature) for the same reason given in
    compute_first_order_features/compute_glcm_features -- the project has
    now locked the value callers should pass (`(0.0, 1.0)`, 64 bins), but
    this function still never assumes it internally.

    `mask` (optional): a single 2D boolean array (True = valid sector
    pixel), applied identically to every frame in `frames`. One constant
    mask per video, not a per-frame list -- the sector geometry is computed
    once per video and reused across its sampled frames (established Echo
    design), so a single shared mask is the correct granularity here.
    `mask=None` (the default) reproduces the exact prior unmasked behavior.

    Deterministic: identical (frames, config, intensity_range, bins, mask)
    always produce identical output.
    """
    validated_frames = _validate_frames(frames)
    mask_arr = _validate_mask(mask, validated_frames[0].shape)
    metrics = _parse_first_order_metrics(config)
    glcm_cfg = _parse_glcm_config(config)  # validates config even if GLCM channels aren't the bottleneck

    n_frames = len(validated_frames)
    expected_channels = list(metrics)
    for distance in glcm_cfg.distances:
        for angle in glcm_cfg.angles:
            suffix = f"d{distance}_{_angle_suffix(angle)}"
            for prop_name in glcm_cfg.properties:
                expected_channels.append(f"glcm_{prop_name}_{suffix}")

    per_frame_values: Dict[str, List[float]] = {name: [] for name in expected_channels}

    for frame in validated_frames:
        fo = compute_first_order_features(
            frame, metrics=metrics, intensity_range=intensity_range, bins=bins, mask=mask_arr
        )
        glcm = compute_glcm_features(frame, config, intensity_range=intensity_range, mask=mask_arr)
        for name in metrics:
            per_frame_values[name].append(fo[name])
        for name, value in glcm.items():
            per_frame_values[name].append(value)

    sequences = {name: np.asarray(values, dtype=np.float64) for name, values in per_frame_values.items()}
    for name, seq in sequences.items():
        if seq.shape != (n_frames,):
            raise FeatureExtractionError(
                f"Internal error: channel '{name}' has shape {seq.shape}, expected ({n_frames},)"
            )
    return sequences
