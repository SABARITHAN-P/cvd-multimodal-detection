"""
Temporal Resampling: Variable-Length Feature Sequence -> Fixed 50-Sample Sequence
===================================================================================
Converts one Echo temporal feature sequence (one first-order or GLCM channel's
per-frame values across a video, produced by
frame_features.extract_temporal_feature_sequences() at whatever length equals
that video's frame count) into exactly SEQUENCE_LENGTH=50 values, matching the
fixed length required by hvg.build_hvg() (src/feature_extraction/echo/hvg.py).

METHODOLOGY (locked, approved in a later turn):
    - Interpolation: linear.
    - Domain: original samples are placed at uniformly spaced normalized
      positions in [0, 1] (index i of n samples -> i / (n - 1)); the 50
      output samples are placed at 50 uniformly spaced positions across the
      same [0, 1] domain (via numpy.linspace); output values are obtained by
      linearly interpolating the original samples onto those 50 positions.
    - Endpoints are preserved exactly: the first output value equals the
      first input value, and the last output value equals the last input
      value. Both domains sharing the same [0, 1] endpoints makes this hold
      under exact arithmetic; the implementation additionally pins both
      endpoints explicitly after interpolation so the guarantee holds under
      floating-point arithmetic too, not just approximately.
    - Each temporal feature channel is resampled independently; this module
      operates on one 1D sequence at a time, so no combination of feature
      channels or of A4C/A2C views occurs here or is implied.

This module does not resample video frames, choose a frame-sampling count,
compute handcrafted features, or build HVGs -- those remain the separate,
already-implemented (frame_features.py, hvg.py) or not-yet-implemented
(video frame sampling) responsibilities.
"""

from typing import Sequence, Union

import numpy as np

from src.core.exceptions import FeatureExtractionError

SEQUENCE_LENGTH = 50


def resample_to_fixed_length(sequence: Union[Sequence[float], np.ndarray]) -> np.ndarray:
    """
    Resamples one variable-length 1D numeric sequence to exactly
    SEQUENCE_LENGTH=50 values via linear interpolation over normalized
    temporal position [0, 1] (see module docstring for the locked
    methodology).

    Input-length handling:
        n == 0: raises FeatureExtractionError (no silent fallback).
        n == 1: the single value is repeated 50 times (a constant sequence
            has no interval to interpolate over, so this is the only
            length-preserving-of-value, endpoint-consistent behavior).
        n == 50: returns an equivalent float64 copy; no interpolation is
            needed since input and output positions already coincide.
        1 < n < 50: linear upsampling to 50 values.
        n > 50: linear downsampling to 50 values.

    Rejects (raises FeatureExtractionError, never silently coerces):
        - non-1D input
        - non-numeric input
        - empty input (n == 0)
        - any NaN or Inf value in the input

    Returns a float64 numpy array of shape (50,) containing only finite
    values. Does not mutate the input. Deterministic: identical input
    always produces identical output.
    """
    try:
        arr = np.asarray(sequence, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise FeatureExtractionError(
            f"Temporal sequence must be numeric; could not convert input to float64: {exc}"
        ) from exc

    if arr.ndim != 1:
        raise FeatureExtractionError(f"Temporal sequence must be 1-dimensional; got shape {arr.shape}")

    n = arr.shape[0]
    if n == 0:
        raise FeatureExtractionError("Temporal sequence must contain at least one value; got empty input")
    if np.isnan(arr).any():
        raise FeatureExtractionError("Temporal sequence contains NaN value(s); rejected.")
    if np.isinf(arr).any():
        raise FeatureExtractionError("Temporal sequence contains Inf value(s); rejected.")

    if n == 1:
        result = np.full(SEQUENCE_LENGTH, arr[0], dtype=np.float64)
    elif n == SEQUENCE_LENGTH:
        result = arr.copy()
    else:
        original_positions = np.linspace(0.0, 1.0, num=n, dtype=np.float64)
        target_positions = np.linspace(0.0, 1.0, num=SEQUENCE_LENGTH, dtype=np.float64)
        result = np.interp(target_positions, original_positions, arr)

    result[0] = arr[0]
    result[-1] = arr[-1]
    return result
