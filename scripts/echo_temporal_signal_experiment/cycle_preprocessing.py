"""
Cardiac-Cycle-Restricted Preprocessing (experiment-local, reuses frozen primitives)
========================================================================================
MOTIVATION: the HMC-QU manifest gives each video's own annotated single-cardiac-cycle
frame range (`a4c_cycle_start`/`a4c_cycle_end`, `a2c_cycle_start`/`a2c_cycle_end`,
1-indexed, inclusive) -- and for most patients `cycle_end < decoded_frames`, i.e. the
decoded clip contains extra frames beyond the one annotated cycle. The frozen
preprocessing pipeline's frame_sampler.sample_frame_indices samples 24 frames uniformly
across the ENTIRE decoded clip (0..F-1), not just the annotated cycle -- so two patients
with different total clip lengths relative to their cycle length end up with their 24
sampled frames representing different, cross-patient-inconsistent fractions of an actual
heartbeat. This experiment hypothesizes that restricting sampling to each patient's own
annotated cycle window gives a cross-patient temporally-ALIGNED signal (frame index i
means roughly the same cardiac phase for every patient), which the whole-clip sampling
cannot guarantee.

This module reuses the frozen preprocessing.py's own primitive functions UNCHANGED
(to_grayscale, mask_bounding_box, normalize_sector_only, resize_and_pad) and sector.py's
detect_sector_geometry/sector_mask UNCHANGED -- it only replaces frame_sampler's
whole-clip index selection with a cycle-restricted one, reusing every other step of the
frozen pipeline exactly. preprocess_video itself is not called and not modified.
"""

from pathlib import Path
from typing import Tuple, Union

import numpy as np

from src.core.exceptions import ProcessingError
from src.preprocessing.echo.frame_sampler import DEFAULT_MAX_FRAMES, sample_frame_indices
from src.preprocessing.echo.preprocessing import (
    OUTPUT_SIZE,
    mask_bounding_box,
    normalize_sector_only,
    resize_and_pad,
    to_grayscale,
)
from src.preprocessing.echo.sector import detect_sector_geometry, sector_mask
from src.preprocessing.echo.video_reader import read_video


def preprocess_video_cycle(
    video_path: Union[str, Path],
    *,
    cycle_start: int,
    cycle_end: int,
    max_frames: int = DEFAULT_MAX_FRAMES,
    output_size: int = OUTPUT_SIZE,
) -> "Tuple[np.ndarray, np.ndarray]":
    """
    Same preprocessing stages as the frozen preprocess_video (sector detection
    on the window's middle frame -> sector-only min-max normalize -> crop ->
    aspect-preserving resize+pad to output_size x output_size), but sampling
    `max_frames` frames uniformly from ONLY the native frame range
    [cycle_start-1, cycle_end-1] (0-indexed, inclusive; manifest values are
    1-indexed) instead of the whole decoded clip.

    Returns (frames (M, output_size, output_size) float64 in [0,1],
    mask (output_size, output_size) bool). Raises ProcessingError for an
    invalid/out-of-range cycle window or any technical preprocessing failure
    -- never silently falls back to the whole-clip range.
    """
    cycle_start = int(cycle_start)
    cycle_end = int(cycle_end)
    if cycle_start < 1 or cycle_end < cycle_start:
        raise ProcessingError(f"Invalid cycle window: cycle_start={cycle_start}, cycle_end={cycle_end}")

    video = read_video(video_path)
    native_start, native_end = cycle_start - 1, cycle_end - 1
    if native_end >= video.frame_count:
        raise ProcessingError(
            f"Cycle window [{cycle_start}, {cycle_end}] exceeds decoded frame count "
            f"{video.frame_count} for {video_path}"
        )
    cycle_length = native_end - native_start + 1
    cycle_relative_indices = sample_frame_indices(cycle_length, max_frames)
    indices = [native_start + i for i in cycle_relative_indices]

    detection_index = indices[len(indices) // 2]
    detection_bgr = video.frames_bgr[detection_index]
    geometry = detect_sector_geometry(to_grayscale(detection_bgr))
    mask_native = sector_mask(video.height, video.width, geometry)
    y0, y1, x0, x1 = mask_bounding_box(mask_native)
    mask_crop = mask_native[y0:y1 + 1, x0:x1 + 1]

    frames_out = []
    mask_out = None
    for idx in indices:
        gray_crop = to_grayscale(video.frames_bgr[idx])[y0:y1 + 1, x0:x1 + 1]
        normalized, _is_constant = normalize_sector_only(gray_crop, mask_crop)
        frame_out, mask_out = resize_and_pad(normalized, mask_crop, output_size)
        frames_out.append(frame_out)

    frames = np.stack(frames_out, axis=0)
    if not np.isfinite(frames).all():
        raise ProcessingError("Cycle-restricted preprocessed frames contain NaN/Inf")
    if mask_out is None or not mask_out.any():
        raise ProcessingError("Cycle-restricted sector mask contains no valid pixels")
    return frames, mask_out
