"""
Deterministic Echo frame sampling (frozen methodology).

    F = native decoded frame count
    M = min(max_frames, F)
    indices = round(linspace(0, F - 1, M))

Endpoint-inclusive (first and last native frames are included when M > 1),
label-independent, and identical for A4C and A2C. Because M <= F the spacing
is at least one frame, so indices are always distinct: videos shorter than
`max_frames` keep all their native frames without duplication.
"""

from typing import List

import numpy as np

from src.core.exceptions import ProcessingError

DEFAULT_MAX_FRAMES = 24


def sample_frame_indices(native_frame_count: int, max_frames: int = DEFAULT_MAX_FRAMES) -> List[int]:
    if native_frame_count < 1:
        raise ProcessingError(f"Cannot sample from a video with {native_frame_count} frames")
    if max_frames < 1:
        raise ProcessingError(f"max_frames must be >= 1; got {max_frames}")

    m = min(max_frames, native_frame_count)
    if m == 1:
        return [0]
    indices = np.round(np.linspace(0, native_frame_count - 1, m)).astype(int).tolist()
    if len(set(indices)) != len(indices):
        raise ProcessingError(f"Internal error: duplicate sampled indices {indices}")
    return indices
