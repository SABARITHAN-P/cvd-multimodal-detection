"""
Preprocessed-Frame Cache (experiment-local, in-memory + on-disk)
=====================================================================
Every temporal-signal config in this experiment needs the SAME preprocessed
(frames, mask) for a given (patient_id, view, video_path) -- only the signal
construction stage downstream differs between configs. Re-running the frozen
src.preprocessing.echo.preprocessing.preprocess_video (video decode + sector
detection) from scratch for every signal config would multiply the
experiment's runtime by the number of configs for no scientific reason.

This module calls preprocess_video (reused unmodified -- this is still
"reload the original video", not a reuse of any cached FEATURE vector) at
most ONCE per (patient_id, view) across the whole experiment run, caching the
(frames, mask) result on disk as .npz under outputs/cache/echo_experiment/
and in memory for the lifetime of one process. No feature vectors, HVGs, or
HIM distances are cached here -- only the preprocessing stage's own output,
which is signal-construction-agnostic.
"""

from pathlib import Path
from typing import Union

import numpy as np

from src.core.exceptions import FeatureExtractionError
from src.preprocessing.echo.preprocessing import preprocess_video
from scripts.echo_temporal_signal_experiment.cycle_preprocessing import preprocess_video_cycle

DEFAULT_CACHE_DIR = "outputs/cache/echo_experiment/preprocessed_frames"
DEFAULT_CYCLE_CACHE_DIR = "outputs/cache/echo_experiment/preprocessed_frames_cycle"


def _cache_path(cache_dir: Union[str, Path], patient_id: str, view: str) -> Path:
    return Path(cache_dir) / f"{patient_id}_{view}.npz"


def get_preprocessed(
    video_path: Union[str, Path],
    *,
    patient_id: str,
    view: str,
    label: str,
    duplicate_group_id: str = None,
    repo_root: Union[str, Path] = ".",
    cache_dir: Union[str, Path] = DEFAULT_CACHE_DIR,
) -> "tuple[np.ndarray, np.ndarray]":
    """
    Returns (frames, mask) for (patient_id, view), from the on-disk cache if
    present, otherwise by calling the frozen preprocess_video on the
    original video file and writing the result to the cache. Raises
    FeatureExtractionError if the video is rejected by preprocessing (never
    silently skips a patient).
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = _cache_path(cache_dir, patient_id, view)

    if cache_file.exists():
        with np.load(cache_file) as data:
            return data["frames"], data["mask"]

    preprocessed = preprocess_video(
        Path(repo_root) / str(video_path),
        patient_id=patient_id,
        view=view,
        label=label,
        duplicate_group_id=duplicate_group_id,
    )
    if preprocessed.qc_status == "rejected" or preprocessed.frames is None or preprocessed.mask is None:
        raise FeatureExtractionError(
            f"Patient '{patient_id}' view '{view}' was rejected by preprocessing: "
            f"{preprocessed.qc_rejection_reason}"
        )

    np.savez_compressed(cache_file, frames=preprocessed.frames, mask=preprocessed.mask)
    return preprocessed.frames, preprocessed.mask


def get_preprocessed_cycle(
    video_path: Union[str, Path],
    *,
    patient_id: str,
    view: str,
    cycle_start: int,
    cycle_end: int,
    repo_root: Union[str, Path] = ".",
    cache_dir: Union[str, Path] = DEFAULT_CYCLE_CACHE_DIR,
) -> "tuple[np.ndarray, np.ndarray]":
    """
    Cycle-restricted counterpart of get_preprocessed: returns (frames, mask)
    sampled only from [cycle_start, cycle_end] (see cycle_preprocessing.py),
    cached separately (distinct cache_dir) from the whole-clip cache so the
    two preprocessing variants never collide or get mixed up.
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = _cache_path(cache_dir, patient_id, view)

    if cache_file.exists():
        with np.load(cache_file) as data:
            return data["frames"], data["mask"]

    frames, mask = preprocess_video_cycle(
        Path(repo_root) / str(video_path), cycle_start=cycle_start, cycle_end=cycle_end,
    )
    np.savez_compressed(cache_file, frames=frames, mask=mask)
    return frames, mask
