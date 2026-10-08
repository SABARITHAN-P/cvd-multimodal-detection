"""
AIIMS Echo DICOM -> VideoData adapter.

The frozen Echo preprocessing (src/preprocessing/echo/preprocessing.py) only knows how
to load HMC-QU .avi files via OpenCV's VideoCapture (src/preprocessing/echo/
video_reader.py). AIIMS Echo is multi-frame DICOM (different container, different pixel
encoding: MONOCHROME2 or YBR_FULL_422 vs. AVI's BGR), so a new, DICOM-specific loader is
needed. This module supplies ONLY that loading step -- it builds the exact same
VideoData dataclass video_reader.read_video returns (frames_bgr, fps, width, height,
file_md5), so every downstream frozen step (detect_sector_geometry, sector_mask,
normalize_sector_only, resize_and_pad, extract_video_temporal_features) is reused
completely unmodified on the result. This mirrors this project's established
single-variable-swap convention (e.g. echo_him_lookup swapping the post-HVG step).
"""
import hashlib
from pathlib import Path
from typing import List, Union

import cv2
import numpy as np
import pydicom

from src.core.exceptions import ProcessingError
from src.preprocessing.echo.video_reader import VideoData, file_md5

DEFAULT_FPS = 30.0  # AIIMS DICOM headers in this dataset do not reliably carry a frame-rate tag


def _frame_to_bgr(frame: np.ndarray, photometric: str) -> np.ndarray:
    if frame.ndim == 2:
        return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    if photometric == "YBR_FULL_422" or photometric == "YBR_FULL":
        return cv2.cvtColor(frame, cv2.COLOR_YCrCb2BGR)
    if photometric == "RGB":
        return cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    # Fall back: assume already BGR-like 3-channel data
    return frame


def read_dicom_cine(path: Union[str, Path]) -> VideoData:
    """Decodes one multi-frame AIIMS Echo DICOM into the same VideoData shape
    video_reader.read_video produces for an AVI. Raises ProcessingError (not a bare
    exception) for anything unreadable or single-frame, matching read_video's contract."""
    path = Path(path)
    if not path.is_file():
        raise ProcessingError(f"Echo DICOM not found: {path}")

    try:
        ds = pydicom.dcmread(str(path), force=True)
        pixel_array = ds.pixel_array
    except Exception as exc:
        raise ProcessingError(f"Echo DICOM could not be read: {path} ({exc})")

    n_frames = int(getattr(ds, "NumberOfFrames", 1))
    if n_frames <= 1 or pixel_array.ndim < 3:
        raise ProcessingError(f"Echo DICOM is not a multi-frame cine: {path}")

    photometric = str(getattr(ds, "PhotometricInterpretation", ""))
    frames_bgr: List[np.ndarray] = []
    for i in range(pixel_array.shape[0]):
        frames_bgr.append(_frame_to_bgr(pixel_array[i], photometric))

    height, width = frames_bgr[0].shape[:2]
    fps = float(getattr(ds, "CineRate", 0.0)) or float(getattr(ds, "RecommendedDisplayFrameRate", 0.0)) or DEFAULT_FPS

    return VideoData(frames_bgr=frames_bgr, fps=fps, width=width, height=height, file_md5=file_md5(path))
