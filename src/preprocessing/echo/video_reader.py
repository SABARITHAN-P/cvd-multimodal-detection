"""
Echo video reader.

Decodes one HMC-QU .avi video with OpenCV and reports native properties.
Frames are returned exactly as decoded (3-channel BGR uint8); no resizing,
cropping, grayscale conversion, FPS resampling or frame dropping happens here
(docs/echo_preprocessing_design.md Sec. 4).
"""

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import List, Union

import cv2
import numpy as np

from src.core.exceptions import ProcessingError


@dataclass(frozen=True)
class VideoData:
    frames_bgr: List[np.ndarray]
    fps: float
    width: int
    height: int
    file_md5: str

    @property
    def frame_count(self) -> int:
        return len(self.frames_bgr)


def file_md5(path: Union[str, Path], chunk_size: int = 1 << 20) -> str:
    digest = hashlib.md5()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_video(path: Union[str, Path]) -> VideoData:
    """Decodes every frame of `path`. Raises ProcessingError for an unreadable
    video or one that decodes to zero frames (technical failures)."""
    path = Path(path)
    if not path.is_file():
        raise ProcessingError(f"Echo video not found: {path}")

    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        capture.release()
        raise ProcessingError(f"Echo video could not be opened: {path}")

    fps = float(capture.get(cv2.CAP_PROP_FPS))
    frames: List[np.ndarray] = []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(frame)
    capture.release()

    if not frames:
        raise ProcessingError(f"Echo video decoded to zero frames: {path}")

    height, width = frames[0].shape[:2]
    return VideoData(frames_bgr=frames, fps=fps, width=width, height=height, file_md5=file_md5(path))
