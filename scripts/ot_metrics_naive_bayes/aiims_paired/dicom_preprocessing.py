"""
AIIMS DICOM counterpart of src.preprocessing.echo.preprocessing.preprocess_video.

Literal copy of preprocess_video's body with exactly one change: video loading calls
dicom_video_reader.read_dicom_cine instead of video_reader.read_video. Every other step
(sector detection, sector-only normalization, resize+pad) is the same frozen function,
called the same way, on whatever VideoData it's given -- so this is a controlled,
single-variable swap, not a reimplementation of the methodology. Necessary because
preprocess_video hardcodes the AVI loader internally rather than accepting a VideoData
it already has.
"""
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np

from src.core.exceptions import ProcessingError
from src.preprocessing.echo.frame_sampler import DEFAULT_MAX_FRAMES, sample_frame_indices
from src.preprocessing.echo.preprocessing import (
    OUTPUT_SIZE,
    PreprocessedEchoVideo,
    mask_bounding_box,
    normalize_sector_only,
    resize_and_pad,
    to_grayscale,
)
from src.preprocessing.echo.sector import detect_sector_geometry, sector_mask

from scripts.ot_metrics_naive_bayes.aiims_paired.dicom_video_reader import read_dicom_cine


def preprocess_dicom_video(
    dicom_path: Union[str, Path], *, patient_id: str, view: str,
    max_frames: int = DEFAULT_MAX_FRAMES, output_size: int = OUTPUT_SIZE,
) -> PreprocessedEchoVideo:
    metadata: Dict[str, Any] = {
        "patient_id": patient_id, "view": view, "source_video_path": str(dicom_path),
        "preprocessing_version": "aiims_dicom_v1",
    }
    try:
        video = read_dicom_cine(dicom_path)
        metadata.update(
            source_video_hash=video.file_md5, native_frame_count=video.frame_count,
            fps=video.fps, native_width=video.width, native_height=video.height,
        )
        indices = sample_frame_indices(video.frame_count, max_frames)
        metadata["sampled_frame_indices"] = indices

        detection_index = video.frame_count // 2
        detection_bgr = video.frames_bgr[detection_index]
        geometry = detect_sector_geometry(to_grayscale(detection_bgr))
        mask_native = sector_mask(video.height, video.width, geometry)
        y0, y1, x0, x1 = mask_bounding_box(mask_native)
        mask_crop = mask_native[y0:y1 + 1, x0:x1 + 1]

        frames_out: List[np.ndarray] = []
        mask_out: Optional[np.ndarray] = None
        for idx in indices:
            gray_crop = to_grayscale(video.frames_bgr[idx])[y0:y1 + 1, x0:x1 + 1]
            normalized, _is_constant = normalize_sector_only(gray_crop, mask_crop)
            frame_out, mask_out = resize_and_pad(normalized, mask_crop, output_size)
            frames_out.append(frame_out)

        frames = np.stack(frames_out, axis=0)
        if frames.shape != (len(indices), output_size, output_size) or mask_out is None:
            raise ProcessingError(f"Invalid output dimensions: {frames.shape}")
        if not mask_out.any():
            raise ProcessingError("Resized sector mask contains no valid pixels")
        if not np.isfinite(frames).all():
            raise ProcessingError("Preprocessed frames contain NaN/Inf")

        metadata.update(qc_status="pass")
        return PreprocessedEchoVideo(frames=frames, mask=mask_out, metadata=metadata, qc_status="pass")
    except ProcessingError as exc:
        metadata.update(qc_status="rejected", qc_rejection_reason=str(exc))
        return PreprocessedEchoVideo(frames=None, mask=None, metadata=metadata, qc_status="rejected", qc_rejection_reason=str(exc))
