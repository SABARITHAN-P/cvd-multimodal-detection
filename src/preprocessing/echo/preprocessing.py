"""
Production Echo video preprocessing (frozen methodology).

    raw video
    -> endpoint-inclusive uniform frame sampling   (frame_sampler.py, M = min(24, F))
    -> automatic sector detection on the middle native frame (sector.py, Strategy-D)
    -> boolean sector mask (True = valid sector pixel), constant for the video
    -> tight bounding box of the sector; frame and mask cropped identically
    -> grayscale
    -> sector-only [0, 1] min-max normalization (per sampled frame)
    -> outside-sector pixels set to 0
    -> aspect-preserving resize (frame: INTER_AREA, mask: nearest-neighbour)
    -> zero padding, centred, to 192 x 192
    -> (frames (M,192,192) float64 in [0,1], mask (192,192) bool)

The mask is passed to the frozen mask-aware feature extractor
(`extract_video_temporal_features`), never `mask=None`, so first-order
statistics, the histogram and GLCM pairs use only valid sector pixels.

Everything here is deterministic and label-independent. `label` is opaque
pass-through metadata; nothing in this module reads it. Overlay handling is
sector isolation only: no fixed rectangular overlay masks, no boundary
erosion. Patient-identifying text is never read or stored.

Constant-intensity sector (max == min over the valid pixels of a frame): the
normalized valid pixels are set to 0.0 (no NaN/Inf) and the video is flagged
CONSTANT_SECTOR_FRAME; it is not rejected.

Technical failures (unreadable/zero-frame video, no valid sector, invalid
output, NaN/Inf) yield qc_status "rejected" with the reason recorded; unusual
but valid videos are kept and flagged.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np

from src.core.exceptions import FeatureExtractionError, ProcessingError
from src.feature_extraction.echo.frame_features import extract_temporal_feature_sequences
from src.preprocessing.echo.frame_sampler import DEFAULT_MAX_FRAMES, sample_frame_indices
from src.preprocessing.echo.sector import APEX_Y_GRID, detect_sector_geometry, sector_mask
from src.preprocessing.echo.video_reader import read_video

PREPROCESSING_VERSION = "echo_preprocess_v1"
NORMALIZATION_METHOD = "sector_only_minmax_per_frame_to_[0,1]"
OUTPUT_SIZE = 192

STANDARD_RESOLUTIONS = {(636, 422), (636, 434)}
STANDARD_FPS = 30.0
TOP_BAND_FRACTION = 0.08
TOP_BANNER_MEAN_THRESHOLD = 50.0          # descriptive flag only
FALSE_COLOUR_SPREAD = 15                  # max-min across B,G,R
FALSE_COLOUR_SECTOR_FRACTION = 0.25       # descriptive flag only
SMALL_SECTOR_AREA_FRACTION = 0.20         # descriptive flag only


@dataclass
class PreprocessedEchoVideo:
    frames: Optional[np.ndarray]          # (M, 192, 192) float64 in [0, 1]; None if rejected
    mask: Optional[np.ndarray]            # (192, 192) bool, True = valid sector pixel; None if rejected
    metadata: Dict[str, Any]
    qc_flags: List[str] = field(default_factory=list)
    qc_status: str = "pass"               # "pass" | "flagged" | "rejected"
    qc_rejection_reason: Optional[str] = None


def to_grayscale(frame: np.ndarray) -> np.ndarray:
    """2D float64 grayscale. Colour (incl. false-colour B-mode) is converted with
    standard luminance weights; 2D input is passed through."""
    if frame.ndim == 2:
        return frame.astype(np.float64)
    if frame.ndim == 3 and frame.shape[2] == 3:
        return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float64)
    raise ProcessingError(f"Unsupported frame shape for grayscale conversion: {frame.shape}")


def mask_bounding_box(mask: np.ndarray) -> Tuple[int, int, int, int]:
    """Tight inclusive bounding box (y0, y1, x0, x1) of the True pixels."""
    ys, xs = np.where(mask)
    if ys.size == 0:
        raise ProcessingError("Sector mask contains no valid pixels")
    return int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())


def normalize_sector_only(gray_crop: np.ndarray, mask_crop: np.ndarray) -> Tuple[np.ndarray, bool]:
    """Min-max normalize using ONLY valid sector pixels (never the rectangular
    background). Outside-sector pixels are set to 0. Returns (array in [0,1],
    constant_flag); if the valid pixels are constant, they are set to 0.0."""
    valid = gray_crop[mask_crop]
    min_val, max_val = float(valid.min()), float(valid.max())
    out = np.zeros(gray_crop.shape, dtype=np.float64)
    if max_val > min_val:
        out[mask_crop] = (valid - min_val) / (max_val - min_val)
        return out, False
    return out, True


def resize_and_pad(
    frame_crop: np.ndarray, mask_crop: np.ndarray, size: int = OUTPUT_SIZE
) -> Tuple[np.ndarray, np.ndarray]:
    """Aspect-preserving resize (frame: INTER_AREA, mask: INTER_NEAREST, kept
    boolean) then centred zero padding to exactly size x size. Pixels outside
    the resized mask are 0."""
    h, w = frame_crop.shape
    scale = size / max(h, w)
    new_h = min(size, max(1, int(round(h * scale))))
    new_w = min(size, max(1, int(round(w * scale))))

    resized = cv2.resize(frame_crop.astype(np.float32), (new_w, new_h), interpolation=cv2.INTER_AREA)
    mask_resized = cv2.resize(mask_crop.astype(np.uint8), (new_w, new_h), interpolation=cv2.INTER_NEAREST).astype(bool)

    top = (size - new_h) // 2
    left = (size - new_w) // 2
    frame_out = np.zeros((size, size), dtype=np.float64)
    mask_out = np.zeros((size, size), dtype=bool)
    frame_out[top:top + new_h, left:left + new_w] = resized
    mask_out[top:top + new_h, left:left + new_w] = mask_resized
    frame_out[~mask_out] = 0.0
    frame_out = np.clip(frame_out, 0.0, 1.0)
    return frame_out, mask_out


def _qc_flags_for(video, geometry, sector_fraction, detection_frame_bgr, mask_native, constant_frames, max_frames):
    flags: List[str] = []
    if video.frame_count < max_frames:
        flags.append("SHORT_VIDEO")
    if (video.width, video.height) not in STANDARD_RESOLUTIONS:
        flags.append("NONSTANDARD_RESOLUTION")
    if abs(video.fps - STANDARD_FPS) > 0.5:
        flags.append("NONSTANDARD_FPS")
    if sector_fraction < SMALL_SECTOR_AREA_FRACTION:
        flags.append("SMALL_SECTOR")
    if geometry.apex_y >= APEX_Y_GRID[-1] - 1e-9:
        flags.append("SECTOR_GEOMETRY_AT_SEARCH_BOUNDARY")
    if constant_frames:
        flags.append("CONSTANT_SECTOR_FRAME")

    if detection_frame_bgr.ndim == 3:
        spread = detection_frame_bgr.max(axis=2).astype(np.int16) - detection_frame_bgr.min(axis=2).astype(np.int16)
        if float((spread[mask_native] > FALSE_COLOUR_SPREAD).mean()) > FALSE_COLOUR_SECTOR_FRACTION:
            flags.append("FALSE_COLOUR")
    gray = to_grayscale(detection_frame_bgr)
    top_rows = max(1, int(TOP_BAND_FRACTION * gray.shape[0]))
    if float(gray[:top_rows, :].mean()) > TOP_BANNER_MEAN_THRESHOLD:
        flags.append("LAYOUT_TOP_BANNER")
    return flags


def preprocess_video(
    video_path: Union[str, Path],
    *,
    patient_id: str,
    view: str,
    label: Optional[str] = None,
    tau_flag: bool = False,
    duplicate_group_id: Optional[str] = None,
    filename_flag: Optional[str] = None,
    max_frames: int = DEFAULT_MAX_FRAMES,
    output_size: int = OUTPUT_SIZE,
) -> PreprocessedEchoVideo:
    """Preprocesses one (patient, view) video. `label`, `duplicate_group_id`,
    `filename_flag` and `tau_flag` are pass-through metadata only. Technical
    failures return qc_status="rejected" (reason recorded), never a silent skip."""
    metadata: Dict[str, Any] = {
        "patient_id": patient_id,
        "view": view,
        "label": label,
        "source_video_path": str(video_path),
        "tau_flag": bool(tau_flag),
        "duplicate_group_id": duplicate_group_id,
        "filename_flag_audit": filename_flag,
        "preprocessing_version": PREPROCESSING_VERSION,
        "normalization_method": NORMALIZATION_METHOD,
        "output_height": output_size,
        "output_width": output_size,
        "grayscale": True,
    }
    try:
        video = read_video(video_path)
        metadata.update(
            source_video_hash=video.file_md5,
            native_frame_count=video.frame_count,
            fps=video.fps,
            native_width=video.width,
            native_height=video.height,
        )
        indices = sample_frame_indices(video.frame_count, max_frames)
        metadata["sampled_frame_indices"] = indices
        metadata["effective_sample_count"] = len(indices)

        detection_index = video.frame_count // 2
        detection_bgr = video.frames_bgr[detection_index]
        geometry = detect_sector_geometry(to_grayscale(detection_bgr))
        mask_native = sector_mask(video.height, video.width, geometry)
        y0, y1, x0, x1 = mask_bounding_box(mask_native)
        mask_crop = mask_native[y0:y1 + 1, x0:x1 + 1]
        sector_fraction = float(mask_native.sum()) / float(video.height * video.width)

        frames_out: List[np.ndarray] = []
        constant_frames = 0
        mask_out: Optional[np.ndarray] = None
        for idx in indices:
            gray_crop = to_grayscale(video.frames_bgr[idx])[y0:y1 + 1, x0:x1 + 1]
            normalized, is_constant = normalize_sector_only(gray_crop, mask_crop)
            constant_frames += int(is_constant)
            frame_out, mask_out = resize_and_pad(normalized, mask_crop, output_size)
            frames_out.append(frame_out)

        frames = np.stack(frames_out, axis=0)
        if frames.shape != (len(indices), output_size, output_size) or mask_out is None:
            raise ProcessingError(f"Invalid output dimensions: {frames.shape}")
        if not mask_out.any():
            raise ProcessingError("Resized sector mask contains no valid pixels")
        if not np.isfinite(frames).all():
            raise ProcessingError("Preprocessed frames contain NaN/Inf")

        flags = _qc_flags_for(video, geometry, sector_fraction, detection_bgr, mask_native, constant_frames, max_frames)
        metadata.update(
            detection_frame_index=detection_index,
            sector_geometry=geometry.as_dict(),
            sector_area_fraction=sector_fraction,
            crop_bbox={"y0": y0, "y1": y1, "x0": x0, "x1": x1},
            valid_mask_fraction=float(mask_out.mean()),
            qc_flags=flags,
            qc_status="flagged" if flags else "pass",
        )
        return PreprocessedEchoVideo(
            frames=frames, mask=mask_out, metadata=metadata, qc_flags=flags,
            qc_status="flagged" if flags else "pass",
        )
    except ProcessingError as exc:
        metadata.update(qc_flags=[], qc_status="rejected", qc_rejection_reason=str(exc))
        return PreprocessedEchoVideo(
            frames=None, mask=None, metadata=metadata, qc_flags=[], qc_status="rejected",
            qc_rejection_reason=str(exc),
        )


def preprocess_inventory_row(row: Any, repo_root: Union[str, Path], **kwargs: Any) -> PreprocessedEchoVideo:
    """Preprocesses one row of outputs/reports/echo_hmcqu/video_inventory.csv
    (a mapping/Series with path, patient_id, view, video_label, dup_group_id,
    filename_flag, source_folder). The label is pass-through metadata only."""
    def _clean(value: Any) -> Optional[str]:
        if value is None or (isinstance(value, float) and np.isnan(value)):
            return None
        return str(value)

    return preprocess_video(
        Path(repo_root) / str(row["path"]),
        patient_id=str(row["patient_id"]),
        view=str(row["view"]),
        label=_clean(row.get("video_label")),
        tau_flag="TAU" in str(row.get("source_folder", "")),
        duplicate_group_id=_clean(row.get("dup_group_id")),
        filename_flag=_clean(row.get("filename_flag")),
        **kwargs,
    )


def extract_video_temporal_features(video: PreprocessedEchoVideo, config: Dict[str, Any]) -> Dict[str, np.ndarray]:
    """Runs the frozen, mask-aware temporal feature extraction on a preprocessed
    video: the sector mask is always supplied (never mask=None) and the locked
    intensity range / bin count are read from the Echo frame-feature config."""
    if video.qc_status == "rejected" or video.frames is None or video.mask is None:
        raise FeatureExtractionError(
            f"Cannot extract features from a rejected video: {video.qc_rejection_reason}"
        )
    histogram = config["first_order_stats"]["histogram"]
    intensity_range = tuple(float(v) for v in histogram["intensity_range"])
    glcm_range = tuple(float(v) for v in config["glcm_texture"]["intensity_range"])
    if glcm_range != intensity_range:
        raise FeatureExtractionError(
            f"first-order and GLCM intensity ranges differ: {intensity_range} vs {glcm_range}"
        )
    return extract_temporal_feature_sequences(
        list(video.frames), config, intensity_range=intensity_range, bins=int(histogram["bins"]),
        mask=video.mask,
    )
