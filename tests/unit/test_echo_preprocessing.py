"""
Unit tests for the production Echo preprocessing pipeline
(src/preprocessing/echo/: video_reader, frame_sampler, sector, preprocessing).

Most tests use small synthetic videos (read_video is monkeypatched to return
in-memory frames, so no codec support is needed). Tests marked "real" use
actual HMC-QU videos and are skipped if the dataset is not present.
"""

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

from src.core.exceptions import FeatureExtractionError, ProcessingError
from src.preprocessing.echo import preprocessing as prep
from src.preprocessing.echo.frame_sampler import sample_frame_indices
from src.preprocessing.echo.sector import (
    HALF_WIDTH_GRID_DEG,
    RADIAL_EXTENT_GRID,
    SectorGeometry,
    detect_sector_geometry,
    sector_mask,
)
from src.preprocessing.echo.video_reader import VideoData, read_video
from src.utils.config_parser import load_yaml_config

REPO_ROOT = Path(__file__).resolve().parents[2]
INVENTORY = REPO_ROOT / "outputs" / "reports" / "echo_hmcqu" / "video_inventory.csv"
FEATURE_CONFIG = REPO_ROOT / "configs" / "features" / "echo_frame_features.yaml"

H, W = 240, 320
FIXED_GEOMETRY = SectorGeometry(0.5, 0.05, 30, 0.9, 10, 1.0)


def _synthetic_frames(n_frames=30, colour=False, seed=0):
    """Textured fan sector on black, plus bright (255) overlays OUTSIDE the fan."""
    rng = np.random.default_rng(seed)
    fan = sector_mask(H, W, FIXED_GEOMETRY)
    frames = []
    for _ in range(n_frames):
        gray = np.zeros((H, W), dtype=np.uint8)
        gray[fan] = rng.integers(60, 200, size=int(fan.sum()))
        gray[20:120, 305:312] = 255          # calibration-bar-like overlay
        gray[H - 12:H - 6, 4:60] = 255       # ECG-strip-like overlay
        bgr = np.stack([gray, gray, gray], axis=2)
        if colour:
            bgr[..., 2] = np.clip(bgr[..., 2].astype(np.int16) + 60, 0, 255).astype(np.uint8)
            bgr[..., 0] = (bgr[..., 0] * 0.3).astype(np.uint8)
        frames.append(bgr)
    return frames


def _patch_reader(monkeypatch, frames, fps=30.0):
    h, w = frames[0].shape[:2]
    monkeypatch.setattr(
        prep, "read_video",
        lambda path: VideoData(frames_bgr=frames, fps=fps, width=w, height=h, file_md5="deadbeef"),
    )


def _run(monkeypatch, frames, **kwargs):
    _patch_reader(monkeypatch, frames, kwargs.pop("fps", 30.0))
    return prep.preprocess_video("synthetic.avi", patient_id="P1", view="A4C", **kwargs)


# --------------------------------------------------------------------------
# Frame sampling
# --------------------------------------------------------------------------

def test_sampling_caps_at_24_and_is_endpoint_inclusive():
    idx = sample_frame_indices(49)
    assert len(idx) == 24
    assert idx[0] == 0 and idx[-1] == 48
    assert idx == sorted(idx)


def test_sampling_short_video_keeps_all_frames():
    assert sample_frame_indices(13) == list(range(13))
    assert sample_frame_indices(24) == list(range(24))


def test_sampling_single_frame_and_invalid():
    assert sample_frame_indices(1) == [0]
    with pytest.raises(ProcessingError):
        sample_frame_indices(0)


@pytest.mark.parametrize("n", list(range(1, 60)) + [102, 136, 500])
def test_sampling_never_duplicates_indices(n):
    idx = sample_frame_indices(n)
    assert len(idx) == min(24, n) == len(set(idx))


# --------------------------------------------------------------------------
# Sector detection
# --------------------------------------------------------------------------

def test_sector_detection_stays_in_envelope_and_finds_the_fan():
    frame = _synthetic_frames(1)[0]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float64)
    geom = detect_sector_geometry(gray)
    assert geom.half_width_deg in HALF_WIDTH_GRID_DEG and min(HALF_WIDTH_GRID_DEG) <= geom.half_width_deg
    assert geom.radial_extent in RADIAL_EXTENT_GRID
    detected = sector_mask(H, W, geom)
    truth = sector_mask(H, W, FIXED_GEOMETRY)
    iou = (detected & truth).sum() / (detected | truth).sum()
    assert iou > 0.8
    assert not (detected & (gray == 255) & ~truth).any()  # overlays not included


def test_sector_detection_is_deterministic():
    gray = cv2.cvtColor(_synthetic_frames(1)[0], cv2.COLOR_BGR2GRAY).astype(np.float64)
    assert detect_sector_geometry(gray) == detect_sector_geometry(gray)


def test_sector_detection_all_black_frame_is_a_technical_failure():
    with pytest.raises(ProcessingError):
        detect_sector_geometry(np.zeros((H, W)))


# --------------------------------------------------------------------------
# Normalization, bbox, resize
# --------------------------------------------------------------------------

def test_sector_only_normalization_ignores_background():
    mask = sector_mask(H, W, FIXED_GEOMETRY)
    y0, y1, x0, x1 = prep.mask_bounding_box(mask)
    gray = np.zeros((H, W))
    rng = np.random.default_rng(1)
    gray[mask] = rng.uniform(60, 200, mask.sum())
    gray[:5, :5] = 255.0                                  # bright pixel outside the sector
    crop_gray, crop_mask = gray[y0:y1 + 1, x0:x1 + 1], mask[y0:y1 + 1, x0:x1 + 1]
    out, constant = prep.normalize_sector_only(crop_gray, crop_mask)
    valid = crop_gray[crop_mask]
    assert not constant
    assert out[crop_mask].min() == pytest.approx(0.0) and out[crop_mask].max() == pytest.approx(1.0)
    expected = (valid - valid.min()) / (valid.max() - valid.min())
    np.testing.assert_allclose(out[crop_mask], expected)
    assert np.all(out[~crop_mask] == 0.0)
    assert out.min() >= 0.0 and out.max() <= 1.0


def test_constant_sector_is_deterministic_and_finite():
    mask = np.zeros((10, 12), dtype=bool)
    mask[2:8, 3:9] = True
    out, constant = prep.normalize_sector_only(np.full((10, 12), 100.0), mask)
    assert constant and np.isfinite(out).all() and np.all(out == 0.0)


def test_bbox_is_tight_and_crops_frame_and_mask_identically():
    mask = sector_mask(H, W, FIXED_GEOMETRY)
    y0, y1, x0, x1 = prep.mask_bounding_box(mask)
    crop = mask[y0:y1 + 1, x0:x1 + 1]
    assert crop[0].any() and crop[-1].any() and crop[:, 0].any() and crop[:, -1].any()
    assert crop.sum() == mask.sum()


def test_resize_is_aspect_preserving_192_and_mask_is_nearest_neighbour():
    crop_mask = np.zeros((100, 200), dtype=bool)
    crop_mask[10:90, 20:180] = True
    frame = np.where(crop_mask, 0.7, 0.0)
    frame_out, mask_out = prep.resize_and_pad(frame, crop_mask, 192)
    assert frame_out.shape == mask_out.shape == (192, 192)
    assert mask_out.dtype == bool
    ys, xs = np.where(mask_out)
    height, width = ys.max() - ys.min() + 1, xs.max() - xs.min() + 1
    assert width / height == pytest.approx(160 / 80, rel=0.05)      # no anisotropic stretch
    expected = cv2.resize(crop_mask.astype(np.uint8), (192, 96), interpolation=cv2.INTER_NEAREST).astype(bool)
    top = (192 - 96) // 2
    np.testing.assert_array_equal(mask_out[top:top + 96, :], expected)
    assert not mask_out[:top].any() and not mask_out[top + 96:].any()   # padding is outside the mask
    assert np.all(frame_out[~mask_out] == 0.0)


# --------------------------------------------------------------------------
# End-to-end (synthetic)
# --------------------------------------------------------------------------

def test_pipeline_output_contract(monkeypatch):
    result = _run(monkeypatch, _synthetic_frames(30), label="MI")
    assert result.qc_status in ("pass", "flagged")
    assert result.frames.shape == (24, 192, 192)
    assert result.frames.ndim == 3                    # grayscale, no channel axis
    assert result.mask.shape == (192, 192) and result.mask.dtype == bool
    assert result.frames.shape[1:] == result.mask.shape
    assert np.isfinite(result.frames).all()
    assert result.frames.min() >= 0.0 and result.frames.max() <= 1.0
    assert np.all(result.frames[:, ~result.mask] == 0.0)
    assert result.frames[:, result.mask].max() > 0.9


def test_pipeline_short_video_keeps_all_frames_and_is_flagged(monkeypatch):
    result = _run(monkeypatch, _synthetic_frames(13))
    assert result.frames.shape[0] == 13
    assert result.metadata["sampled_frame_indices"] == list(range(13))
    assert "SHORT_VIDEO" in result.qc_flags and result.qc_status == "flagged"


def test_pipeline_single_frame_video(monkeypatch):
    result = _run(monkeypatch, _synthetic_frames(1))
    assert result.frames.shape == (1, 192, 192)
    assert result.metadata["sampled_frame_indices"] == [0]


def test_false_colour_frames_are_converted_not_rejected(monkeypatch):
    result = _run(monkeypatch, _synthetic_frames(10, colour=True))
    assert result.qc_status != "rejected"
    assert result.frames.ndim == 3 and "FALSE_COLOUR" in result.qc_flags


def test_constant_intensity_video_is_flagged_not_rejected(monkeypatch):
    frames = [np.full((H, W, 3), 100, dtype=np.uint8) for _ in range(5)]
    monkeypatch.setattr(prep, "detect_sector_geometry", lambda gray: FIXED_GEOMETRY)
    result = _run(monkeypatch, frames)
    assert result.qc_status == "flagged" and "CONSTANT_SECTOR_FRAME" in result.qc_flags
    assert np.isfinite(result.frames).all() and np.all(result.frames == 0.0)


def test_nan_after_preprocessing_is_rejected(monkeypatch):
    def _nan_norm(gray_crop, mask_crop):
        return np.full(gray_crop.shape, np.nan), False
    monkeypatch.setattr(prep, "normalize_sector_only", _nan_norm)
    result = _run(monkeypatch, _synthetic_frames(5))
    assert result.qc_status == "rejected" and result.frames is None
    assert "NaN" in result.qc_rejection_reason


def test_unreadable_and_missing_video_are_rejected_with_reason(tmp_path):
    missing = prep.preprocess_video(tmp_path / "nope.avi", patient_id="P1", view="A4C")
    assert missing.qc_status == "rejected" and missing.qc_rejection_reason
    bad = tmp_path / "bad.avi"
    bad.write_bytes(b"not a video")
    corrupt = prep.preprocess_video(bad, patient_id="P1", view="A4C")
    assert corrupt.qc_status == "rejected" and corrupt.frames is None


def test_metadata_is_complete_and_holds_no_phi_fields(monkeypatch):
    result = _run(monkeypatch, _synthetic_frames(30), label="MI", tau_flag=False,
                  duplicate_group_id="DUP01", filename_flag="n")
    required = {
        "patient_id", "view", "label", "source_video_path", "source_video_hash", "native_frame_count",
        "fps", "native_width", "native_height", "sampled_frame_indices", "effective_sample_count",
        "sector_geometry", "sector_area_fraction", "crop_bbox", "output_height", "output_width",
        "grayscale", "normalization_method", "preprocessing_version", "qc_flags", "qc_status",
        "tau_flag", "duplicate_group_id", "filename_flag_audit",
    }
    assert required <= set(result.metadata)
    assert result.metadata["output_height"] == result.metadata["output_width"] == 192
    assert result.metadata["grayscale"] is True
    assert result.metadata["effective_sample_count"] == len(result.metadata["sampled_frame_indices"]) == 24


def test_preprocessing_is_deterministic_and_label_independent(monkeypatch):
    frames = _synthetic_frames(30)
    a = _run(monkeypatch, frames, label="MI")
    b = _run(monkeypatch, frames, label="non-MI")
    np.testing.assert_array_equal(a.frames, b.frames)
    np.testing.assert_array_equal(a.mask, b.mask)
    assert a.metadata["sector_geometry"] == b.metadata["sector_geometry"]


def test_feature_extraction_is_called_with_the_sector_mask(monkeypatch):
    result = _run(monkeypatch, _synthetic_frames(30))
    calls = {}

    def _spy(frames, config, *, intensity_range, bins, mask=None):
        calls.update(n=len(frames), intensity_range=intensity_range, bins=bins, mask=mask)
        return {"mean": np.zeros(len(frames))}

    monkeypatch.setattr(prep, "extract_temporal_feature_sequences", _spy)
    prep.extract_video_temporal_features(result, load_yaml_config(FEATURE_CONFIG))
    assert calls["mask"] is not None and calls["mask"].dtype == bool
    np.testing.assert_array_equal(calls["mask"], result.mask)
    assert calls["intensity_range"] == (0.0, 1.0) and calls["bins"] == 64


def test_masked_features_differ_from_unmasked_and_are_finite(monkeypatch):
    from src.feature_extraction.echo.frame_features import extract_temporal_feature_sequences

    result = _run(monkeypatch, _synthetic_frames(30))
    config = load_yaml_config(FEATURE_CONFIG)
    masked = prep.extract_video_temporal_features(result, config)
    unmasked = extract_temporal_feature_sequences(list(result.frames), config, intensity_range=(0.0, 1.0), bins=64)
    assert len(masked) == 31 and list(masked) == list(unmasked)
    assert all(np.isfinite(v).all() for v in masked.values())
    assert not np.allclose(masked["mean"], unmasked["mean"])


def test_feature_extraction_refuses_rejected_video():
    rejected = prep.preprocess_video("does_not_exist.avi", patient_id="P1", view="A4C")
    with pytest.raises(FeatureExtractionError):
        prep.extract_video_temporal_features(rejected, load_yaml_config(FEATURE_CONFIG))


def test_read_video_round_trip(tmp_path):
    path = tmp_path / "tiny.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30.0, (64, 48))
    if not writer.isOpened():
        pytest.skip("OpenCV MJPG writer unavailable")
    for i in range(7):
        writer.write(np.full((48, 64, 3), 20 * i, dtype=np.uint8))
    writer.release()
    video = read_video(path)
    assert video.frame_count == 7 and (video.width, video.height) == (64, 48)
    assert len(video.file_md5) == 32


# --------------------------------------------------------------------------
# Real HMC-QU videos
# --------------------------------------------------------------------------

def _real_row(video_id):
    if not INVENTORY.exists():
        pytest.skip("HMC-QU inventory not available")
    inv = pd.read_csv(INVENTORY)
    row = inv[inv.video_id == video_id]
    if row.empty or not (REPO_ROOT / row.iloc[0]["path"]).exists():
        pytest.skip(f"HMC-QU video {video_id} not available")
    return row.iloc[0]


@pytest.mark.parametrize("video_id, expected_frames", [
    ("ES00057 N_4CH_1", 24),        # A4C, median length
    ("ES00057 N_CH2_1", 24),        # A2C
    ("ES00071 N_4CH_3", 24),        # Family-B layout, 60 fps, 974x604
    ("ES000117 _4CH_1", 24),        # false-colour display
    ("ES000148_4CH_1", 13),         # shortest video in the corpus
])
def test_real_videos_meet_the_output_contract(video_id, expected_frames):
    row = _real_row(video_id)
    result = prep.preprocess_inventory_row(row, REPO_ROOT)
    assert result.qc_status in ("pass", "flagged"), result.qc_rejection_reason
    assert result.frames.shape == (expected_frames, 192, 192)
    assert result.mask.shape == (192, 192) and result.mask.dtype == bool
    assert np.isfinite(result.frames).all()
    assert result.frames.min() >= 0.0 and result.frames.max() <= 1.0
    assert np.all(result.frames[:, ~result.mask] == 0.0)          # mask aligned with content
    assert 0.2 < result.mask.mean() < 0.7
    assert result.frames[:, result.mask].max() > 0.85              # valid-sector normalization reaches ~1
    assert result.metadata["source_video_hash"] == row["file_md5"]
    features = prep.extract_video_temporal_features(result, load_yaml_config(FEATURE_CONFIG))
    assert len(features) == 31 and all(np.isfinite(v).all() for v in features.values())


def test_real_false_colour_video_is_flagged_and_family_b_layout_is_flagged():
    fc = prep.preprocess_inventory_row(_real_row("ES000117 _4CH_1"), REPO_ROOT)
    assert "FALSE_COLOUR" in fc.qc_flags
    fb = prep.preprocess_inventory_row(_real_row("ES00071 N_4CH_3"), REPO_ROOT)
    assert "LAYOUT_TOP_BANNER" in fb.qc_flags and "NONSTANDARD_RESOLUTION" in fb.qc_flags


def test_real_video_preprocessing_is_deterministic():
    row = _real_row("ES00057 N_4CH_1")
    a = prep.preprocess_inventory_row(row, REPO_ROOT)
    b = prep.preprocess_inventory_row(row, REPO_ROOT)
    np.testing.assert_array_equal(a.frames, b.frames)
    np.testing.assert_array_equal(a.mask, b.mask)
