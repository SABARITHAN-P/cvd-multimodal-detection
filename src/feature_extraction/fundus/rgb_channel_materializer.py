"""
RGB Channel Materializer (Phase 1 RGB Investigation)
=======================================================
Produces a fair, controlled RGB variant of the frozen Fundus preprocessing
output for the RGB-vs-green-channel ablation study. This module is
deliberately additive: it never modifies `FundusPreprocessor` (frozen), it
only reuses its pure, read-only circular-FOV-crop method so the geometric
preprocessing (crop, resize) is identical between the green-channel baseline
and this RGB variant -- the only difference under test is whether the
image is collapsed to a single channel before or after contrast
enhancement and normalization.

For each required view, the raw color copy already saved by the frozen
preprocessing pipeline at datasets/processed/fundus/<patient>/original/<VIEW>.png
is: circular-FOV cropped, resized to 512x512, split into B/G/R, and each
channel independently median-denoised and CLAHE-enhanced -- mirroring
stages 2/3/5/6 of the frozen pipeline (docs/04_fundus_pipeline.md), applied
per-channel instead of after a single-channel collapse. Stage 7 (Z-score)
is intentionally NOT applied here because the frozen pipeline itself does
not actually apply it to its saved output either -- see the NOTE on
`_enhance_channel` below.

Each resulting channel is saved as its own single-channel PNG, named as a
"pseudo-view" (e.g. OD_R, OD_G, OD_B), so that the existing, unmodified
FundusHealthyReferenceManager / FundusFftEmdExtractor (which operate on any
named view whose image is a single-channel PNG) can be reused completely
unchanged by simply passing 12 pseudo-views instead of 4.
"""

from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np

from src.core.exceptions import FeatureExtractionError
from src.preprocessing.fundus.fundus_pipeline import FundusPreprocessor
from src.utils.logger import get_logger

logger = get_logger("rgb_channel_materializer")

REQUIRED_VIEWS = ["OD", "OS", "DG", "SG"]
CHANNELS = ["R", "G", "B"]  # order fixed for reproducibility


def pseudo_view_name(view: str, channel: str) -> str:
    return f"{view}_{channel}"


def rgb_pseudo_views(views: List[str] = REQUIRED_VIEWS, channels: List[str] = CHANNELS) -> List[str]:
    return [pseudo_view_name(v, c) for v in views for c in channels]


def _enhance_channel(channel: np.ndarray, clahe: cv2.CLAHE) -> np.ndarray:
    """
    Median denoise -> CLAHE, mirroring FundusPreprocessor.process_single_image's
    stages 5-6 exactly.

    NOTE: FundusPreprocessor.process_single_image computes a stage-7 Z-score
    normalization (`normalized`) but its `return enhanced, stats` statement
    returns the pre-Z-score CLAHE output -- `normalized` is silently discarded.
    Every green-channel baseline feature in this project is therefore already
    computed from CLAHE output, not Z-scored data, despite the docstring/
    architecture-decision documentation describing 7 stages ending in Z-score
    normalization. This function intentionally mirrors that *actual* behavior
    (CLAHE output, uint8) rather than the documented-but-unexecuted one, so the
    RGB ablation is a fair, like-for-like comparison against the real baseline.
    This is flagged, not silently fixed, per the "preprocessing is frozen"
    constraint -- see the RGB investigation report for the full writeup.
    """
    denoised = cv2.medianBlur(channel, 3)
    enhanced = clahe.apply(denoised)
    return enhanced


def materialize_patient_rgb_channels(
    original_dir: Path,
    output_dir: Path,
    target_size: Tuple[int, int] = (512, 512),
    clahe_clip: float = 2.0,
    clahe_grid: Tuple[int, int] = (8, 8),
    views: List[str] = REQUIRED_VIEWS,
) -> Dict[str, Path]:
    """
    Materializes the 12 (4 views x 3 channels) pseudo-view PNGs for one
    patient. Returns {pseudo_view_name: output_path}.
    """
    cropper = FundusPreprocessor(config={})  # read-only reuse of crop_retinal_fov; frozen class untouched
    clahe = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=clahe_grid)
    output_dir.mkdir(parents=True, exist_ok=True)

    paths: Dict[str, Path] = {}
    for view in views:
        src_path = original_dir / f"{view}.png"
        image = cv2.imread(str(src_path))
        if image is None:
            raise FeatureExtractionError(f"Missing original color image for view '{view}': {src_path}")

        cropped, _ = cropper.crop_retinal_fov(image)
        resized = cv2.resize(cropped, target_size, interpolation=cv2.INTER_AREA)
        b, g, r = cv2.split(resized)

        for channel_name, channel_array in (("R", r), ("G", g), ("B", b)):
            enhanced = _enhance_channel(channel_array, clahe)
            out_path = output_dir / f"{pseudo_view_name(view, channel_name)}.png"
            cv2.imwrite(str(out_path), enhanced)
            paths[pseudo_view_name(view, channel_name)] = out_path

    return paths


def materialize_dataset_rgb_channels(
    manifest_df,
    output_root: Path,
    views: List[str] = REQUIRED_VIEWS,
) -> Dict[str, Dict[str, Path]]:
    """
    Materializes RGB pseudo-view channels for every VALID patient in the
    preprocessing manifest, reading each patient's raw color originals from
    the `output_dir` column the manifest already records (i.e.
    <output_dir>/original/<VIEW>.png). Returns {patient_id: {pseudo_view: path}}.
    """
    all_paths: Dict[str, Dict[str, Path]] = {}
    valid_df = manifest_df[manifest_df["status"] == "VALID"]

    for _, row in valid_df.iterrows():
        patient_id = row["patient_id"]
        original_dir = Path(row["output_dir"]) / "original"
        patient_out_dir = output_root / patient_id
        paths = materialize_patient_rgb_channels(original_dir, patient_out_dir, views=views)
        all_paths[patient_id] = paths

    logger.info(f"Materialized RGB pseudo-view channels for {len(all_paths)} patients -> {output_root}")
    return all_paths
