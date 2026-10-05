"""
Regional (Segment-Wise) Sector Sub-Masks -- geometric approximation, experiment-local
=========================================================================================
The HMC-QU manifest carries per-AHA-segment MI/non-MI labels (a4c_SEG3/6/9/12/14/16,
a2c_SEG1/4/7/10/13/15 -- outputs/reports/echo_hmcqu/patient_manifest.csv), confirming
that MI in this dataset is a REGIONAL wall-motion abnormality, not a global property.
Every signal in temporal_signals.py computed so far averages over the ENTIRE sector
mask, which mixes infarcted and healthy wall segments into one signal -- diluting
exactly the information that is diagnostic.

This module splits one video's already-computed sector mask (from the frozen
preprocess_video, reused unmodified -- see preprocessed_cache.py) into 6 sub-regions,
approximating the standard 2-wall x 3-level echo wall-segmentation scheme used by
several automated wall-motion-scoring papers when pixel-level segment masks are not
available (e.g. for AHA segments 3/6/9/12/14/16 in A4C and 1/4/7/10/13/15 in A2C: 3
"levels" from apex to base x 2 "walls" either side of the sector's central axis).

METHODOLOGICAL CAVEAT (disclosed, not hidden): HMC-QU provides no pixel-level segment
annotation, and this experiment does not know the true probe orientation (which
angular half is septal vs. lateral, or anterior vs. inferior). The 6 regions below are
therefore a geometric APPROXIMATION of the standard scheme's level/wall structure, not
a verified per-patient anatomical assignment -- they are intentionally named generically
(e.g. "apex_a", "mid_b") rather than with anatomical labels this experiment cannot
verify.

GEOMETRY: for a boolean sector mask (True = valid pixel), the apex is approximated as
the centroid of the topmost valid-pixel rows (sector.py's own apex_y search range is
0.00-0.15 of frame height, i.e. near the top -- consistent with this). Every valid
pixel's (radius, angle) relative to that apex is computed exactly as
sector.py's own _polar_maps does (angle = atan2(dx, dy), measured from straight down).
Radius is then split into `n_radial` EQUAL-WIDTH bands over [min, max] valid-pixel
radius (approximating apex/mid/base thirds), and angle into `n_angular` EQUAL-WIDTH
bands over [min, max] valid-pixel angle (approximating the two walls either side of
the sector's own central axis, not a fixed 0-degree line, so this is robust to the
mask's own crop/resize/pad offsets).
"""

from typing import Dict

import numpy as np

from src.core.exceptions import FeatureExtractionError

RADIAL_LEVEL_NAMES = ("apex", "mid", "base")
ANGULAR_HALF_NAMES = ("a", "b")


def _approximate_apex(mask: np.ndarray, top_rows: int = 3) -> "tuple[float, float]":
    """Approximates the sector's apex as the centroid of the topmost valid-pixel
    row(s) present in the mask (robust to a single topmost row having few pixels)."""
    ys, xs = np.where(mask)
    if ys.size == 0:
        raise FeatureExtractionError("Cannot approximate apex: mask has no valid pixels")
    min_y = ys.min()
    near_top = ys <= (min_y + top_rows - 1)
    return float(ys[near_top].mean()), float(xs[near_top].mean())


def build_regional_masks(
    mask: np.ndarray, *, n_radial: int = 3, n_angular: int = 2
) -> Dict[str, np.ndarray]:
    """
    Splits `mask` (True = valid sector pixel) into n_radial x n_angular mutually
    exclusive, collectively-exhaustive sub-masks, named "{radial_level}_{angular_half}"
    e.g. "apex_a", "mid_b", "base_a" for the default 3x2 = 6 regions.

    Raises FeatureExtractionError if any resulting region has zero valid pixels
    (never silently drops a region) -- this can happen for a very small or
    unusually shaped sector; callers must handle that patient explicitly rather
    than receiving a region with an undefined signal.
    """
    if mask.dtype != np.bool_:
        raise FeatureExtractionError(f"mask must be boolean; got dtype {mask.dtype}")
    if not mask.any():
        raise FeatureExtractionError("mask contains no valid (True) pixels")
    if n_radial != len(RADIAL_LEVEL_NAMES) or n_angular != len(ANGULAR_HALF_NAMES):
        raise FeatureExtractionError(
            f"This implementation only supports n_radial={len(RADIAL_LEVEL_NAMES)}, "
            f"n_angular={len(ANGULAR_HALF_NAMES)} (got n_radial={n_radial}, n_angular={n_angular})"
        )

    apex_y, apex_x = _approximate_apex(mask)
    h, w = mask.shape
    yy, xx = np.mgrid[0:h, 0:w]
    dx = xx - apex_x
    dy = yy - apex_y
    radius = np.sqrt(dx ** 2 + dy ** 2)
    angle = np.degrees(np.arctan2(dx, np.maximum(dy, 1e-9)))  # 1e-9: avoid atan2(0,0) at the apex pixel itself

    valid_radius = radius[mask]
    valid_angle = angle[mask]
    radial_edges = np.linspace(valid_radius.min(), valid_radius.max(), n_radial + 1)
    angular_edges = np.linspace(valid_angle.min(), valid_angle.max(), n_angular + 1)
    # Widen the outermost edges slightly so the max-valued pixel is included
    # (np.digitize's right-open bins would otherwise push it into an out-of-range bin).
    radial_edges[-1] += 1e-6
    angular_edges[-1] += 1e-6

    radial_bin = np.digitize(radius, radial_edges) - 1  # 0..n_radial-1 inside valid range
    angular_bin = np.digitize(angle, angular_edges) - 1

    regions: Dict[str, np.ndarray] = {}
    for r_idx, r_name in enumerate(RADIAL_LEVEL_NAMES):
        for a_idx, a_name in enumerate(ANGULAR_HALF_NAMES):
            region_mask = mask & (radial_bin == r_idx) & (angular_bin == a_idx)
            if not region_mask.any():
                raise FeatureExtractionError(
                    f"Region '{r_name}_{a_name}' has zero valid pixels for this mask; "
                    f"the sector may be too small/thin for a 3x2 regional split."
                )
            regions[f"{r_name}_{a_name}"] = region_mask

    total_regional = sum(int(r.sum()) for r in regions.values())
    if total_regional != int(mask.sum()):
        raise FeatureExtractionError(
            f"Internal error: regional masks cover {total_regional} pixels, "
            f"expected exactly {int(mask.sum())} (the original mask's own pixel count)."
        )
    return regions
