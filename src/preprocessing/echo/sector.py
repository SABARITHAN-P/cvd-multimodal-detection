"""
Automatic Echo sector isolation ("Strategy-D").

The ultrasound sector is modelled as a fan (pie slice) with its apex near the
top of the frame, described in NORMALIZED coordinates:

    apex_x, apex_y   apex position as fractions of frame width / height
    half_width_deg   half opening angle, measured from straight down
    radial_extent    radius as a fraction of frame HEIGHT, measured from the apex

Detection is a deterministic exhaustive search over a constrained geometry
envelope (validated empirically on HMC-QU frames, including held-out videos)
and near-black foreground thresholds. The selected candidate maximizes

    score = occupancy + recovery
    occupancy = foreground pixels inside the fan / fan area
    recovery  = foreground pixels inside the fan / all foreground pixels

Restricting the search to the envelope is what prevents the degenerate
tiny-fan solution that the unconstrained score favours. No labels, no
cross-patient statistics and no learned parameters are involved; ties are
broken by the fixed search order (first candidate wins).

The search may run on an isotropically downscaled copy of the frame for
speed. Isotropic scaling preserves fan angles, and the geometry is expressed
in normalized coordinates, so it applies unchanged to the full-resolution
frame.
"""

from dataclasses import dataclass
from typing import Tuple

import cv2
import numpy as np

from src.core.exceptions import ProcessingError

FOREGROUND_THRESHOLDS: Tuple[int, ...] = (10, 20)
APEX_X_GRID: Tuple[float, ...] = tuple(round(0.30 + 0.05 * i, 2) for i in range(9))    # 0.30-0.70
APEX_Y_GRID: Tuple[float, ...] = tuple(round(0.03 * i, 2) for i in range(6))           # 0.00-0.15
HALF_WIDTH_GRID_DEG: Tuple[int, ...] = (20, 25, 30, 35, 40)
RADIAL_EXTENT_GRID: Tuple[float, ...] = (0.80, 0.85, 0.90, 0.95, 1.00)

DEFAULT_MAX_SEARCH_SIDE = 192


@dataclass(frozen=True)
class SectorGeometry:
    apex_x: float
    apex_y: float
    half_width_deg: float
    radial_extent: float
    threshold: int
    score: float

    def as_dict(self) -> dict:
        return {
            "apex_x": self.apex_x,
            "apex_y": self.apex_y,
            "half_width_deg": self.half_width_deg,
            "radial_extent": self.radial_extent,
            "threshold": self.threshold,
            "score": self.score,
        }


def _polar_maps(height: int, width: int, apex_x: float, apex_y: float):
    yy, xx = np.mgrid[0:height, 0:width]
    dx = xx - apex_x * width
    dy = yy - apex_y * height
    radius = np.sqrt(dx ** 2 + dy ** 2)
    below = dy > 0
    angle = np.zeros_like(radius)
    angle[below] = np.degrees(np.arctan2(dx[below], dy[below]))
    return below, angle, radius


def sector_mask(height: int, width: int, geometry: SectorGeometry) -> np.ndarray:
    """Boolean fan mask (True = valid sector pixel) for a frame of the given size."""
    below, angle, radius = _polar_maps(height, width, geometry.apex_x, geometry.apex_y)
    return (
        below
        & (angle >= -geometry.half_width_deg)
        & (angle <= geometry.half_width_deg)
        & (radius <= geometry.radial_extent * height)
    )


def detect_sector_geometry(gray: np.ndarray, max_search_side: int = DEFAULT_MAX_SEARCH_SIDE) -> SectorGeometry:
    """Strategy-D search on one grayscale frame (values 0-255). Returns the
    best in-envelope fan geometry. Raises ProcessingError if no candidate
    contains any foreground (cannot form a valid sector)."""
    if gray.ndim != 2:
        raise ProcessingError(f"Sector detection needs a 2D grayscale frame; got shape {gray.shape}")

    search = gray.astype(np.float32)
    side = max(search.shape)
    if side > max_search_side:
        scale = max_search_side / side
        new_w = max(1, int(round(search.shape[1] * scale)))
        new_h = max(1, int(round(search.shape[0] * scale)))
        search = cv2.resize(search, (new_w, new_h), interpolation=cv2.INTER_AREA)
    height, width = search.shape

    best = None
    for threshold in FOREGROUND_THRESHOLDS:
        foreground = search > threshold
        total_foreground = int(foreground.sum())
        if total_foreground == 0:
            continue
        for apex_x in APEX_X_GRID:
            for apex_y in APEX_Y_GRID:
                below, angle, radius = _polar_maps(height, width, apex_x, apex_y)
                for half_width in HALF_WIDTH_GRID_DEG:
                    angular_ok = below & (angle >= -half_width) & (angle <= half_width)
                    for radial_extent in RADIAL_EXTENT_GRID:
                        fan = angular_ok & (radius <= radial_extent * height)
                        fan_area = int(fan.sum())
                        if fan_area == 0:
                            continue
                        inside = int((foreground & fan).sum())
                        score = inside / fan_area + inside / total_foreground
                        if best is None or score > best.score:
                            best = SectorGeometry(apex_x, apex_y, half_width, radial_extent, threshold, float(score))

    if best is None or best.score <= 0:
        raise ProcessingError("Sector detection found no foreground content; cannot form a valid sector")
    return best
