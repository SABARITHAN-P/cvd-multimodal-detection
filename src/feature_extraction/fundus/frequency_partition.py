"""
Radial Frequency Partitioning
=============================
Partitions a normalized log-magnitude spectrum into concentric radial
frequency bands (Low, Mid, High) and produces a 1D histogram of spectral
energy over radius within each band. Angular (wedge) partitioning is
deliberately not used: retinal vasculature orientation is not aligned across
patients (camera angle / eye rotation varies), so angular bins would inject
alignment noise rather than signal.

Each band's histogram is the ground distribution EMD (emd.py) is later
computed over: bin centers are the ground positions (radii) and bin weights
are the normalized spectral mass.
"""

from typing import Any, Dict, List, Tuple

import numpy as np

from src.core.exceptions import FeatureExtractionError
from src.feature_extraction.fundus.fft import compute_log_magnitude_spectrum, normalize_spectrum

BandHistogram = Tuple[np.ndarray, np.ndarray]


def radial_coordinate_grid(shape: Tuple[int, int]) -> np.ndarray:
    """
    Builds a normalized radial-distance-from-center grid r_norm in [0, 1]
    for an (h, w) spectrum, where 0 is the DC component (image center after
    fftshift) and 1 is the farthest corner-inscribed circle radius.
    """
    h, w = shape
    center_y, center_x = h / 2.0, w / 2.0
    y_coords, x_coords = np.ogrid[:h, :w]
    r_dist = np.sqrt((x_coords - center_x) ** 2 + (y_coords - center_y) ** 2)
    r_max = min(h, w) / 2.0
    return np.clip(r_dist / r_max, 0.0, 1.0)


def partition_radial_bands(
    normalized_spectrum: np.ndarray,
    bands_config: List[Dict[str, Any]],
) -> Dict[str, BandHistogram]:
    """
    Partitions a normalized (sum-to-1) log-magnitude spectrum into radial
    frequency bands and returns, per band, a 1D histogram (bin_centers,
    bin_weights) with bin_weights renormalized to sum to 1 within the band.

    Raises FeatureExtractionError if any configured band contains no
    spectrum samples (e.g. a misconfigured r_min/r_max range) rather than
    silently falling back to a uniform/placeholder distribution.
    """
    h, w = normalized_spectrum.shape
    r_norm = radial_coordinate_grid((h, w))
    max_r_max = max(float(band["r_max"]) for band in bands_config)

    band_histograms: Dict[str, BandHistogram] = {}

    for band in bands_config:
        name = band["name"]
        r_min = float(band["r_min"])
        r_max = float(band["r_max"])
        n_bins = int(band["bins"])

        is_last_band = r_max >= max_r_max
        if is_last_band:
            mask = (r_norm >= r_min) & (r_norm <= r_max)
        else:
            mask = (r_norm >= r_min) & (r_norm < r_max)

        r_vals = r_norm[mask]
        s_vals = normalized_spectrum[mask]

        if r_vals.size == 0:
            raise FeatureExtractionError(
                f"Frequency band '{name}' (r_min={r_min}, r_max={r_max}) contains no "
                f"spectrum samples for a {h}x{w} image; check frequency_bands config."
            )

        bin_edges = np.linspace(r_min, r_max, n_bins + 1)
        bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])

        bin_indices = np.clip(np.digitize(r_vals, bin_edges) - 1, 0, n_bins - 1)
        weights = np.bincount(bin_indices, weights=s_vals, minlength=n_bins).astype(np.float64)

        total_weight = float(np.sum(weights))
        if total_weight <= 0.0:
            raise FeatureExtractionError(
                f"Frequency band '{name}' has zero total spectral energy; "
                f"cannot form a valid EMD ground distribution."
            )
        weights = weights / total_weight

        band_histograms[name] = (bin_centers, weights)

    return band_histograms


def compute_band_histograms_from_image(
    image: np.ndarray,
    bands_config: List[Dict[str, Any]],
) -> Dict[str, BandHistogram]:
    """
    End-to-end single-image pipeline: 2D FFT -> log-magnitude spectrum ->
    global normalization -> radial band partitioning. Shared by the healthy
    reference builder and the patient-level extractor so both use an
    identical spectral pipeline.
    """
    log_spectrum = compute_log_magnitude_spectrum(image)
    normalized_spectrum = normalize_spectrum(log_spectrum)
    return partition_radial_bands(normalized_spectrum, bands_config)
