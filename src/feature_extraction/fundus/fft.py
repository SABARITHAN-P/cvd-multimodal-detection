"""
2D FFT Spectral Primitives
==========================
Pure signal-processing helpers for the Fundus FFT + EMD feature extraction
methodology: load a preprocessed view image, compute its 2D FFT, and derive a
normalized log-magnitude spectrum ready for radial frequency partitioning.

No frequency partitioning or EMD logic lives here — see frequency_partition.py
and emd.py.
"""

from pathlib import Path
from typing import Union

import cv2
import numpy as np

from src.core.exceptions import FeatureExtractionError


def load_preprocessed_view_image(path: Union[str, Path]) -> np.ndarray:
    """
    Loads a single-channel preprocessed fundus view image (OD/OS/DG/SG) as a
    2D float64 array. Preprocessed outputs are already single-channel
    (green-channel isolated or grayscale), so no color-space handling is
    required here.
    """
    p = Path(path)
    if not p.exists():
        raise FeatureExtractionError(f"Preprocessed fundus view image not found: {p}")

    image = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FeatureExtractionError(f"Failed to read preprocessed fundus view image: {p}")

    return image.astype(np.float64)


def compute_fft2(image: np.ndarray) -> np.ndarray:
    """
    Computes the centered 2D FFT of a single-channel image:
    F(u,v) = FFT2{I(x,y)}, then fftshift so the DC component is at the array
    center (required before radial distance-from-center partitioning).
    """
    return np.fft.fftshift(np.fft.fft2(image.astype(np.float64)))


def compute_log_magnitude_spectrum(image: np.ndarray) -> np.ndarray:
    """
    Computes the log-magnitude spectrum L(u,v) = log(1 + |F(u,v)|).
    log1p is used instead of log for numerical stability near |F| = 0 and to
    compress the large dynamic range between the DC term and high-frequency
    content.
    """
    f_transform = compute_fft2(image)
    magnitude = np.abs(f_transform)
    return np.log1p(magnitude)


def normalize_spectrum(log_magnitude_spectrum: np.ndarray) -> np.ndarray:
    """
    Normalizes the log-magnitude spectrum into a probability mass function
    (sums to 1) so that EMD compares spectral *shape* rather than raw image
    energy/contrast, which preprocessing (CLAHE, Z-score) does not fully
    equalize across patients.
    """
    total = float(np.sum(log_magnitude_spectrum))
    if total <= 0.0:
        raise FeatureExtractionError(
            "Log-magnitude spectrum has zero or negative total energy; cannot normalize."
        )
    return log_magnitude_spectrum / total
