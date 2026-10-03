"""
Log-Polar FFT + Marginal-EMD Fundus Preprocessing (NEW experiment)
=====================================================================
A deliberately different take on the FFT+EMD methodology, per explicit
user request: keep "FFT for frequency features, EMD for distributional
comparison" as the fixed overall paradigm, but change everything within
it -- preprocessing, how FFT is applied, how EMD is computed, and the
classifiers used.

Preprocessing (NEW):
  1. FOV segmentation + crop (Otsu threshold -> largest contour -> minimum
     enclosing circle -> square crop), same geometric idea as the OD/OS
     fresh-preprocessing experiment, reused here since it is a generic,
     medically-motivated step, not tied to any prior "methodology."
  2. Green-channel extraction (classic retinal vessel-contrast channel).
  3. CLAHE contrast enhancement.
  4. LOG-POLAR WARP (cv2.warpPolar, WARP_POLAR_LOG), centered at the FOV
     center. This remaps (x, y) -> (angle, log-radius): a vessel branching
     pattern that radiates outward from the optic disc, which repeats at
     different angles around the center, becomes a roughly horizontally-
     periodic pattern in the warped image, and multi-scale radial
     structure (vessel thickness/spacing as a function of distance from
     center) becomes vertical position. This is the key structural change
     from every other experiment in this project, which always applied
     FFT directly to the Cartesian image.

FFT (NEW application):
  5. Standard 2D FFT -> fftshift -> log-magnitude spectrum, but applied to
     the log-polar image instead of the Cartesian one. The two resulting
     frequency axes now have different physical meaning: frequency along
     the (former) angle axis captures rotational/periodic branching
     texture; frequency along the (former) log-radius axis captures
     multi-scale radial structure.

EMD (NEW application):
  6. Instead of partitioning the spectrum into Cartesian radial rings
     (every other experiment in this project), this one takes the two
     NATURAL marginal distributions of the log-polar spectrum -- summing
     across the radial-frequency axis gives a 1D "rotational-texture"
     distribution over angular frequency; summing across the angular-
     frequency axis gives a 1D "multi-scale" distribution over radial
     frequency. Both are normalized to sum to 1 and used as the EMD ground
     distributions (bin position = frequency index, bin weight =
     normalized marginal magnitude) -- a structurally different EMD
     comparison than radial-band histograms.

All 97 patients x 4 views (OD, OS, DG, SG) are processed from the raw
original images ONCE and cached (no DG/SG exclusion this time, since the
OD/OS-only experiment already showed dropping views costs real signal).
"""
import pickle
import sys
from pathlib import Path
from typing import Dict, Tuple

import cv2
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

RAW_FUNDUS_DIR = REPO_ROOT / "datasets/processed/fundus"
MANIFEST_PATH = RAW_FUNDUS_DIR / "manifest_fundus_processed.csv"
EXISTING_FOLD_CSV = REPO_ROOT / "outputs/features/fundus/repeat_0/fold_0"
CACHE_PATH = REPO_ROOT / "outputs/fundus_logpolar_cache/logpolar_histograms.pkl"
CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)

VIEWS = ("OD", "OS", "DG", "SG")
CROP_SIZE = 512
LOGPOLAR_SIZE = 256  # output is LOGPOLAR_SIZE x LOGPOLAR_SIZE (angle x log-radius)
N_BINS = 40  # bins per marginal distribution


def log(msg: str) -> None:
    print(f"[fundus_logpolar_prep] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Step 1: FOV segmentation + crop (reused geometric idea, independent code)
# ---------------------------------------------------------------------------

def segment_and_crop_fov(img_bgr: np.ndarray, canvas_size: int = CROP_SIZE) -> np.ndarray:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 10, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError("No foreground contour found")
    largest = max(contours, key=cv2.contourArea)
    (cx, cy), radius = cv2.minEnclosingCircle(largest)
    cx, cy, radius = int(round(cx)), int(round(cy)), int(round(radius))

    circle_mask = np.zeros(gray.shape, dtype=np.uint8)
    cv2.circle(circle_mask, (cx, cy), radius, 255, thickness=-1)
    masked = cv2.bitwise_and(img_bgr, img_bgr, mask=circle_mask)

    x0, y0 = max(0, cx - radius), max(0, cy - radius)
    x1, y1 = min(img_bgr.shape[1], cx + radius), min(img_bgr.shape[0], cy + radius)
    cropped = masked[y0:y1, x0:x1]
    if cropped.size == 0:
        raise ValueError("Empty crop after FOV segmentation")
    return cv2.resize(cropped, (canvas_size, canvas_size), interpolation=cv2.INTER_AREA)


# ---------------------------------------------------------------------------
# Steps 2-4: green channel, CLAHE, log-polar warp
# ---------------------------------------------------------------------------

def to_green_channel(cropped_bgr: np.ndarray) -> np.ndarray:
    return cropped_bgr[:, :, 1]


def enhance_contrast(channel: np.ndarray) -> np.ndarray:
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(channel)


def log_polar_warp(channel: np.ndarray, out_size: int = LOGPOLAR_SIZE) -> np.ndarray:
    h, w = channel.shape
    center = (w / 2.0, h / 2.0)
    max_radius = min(h, w) / 2.0
    # M chosen so the full [0, max_radius] range maps across out_size columns in log space.
    M = out_size / np.log(max_radius)
    warped = cv2.warpPolar(
        channel, (out_size, out_size), center, M,
        flags=cv2.WARP_POLAR_LOG + cv2.INTER_LINEAR,
    )
    return warped


# ---------------------------------------------------------------------------
# Steps 5-6: FFT on log-polar image -> log-magnitude -> 2 marginal EMD bands
# ---------------------------------------------------------------------------

def fft_log_magnitude(img: np.ndarray) -> np.ndarray:
    f = np.fft.fft2(img.astype(np.float64))
    fshift = np.fft.fftshift(f)
    magnitude = np.log1p(np.abs(fshift))
    total = magnitude.sum()
    if total <= 0:
        raise ValueError("Degenerate (all-zero) log-polar spectrum")
    return magnitude / total


def marginal_histograms(spectrum: np.ndarray, n_bins: int = N_BINS) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """spectrum axes, after warpPolar+fftshift: axis 0 ~ angular-frequency,
    axis 1 ~ radial(log)-frequency. Summing over axis 1 gives the
    "rotational-texture" marginal (distribution over angular frequency);
    summing over axis 0 gives the "multi-scale" marginal (distribution
    over radial frequency)."""
    rotational = spectrum.sum(axis=1)  # length = spectrum.shape[0]
    multiscale = spectrum.sum(axis=0)  # length = spectrum.shape[1]

    def to_histogram(marginal: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        n = len(marginal)
        bin_edges = np.linspace(0, n, n_bins + 1)
        idx = np.arange(n)
        bin_weights, _ = np.histogram(idx, bins=bin_edges, weights=marginal)
        bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2.0
        s = bin_weights.sum()
        bin_weights = bin_weights / s if s > 0 else bin_weights
        return bin_centers, bin_weights

    return {"rotational": to_histogram(rotational), "multiscale": to_histogram(multiscale)}


def full_pipeline(img_bgr: np.ndarray) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    cropped = segment_and_crop_fov(img_bgr)
    green = to_green_channel(cropped)
    enhanced = enhance_contrast(green)
    warped = log_polar_warp(enhanced)
    spectrum = fft_log_magnitude(warped)
    return marginal_histograms(spectrum)


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def build_patients_df() -> pd.DataFrame:
    train = pd.read_csv(EXISTING_FOLD_CSV / "train_features.csv")[["patient_id", "label"]]
    val = pd.read_csv(EXISTING_FOLD_CSV / "val_features.csv")[["patient_id", "label"]]
    labels = pd.concat([train, val], ignore_index=True)
    manifest = pd.read_csv(MANIFEST_PATH)
    valid = manifest[manifest["status"] == "VALID"][["patient_id"]]
    merged = labels.merge(valid, on="patient_id", how="inner")
    assert len(merged) == len(labels), "patient id mismatch"
    return merged


def main():
    if CACHE_PATH.exists():
        log(f"Cache already exists at {CACHE_PATH}; skipping.")
        return

    patients_df = build_patients_df()
    log(f"Patient universe: {len(patients_df)} ({(patients_df['label'] == 0).sum()} Normal, "
        f"{(patients_df['label'] == 1).sum()} Abnormal)")

    histograms: Dict[str, Dict[str, Dict[str, Tuple[np.ndarray, np.ndarray]]]] = {}
    for i, row in patients_df.iterrows():
        pid = row["patient_id"]
        histograms[pid] = {}
        for view in VIEWS:
            img_path = RAW_FUNDUS_DIR / pid / "original" / f"{view}.png"
            img_bgr = cv2.imread(str(img_path))
            if img_bgr is None:
                raise FileNotFoundError(f"Could not read {img_path}")
            histograms[pid][view] = full_pipeline(img_bgr)
        if (i + 1) % 20 == 0:
            log(f"  ... {i + 1}/{len(patients_df)} patients processed")

    with open(CACHE_PATH, "wb") as f:
        pickle.dump({"views": list(VIEWS), "bands": ["rotational", "multiscale"], "histograms": histograms}, f)
    log(f"Cached -> {CACHE_PATH}")
    log("=== Log-polar FFT+EMD preprocessing complete ===")


if __name__ == "__main__":
    main()
