"""
Fresh OD/OS-Only Fundus Preprocessing + FFT/EMD Feature Caching
=====================================================================
NEW, SEPARATE experimental study -- per explicit user request, this does
NOT reuse the frozen project's Fundus preprocessing (FundusPreprocessor's
crop_retinal_fov, rgb_channel_materializer's per-channel CLAHE, or any
cached histogram/feature/image artifact from earlier experiments in this
session). Every preprocessing and feature-extraction function below is a
fresh, independent implementation, applied to the raw original OD/OS color
images only (datasets/processed/fundus/<patient>/original/{OD,OS}.png --
the rawest color images available in this dataset; DG/SG and the frozen
"final" single-channel images are never read here).

Preprocessing pipeline (medically-motivated, classical, no learned
components):
  1. FOV segmentation: Otsu-threshold the grayscale image, find the largest
     connected foreground contour, fit its minimal enclosing circle, crop
     to a square bounding that circle, mask pixels outside the circle to
     black (removes the camera vignette / black border, which otherwise
     contaminates the FFT with a sharp circular edge artifact).
  2. Resize to a fixed 512x512 canvas.
  3. [optional, "enhanced" variant only] Illumination correction: divide
     by a heavily Gaussian-blurred copy of itself (classic retinal
     background-flattening technique -- corrects the typical center-bright,
     edge-dark vignetting of fundus photography) -- applied per-channel.
  4. [optional, "enhanced" variant only] Denoise: median blur.
  5. [optional, "enhanced" variant only] Contrast enhancement: CLAHE.
  6. Representation extraction: grayscale (standard luminance), green
     channel alone (classic retinal-vessel-contrast channel), or RGB (3
     channels kept separate) -- each channel becomes its own "view" for
     the FFT/EMD stage, exactly as the project's existing Baseline/RGB
     representations already do, but starting from this fresh
     preprocessing instead.

Feature extraction (fresh implementation, same mathematical family as the
project's existing FFT+EMD methodology, independently coded here):
  7. 2D FFT -> fftshift -> log-magnitude spectrum, normalized to sum 1
     (so it can be treated as a probability distribution over radius).
  8. Partition into N equal-width radial bands (both N=3 and N=5 are
     cached, to let the search explore band-count as a free parameter).
  9. Each band becomes one (bin_centers, bin_weights) histogram -- the EMD
     ground distribution, exactly as in the project's existing methodology,
     but computed here from fresh preprocessing.

All 97 patients x 2 views (OD, OS) x 2 preprocessing variants (minimal,
enhanced) x 3 representations (grayscale, green, rgb) are preprocessed and
FFT-transformed ONCE and cached to outputs/fundus_odos_fresh_cache/, so the
downstream classifier search (fundus_odos_fresh_search.py) never re-touches
an image.
"""
import pickle
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

RAW_FUNDUS_DIR = REPO_ROOT / "datasets/processed/fundus"
MANIFEST_PATH = RAW_FUNDUS_DIR / "manifest_fundus_processed.csv"
EXISTING_FOLD_CSV = REPO_ROOT / "outputs/features/fundus/repeat_0/fold_0"
CACHE_DIR = REPO_ROOT / "outputs/fundus_odos_fresh_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

CANVAS_SIZE = 512
BAND_COUNTS = (3, 5)
BINS_PER_BAND = 30
VIEWS = ("OD", "OS")
PREPROCESS_VARIANTS = ("minimal", "enhanced")
REPRESENTATIONS = ("grayscale", "green", "rgb")


def log(msg: str) -> None:
    print(f"[fundus_odos_fresh_prep] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Step 1-2: FOV segmentation + crop
# ---------------------------------------------------------------------------

def segment_and_crop_fov(img_bgr: np.ndarray, canvas_size: int = CANVAS_SIZE) -> np.ndarray:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 10, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError("No foreground contour found; image may be entirely black")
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
# Steps 3-5: optional illumination correction / denoise / contrast enhance
# ---------------------------------------------------------------------------

def correct_illumination(channel: np.ndarray, sigma_frac: float = 0.1) -> np.ndarray:
    channel_f = channel.astype(np.float32)
    sigma = max(1.0, channel.shape[0] * sigma_frac)
    background = cv2.GaussianBlur(channel_f, (0, 0), sigmaX=sigma)
    corrected = (channel_f / (background + 1.0)) * np.mean(background)
    return np.clip(corrected, 0, 255).astype(np.uint8)


def denoise(channel: np.ndarray) -> np.ndarray:
    return cv2.medianBlur(channel, 3)


def enhance_contrast(channel: np.ndarray) -> np.ndarray:
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(channel)


def apply_preprocess_variant(channel: np.ndarray, variant: str) -> np.ndarray:
    if variant == "minimal":
        return channel
    if variant == "enhanced":
        c = correct_illumination(channel)
        c = denoise(c)
        c = enhance_contrast(c)
        return c
    raise ValueError(f"Unknown preprocess variant: {variant}")


# ---------------------------------------------------------------------------
# Step 6: representation extraction -> list of single-channel images
# ---------------------------------------------------------------------------

def extract_channels(img_bgr_cropped: np.ndarray, representation: str) -> Dict[str, np.ndarray]:
    if representation == "grayscale":
        gray = cv2.cvtColor(img_bgr_cropped, cv2.COLOR_BGR2GRAY)
        return {"gray": gray}
    if representation == "green":
        return {"green": img_bgr_cropped[:, :, 1]}  # BGR order: index 1 = Green
    if representation == "rgb":
        b, g, r = cv2.split(img_bgr_cropped)
        return {"R": r, "G": g, "B": b}
    raise ValueError(f"Unknown representation: {representation}")


# ---------------------------------------------------------------------------
# Steps 7-9: FFT -> log-magnitude -> radial band histograms
# ---------------------------------------------------------------------------

def fft_log_magnitude(channel: np.ndarray) -> np.ndarray:
    f = np.fft.fft2(channel.astype(np.float64))
    fshift = np.fft.fftshift(f)
    magnitude = np.log1p(np.abs(fshift))
    total = magnitude.sum()
    if total <= 0:
        raise ValueError("Degenerate (all-zero) spectrum")
    return magnitude / total


def _radial_grid(shape: Tuple[int, int]) -> np.ndarray:
    h, w = shape
    cy, cx = h / 2.0, w / 2.0
    y, x = np.ogrid[:h, :w]
    r = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
    r_max = min(h, w) / 2.0
    return np.clip(r / r_max, 0.0, 1.0)


def radial_band_histograms(spectrum: np.ndarray, n_bands: int, bins_per_band: int = BINS_PER_BAND) -> List[Tuple[np.ndarray, np.ndarray]]:
    r_grid = _radial_grid(spectrum.shape)
    edges = np.linspace(0.0, 1.0, n_bands + 1)
    histograms = []
    for i in range(n_bands):
        r_min, r_max = edges[i], edges[i + 1]
        band_mask = (r_grid >= r_min) & (r_grid <= r_max if i == n_bands - 1 else r_grid < r_max)
        r_vals = r_grid[band_mask]
        weights = spectrum[band_mask]
        if weights.sum() <= 0 or len(r_vals) == 0:
            raise ValueError(f"Empty radial band {i} (r in [{r_min},{r_max}))")
        bin_edges = np.linspace(r_min, r_max, bins_per_band + 1)
        bin_weights, _ = np.histogram(r_vals, bins=bin_edges, weights=weights)
        bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2.0
        bin_weights = bin_weights / bin_weights.sum() if bin_weights.sum() > 0 else bin_weights
        histograms.append((bin_centers, bin_weights))
    return histograms


# ---------------------------------------------------------------------------
# Orchestration: build patient universe, preprocess + cache everything once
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
    patients_df = build_patients_df()
    log(f"Patient universe: {len(patients_df)} ({(patients_df['label'] == 0).sum()} Normal, "
        f"{(patients_df['label'] == 1).sum()} Abnormal)")

    for preprocess_variant in PREPROCESS_VARIANTS:
        for representation in REPRESENTATIONS:
            cache_path = CACHE_DIR / f"{preprocess_variant}_{representation}.pkl"
            if cache_path.exists():
                log(f"Already cached: {cache_path.name}; skipping.")
                continue

            log(f"Processing variant={preprocess_variant} representation={representation} ...")
            # histograms[patient_id][view_channel_key][n_bands] = list of (centers, weights)
            histograms: Dict[str, Dict[str, Dict[int, list]]] = {}

            for _, row in patients_df.iterrows():
                pid = row["patient_id"]
                histograms[pid] = {}
                for view in VIEWS:
                    img_path = RAW_FUNDUS_DIR / pid / "original" / f"{view}.png"
                    img_bgr = cv2.imread(str(img_path))
                    if img_bgr is None:
                        raise FileNotFoundError(f"Could not read {img_path}")
                    cropped = segment_and_crop_fov(img_bgr)
                    channels = extract_channels(cropped, representation)
                    for channel_name, channel_img in channels.items():
                        processed = apply_preprocess_variant(channel_img, preprocess_variant)
                        spectrum = fft_log_magnitude(processed)
                        view_channel_key = f"{view}_{channel_name}"
                        histograms[pid][view_channel_key] = {
                            n_bands: radial_band_histograms(spectrum, n_bands) for n_bands in BAND_COUNTS
                        }

            view_channel_keys = sorted(next(iter(histograms.values())).keys())
            with open(cache_path, "wb") as f:
                pickle.dump({"view_channel_keys": view_channel_keys, "band_counts": list(BAND_COUNTS), "histograms": histograms}, f)
            log(f"Cached -> {cache_path} ({len(view_channel_keys)} view/channel keys: {view_channel_keys})")

    log("=== Fresh OD/OS preprocessing + caching complete ===")


if __name__ == "__main__":
    main()
