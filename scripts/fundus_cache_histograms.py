"""
Fundus Band-Histogram Cache Builder (NEW experiment support script)
=====================================================================
Loads each patient's fundus images and computes their 2D-FFT radial-band
histograms EXACTLY ONCE per representation (Baseline/RGB), reusing the
existing, unmodified `src.evaluation.ors_emd` histogram machinery. This
decouples the (slow, image-I/O-bound) histogram computation from the
(fast, pure-numeric) per-fold feature engineering that follows -- the
frozen `run_cv_feature_extraction` pipeline reloads images on every fold,
which is correct but far slower than necessary when many fold-level
feature variants need to be derived from the same underlying images.

Does not alter, duplicate the logic of, or touch the frozen 12-D Baseline
feature-extraction pipeline (src/feature_extraction/fundus/) -- this script
only caches histograms for the NEW Fundus experimentation search.
"""
import pickle
import sys
from pathlib import Path

import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.ors_emd import (
    baseline_view_paths,
    compute_all_histograms,
    rgb_view_paths,
)
from src.feature_extraction.fundus.feature_vector import DEFAULT_VIEWS as BASELINE_VIEWS
from src.feature_extraction.fundus.rgb_channel_materializer import (
    materialize_dataset_rgb_channels,
    rgb_pseudo_views,
)

MANIFEST_PATH = REPO_ROOT / "datasets/processed/fundus/manifest_fundus_processed.csv"
FUNDUS_RGB_DIR = REPO_ROOT / "datasets/processed/fundus_rgb"
EXISTING_FOLD_CSV = REPO_ROOT / "outputs/features/fundus/repeat_0/fold_0"
CACHE_DIR = REPO_ROOT / "outputs/fundus_search_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

BANDS_CONFIG = yaml.safe_load(open(REPO_ROOT / "configs/features/fundus_features.yaml"))["frequency_bands"]


def log(msg: str) -> None:
    print(f"[fundus_cache] {msg}", flush=True)


def build_patients_df() -> pd.DataFrame:
    train = pd.read_csv(EXISTING_FOLD_CSV / "train_features.csv")[["patient_id", "label"]]
    val = pd.read_csv(EXISTING_FOLD_CSV / "val_features.csv")[["patient_id", "label"]]
    labels = pd.concat([train, val], ignore_index=True)
    manifest = pd.read_csv(MANIFEST_PATH)
    valid = manifest[manifest["status"] == "VALID"]
    merged = labels.merge(valid, on="patient_id", how="inner")
    assert len(merged) == len(labels), "patient id mismatch between fold CSVs and manifest"
    return merged


def cache_baseline(patients_df: pd.DataFrame) -> None:
    out_path = CACHE_DIR / "baseline_histograms.pkl"
    if out_path.exists():
        log(f"Baseline histogram cache already exists at {out_path}; skipping.")
        return
    log(f"Loading Baseline images and computing band histograms for {len(patients_df)} patients ...")
    view_paths = baseline_view_paths(patients_df, "")
    histograms = compute_all_histograms(view_paths, BANDS_CONFIG, BASELINE_VIEWS)
    with open(out_path, "wb") as f:
        pickle.dump({"views": list(BASELINE_VIEWS), "bands": [b["name"] for b in BANDS_CONFIG], "histograms": histograms}, f)
    log(f"Cached Baseline histograms -> {out_path}")


def cache_rgb(patients_df: pd.DataFrame) -> None:
    out_path = CACHE_DIR / "rgb_histograms.pkl"
    if out_path.exists():
        log(f"RGB histogram cache already exists at {out_path}; skipping.")
        return
    if not FUNDUS_RGB_DIR.exists() or len(list(FUNDUS_RGB_DIR.iterdir())) < len(patients_df):
        log(f"Materializing RGB pseudo-views for {len(patients_df)} patients -> {FUNDUS_RGB_DIR} ...")
        manifest = pd.read_csv(MANIFEST_PATH)
        valid = manifest[manifest["status"] == "VALID"]
        materialize_dataset_rgb_channels(valid, FUNDUS_RGB_DIR)
    log(f"Loading RGB pseudo-view images and computing band histograms for {len(patients_df)} patients ...")
    rgb_views = rgb_pseudo_views()
    view_paths = rgb_view_paths(patients_df, FUNDUS_RGB_DIR)
    histograms = compute_all_histograms(view_paths, BANDS_CONFIG, rgb_views)
    with open(out_path, "wb") as f:
        pickle.dump({"views": rgb_views, "bands": [b["name"] for b in BANDS_CONFIG], "histograms": histograms}, f)
    log(f"Cached RGB histograms -> {out_path}")


def main():
    patients_df = build_patients_df()
    log(f"Patient universe: {len(patients_df)} ({(patients_df['label'] == 0).sum()} Normal, "
        f"{(patients_df['label'] == 1).sum()} Abnormal)")
    cache_baseline(patients_df)
    cache_rgb(patients_df)
    log("=== Histogram caching complete ===")


if __name__ == "__main__":
    main()
