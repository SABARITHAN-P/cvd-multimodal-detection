"""
Pipeline Step 03: Echocardiography Video Preprocessing
======================================================
1. Reads paired DICOM multi-frame cine loops.
2. Extracts ordered temporal frames across the cardiac cycle.
3. Applies sector cone masking to remove vendor UI text/ECG overlays.
4. Caches ordered frames to `data/interim/preprocessed_echo_frames/<patient_id>/`.
Pipeline Step 03: Echocardiography DICOM Preprocessing (Module 3B)
==================================================================
1. Reads patient mapping from data/processed/manifest.csv.
2. Identifies matching ultrasound DICOM cine loops (ignoring SR reports).
3. Extracts chronological frames across cardiac cycles.
4. Detects and masks the acoustic ultrasound sector cone (eliminating UI text/calipers).
5. Normalizes frames (256x256, bilateral denoising).
6. Saves multi-tiered intermediate representations for visual inspection:
   - processed/echo/raw_frames/<patient_id>/
   - processed/echo/masked_frames/<patient_id>/
   - processed/echo/normalized/<patient_id>/
   - processed/echo/final/<patient_id>/
Manifest-driven batch processor for Echocardiography DICOM studies:
1. Reads data/processed/manifest.csv and filters patients where Has_Echo == True.
2. Identifies all DICOM files for each patient (cine loops, still images, SR reports).
3. Processes EVERY cine loop (cine_01, cine_02...) extracting chronological frames.
4. Preprocesses single-frame ultrasound images under still/.
5. Preserves SR report metadata without image processing.
6. Eliminates ultrasound UI calipers and vendor text via temporal MIP sector masking.
7. Normalizes frames (256x256, bilateral denoising) and saves intermediate stages.

Usage:
    python pipelines/03_preprocess_echo.py
"""

from pathlib import Path
import shutil
import pandas as pd
import pydicom
from tqdm import tqdm

from cvd_framework.preprocessing.echo.echo_pipeline import EchoPreprocessor
from cvd_framework.utils.config_parser import load_yaml_config
from cvd_framework.utils.logger import get_logger

logger = get_logger("03_preprocess_echo")


def find_best_ultrasound_dicom(dicom_files: list, dicom_dir: Path) -> Path:
    """
    Selects the primary cine-loop (highest frame count) for a patient,
    strictly rejecting SR files.
    """
    candidates = []
    for fname in dicom_files:
        fpath = dicom_dir / fname
        if not fpath.exists():
            continue
        try:
            ds = pydicom.dcmread(str(fpath), stop_before_pixels=True, force=True)
            modality = str(getattr(ds, "Modality", "")).strip()
            if modality == "SR":
                continue  # Reject Structured Reports
            frames = int(getattr(ds, "NumberOfFrames", 1))
            candidates.append((frames, fpath))
        except Exception:
            continue

    if not candidates:
        return None

    # Sort descending by frame count (prioritize cine loop over static image)
    candidates.sort(key=lambda x: x[0], reverse=True)
    return candidates[0][1]


def main():
    print("[Pipeline 03] Running Echo preprocessing (Frame extraction + Sector masking)...")
    prep_config = load_yaml_config("configs/preprocessing/echo_prep.yaml")
    ds_config = load_yaml_config("configs/datasets/icu_dataset.yaml")
    manifest_path = Path("data/processed/manifest.csv")

    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Manifest file not found: {manifest_path.resolve()}. "
            "Please execute pipelines/01_resolve_and_ingest.py first."
        )

    manifest_df = pd.read_csv(manifest_path)
    dicom_dir = Path(ds_config["paths"]["dicom_root_dir"])
    output_base_dir = Path("data/processed/echo")

    # Filter patients with available Echo data
    echo_patients = manifest_df[manifest_df["Has_Echo"] == True]

    print("\n" + "=" * 55)
    print("    MODULE 3B: MANIFEST-DRIVEN ECHO PREPROCESSING   ")
    print("=" * 55)
    print(f"Manifest Source  : {manifest_path.resolve()}")
    print(f"DICOM Directory  : {dicom_dir.resolve()}")
    print(f"Output Directory : {output_base_dir.resolve()}")
    print(f"Target Size      : {prep_config.get('normalization', {}).get('target_size', [256, 256])}")
    print(f"Sector Masking   : {prep_config.get('masking', {}).get('sector_cone_only', True)}")
    print(f"Eligible Patients: {len(echo_patients)} / {len(manifest_df)}")
    print("=" * 55 + "\n")

    preprocessor = EchoPreprocessor(prep_config)
    total_cine_loops = 0
    total_frames_extracted = 0
    total_still_images = 0
    patient_summaries = []

    for _, row in tqdm(echo_patients.iterrows(), total=len(echo_patients), desc="Echo Preprocessing"):
        patient_id = str(row["PatientID"])
        echo_files_str = str(row.get("Echo_Files", ""))
        file_names = [f.strip() for f in echo_files_str.split(";") if f.strip()]

        dicom_paths = [dicom_dir / fname for fname in file_names if (dicom_dir / fname).exists()]
        if not dicom_paths:
            logger.warning(f"No valid DICOM files resolved for patient {patient_id}")
            continue

        meta = preprocessor.process_patient_dicoms(
            patient_id=patient_id,
            dicom_paths=dicom_paths,
            output_base_dir=output_base_dir
        )

        n_cine = meta["cine_loops_count"]
        n_still = meta["still_images_count"]
        frames_in_patient = sum(c["frames_extracted"] for c in meta["cine_loops"])

        total_cine_loops += n_cine
        total_frames_extracted += frames_in_patient
        total_still_images += n_still

        patient_summaries.append({
            "patient_id": patient_id,
            "cines": n_cine,
            "frames": frames_in_patient,
            "stills": n_still,
            "sr": meta["structured_reports_count"]
        })

    print("\n" + "=" * 55)
    print("        ECHO PREPROCESSING EXECUTION SUMMARY        ")
    print("=" * 55)
    for s in patient_summaries:
        print(f"[OK] {s['patient_id']:<7} | Cine Loops: {s['cines']:<2} (Total Frames: {s['frames']:<3}) | "
              f"Stills: {s['stills']:<2} | SR Reports: {s['sr']:<2}")

    print("=" * 55)
    print(f"Processed {len(patient_summaries)} patients.")
    print(f"Total Cine Loops Extracted : {total_cine_loops} ({total_frames_extracted} total frames)")
    print(f"Total Still Images Handled : {total_still_images}")
    print(f"Outputs organized in: {output_base_dir.resolve()}/<PatientID>/...\n")


if __name__ == "__main__":
    main()

