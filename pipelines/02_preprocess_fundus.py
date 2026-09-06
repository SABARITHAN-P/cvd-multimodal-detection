"""
Pipeline Step 02: Fundus Image Preprocessing
============================================
1. Loads raw Fundus JPGs from data/processed/icu_manifest.csv.
2. Applies Circular ROI cropping to eliminate peripheral margins.
3. Isolates high-contrast vascular green channel.
4. Applies CLAHE enhancement and caches output to `data/interim/preprocessed_fundus/`.
Pipeline Step 02: Fundus Image Preprocessing (Module 3A)
========================================================
1. Scans ICU patient folders (SRM102-SRM117) for retinal fundus images.
2. Applies Circular ROI auto-cropping to eliminate black peripheral margins.
3. Extracts optical green channel for maximum vascular contrast.
4. Applies CLAHE enhancement to equalize illumination.
5. Saves multi-tiered intermediate representations for research visual audit:
   - processed/fundus/original/
   - processed/fundus/roi_crop/
   - processed/fundus/green_channel/
   - processed/fundus/clahe/
   - processed/fundus/final/
Manifest-driven batch processor for Fundus retinal images:
1. Reads data/processed/manifest.csv and filters patients where Has_Fundus == True.
2. Detects and processes EVERY available fundus image per patient (OD, OS, follow-ups).
3. Applies circular ROI cropping, green-channel isolation, and CLAHE.
4. Preserves eye laterality (OD/OS) and metadata in metadata.json per patient.
5. Saves multi-tiered intermediate representations:
   processed/fundus/<PatientID>/{original, roi, green, clahe, final}/

Usage:
    python pipelines/02_preprocess_fundus.py
"""

from pathlib import Path
import shutil
import pandas as pd
from tqdm import tqdm

from cvd_framework.preprocessing.fundus.fundus_pipeline import FundusPreprocessor
from cvd_framework.utils.config_parser import load_yaml_config
from cvd_framework.utils.logger import get_logger

logger = get_logger("02_preprocess_fundus")


def main():
    print("[Pipeline 02] Running Fundus preprocessing (ROI Crop + CLAHE)...")
    prep_config = load_yaml_config("configs/preprocessing/fundus_prep.yaml")
    ds_config = load_yaml_config("configs/datasets/icu_dataset.yaml")
    manifest_path = Path("data/processed/manifest.csv")

    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Manifest file not found: {manifest_path.resolve()}. "
            "Please execute pipelines/01_resolve_and_ingest.py first."
        )

    manifest_df = pd.read_csv(manifest_path)
    output_base_dir = Path("data/processed/fundus")

    # Filter patients with available fundus data
    fundus_patients = manifest_df[manifest_df["Has_Fundus"] == True]

    print("\n" + "=" * 55)
    print("   MODULE 3A: MANIFEST-DRIVEN FUNDUS PREPROCESSING   ")
    print("=" * 55)
    print(f"Manifest Source  : {manifest_path.resolve()}")
    print(f"Output Directory : {output_base_dir.resolve()}")
    print(f"Target Size      : {prep_config.get('crop', {}).get('target_size', [512, 512])}")
    print(f"CLAHE Clip Limit : {prep_config.get('enhancement', {}).get('clip_limit', 2.0)}")
    print(f"Eligible Patients: {len(fundus_patients)} / {len(manifest_df)}")
    print("=" * 55 + "\n")

    preprocessor = FundusPreprocessor(prep_config)
    total_images_processed = 0
    patient_summaries = []

    for _, row in tqdm(fundus_patients.iterrows(), total=len(fundus_patients), desc="Fundus Preprocessing"):
        patient_id = str(row["PatientID"])
        paths_str = str(row.get("Fundus_Paths", ""))
        image_paths = [Path(p.strip()) for p in paths_str.split(";") if p.strip()]

        if not image_paths:
            logger.warning(f"No fundus image paths listed for patient {patient_id}")
            continue

        res_list = preprocessor.process_patient_images(
            patient_id=patient_id,
            image_paths=image_paths,
            output_base_dir=output_base_dir
        )

        total_images_processed += len(res_list)
        patient_summaries.append({
            "patient_id": patient_id,
            "images_count": len(res_list),
            "eyes": [r["eye_laterality"] for r in res_list]
        })

    print("\n" + "=" * 55)
    print("      FUNDUS PREPROCESSING EXECUTION SUMMARY      ")
    print("=" * 55)
    for s in patient_summaries:
        print(f"[OK] {s['patient_id']:<7} | Images Processed: {s['images_count']:<2} | Eyes: {s['eyes']}")

    print("=" * 55)
    print(f"Successfully processed {total_images_processed} images across {len(patient_summaries)} patients.")
    print(f"Outputs organized in: {output_base_dir.resolve()}/<PatientID>/...\n")


if __name__ == "__main__":
    main()

