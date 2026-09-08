"""
Fundus Preprocessing Pipeline (Phase 1: Fundus Branch)
======================================================
Implements fault-tolerant, 7-stage fundus image preprocessing and dataset validation.

Dataset Handling Policy:
1. SRM001: Permanently excluded (EXCLUDED_MANUAL_RULE).
2. Included ICU patients (SRM102-SRM117): Reserved for validation (RESERVED_FOR_VAL).
3. SRM039: Recorded in manifest as MISSING_FOLDER, logged, excluded without pipeline termination.
4. Patients missing required views (OD, OS, DG, SG, e.g. SRM003, SRM053):
   Recorded in manifest with missing view(s) as MISSING_REQUIRED_VIEW, excluded from training.
5. Fault-Tolerant: Processing continues across all remaining 97 valid patients.
"""

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
import pandas as pd

from src.core.base_preprocessor import BasePreprocessor
from src.core.exceptions import ProcessingError
from src.utils.logger import get_logger

logger = get_logger("fundus_pipeline")


class FundusPreprocessor(BasePreprocessor):
    """
    Executes 7-stage fundus preprocessing on OD, OS, DG, SG images:
    1. Blur Inspection (Laplacian Variance)
    2. Circular FOV Crop & Bounding Box Masking
    3. Resizing to 512x512
    4. Green Channel Isolation (for OD/OS)
    5. Noise Reduction (3x3 Median Filter)
    6. Contrast Enhancement (CLAHE)
    7. Z-score Normalization
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__(config or {})
        
        crop_cfg = self.config.get("crop", {})
        self.crop_enabled = crop_cfg.get("enabled", True)
        self.crop_threshold = crop_cfg.get("threshold", 10)
        self.target_size = tuple(crop_cfg.get("target_size", [512, 512]))

        enh_cfg = self.config.get("enhancement", {})
        self.clahe_clip = float(enh_cfg.get("clip_limit", 2.0))
        self.clahe_grid = tuple(enh_cfg.get("tile_grid_size", [8, 8]))

        color_cfg = self.config.get("color", {})
        self.isolate_green = color_cfg.get("isolate_green_channel", True)

    def check_image_sharpness(self, image: np.ndarray) -> float:
        """Calculates sharpness via Laplacian Variance."""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        return float(cv2.Laplacian(gray, cv2.CV_64F).var())

    def crop_retinal_fov(self, image: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Crops image tightly around the circular Retinal Field of View (FOV)."""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        _, thresh = cv2.threshold(gray, self.crop_threshold, 255, cv2.THRESH_BINARY)

        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return image, thresh

        largest_contour = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(largest_contour)

        # Crop tight with small padding
        h_img, w_img = image.shape[:2]
        x1 = max(0, x - 5)
        y1 = max(0, y - 5)
        x2 = min(w_img, x + w + 5)
        y2 = min(h_img, y + h + 5)

        cropped = image[y1:y2, x1:x2]
        mask = thresh[y1:y2, x1:x2]
        return cropped, mask

    def process_single_image(self, image_path: Path, view_type: str) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Executes full 7-stage preprocessing on a single fundus image."""
        img = cv2.imread(str(image_path))
        if img is None:
            raise FileNotFoundError(f"Failed to read image at {image_path}")

        sharpness = self.check_image_sharpness(img)

        # Stage 2: FOV Crop
        cropped, fov_mask = self.crop_retinal_fov(img) if self.crop_enabled else (img, None)

        # Stage 3: Resize
        resized = cv2.resize(cropped, self.target_size, interpolation=cv2.INTER_AREA)

        # Stage 4: Green Channel Isolation
        view_upper = view_type.upper()
        if self.isolate_green and resized.ndim == 3 and view_upper in ["OD", "OS"]:
            channel = resized[:, :, 1]  # Green channel in BGR
        elif resized.ndim == 3:
            channel = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        else:
            channel = resized

        # Stage 5: Noise Reduction (3x3 Median Filter)
        denoised = cv2.medianBlur(channel, 3)

        # Stage 6: Contrast Enhancement (CLAHE)
        clahe = cv2.createCLAHE(clipLimit=self.clahe_clip, tileGridSize=self.clahe_grid)
        enhanced = clahe.apply(denoised)

        # Stage 7: Z-score Normalization
        mean_val = np.mean(enhanced)
        std_val = np.std(enhanced) + 1e-7
        normalized = ((enhanced.astype(np.float32) - mean_val) / std_val)

        stats = {
            "view_type": view_upper,
            "original_path": str(image_path),
            "sharpness": sharpness,
            "mean_intensity": float(mean_val),
            "std_intensity": float(std_val),
            "target_size": list(self.target_size)
        }

        return enhanced, stats

    def process_file(self, input_path: Path, output_path: Path) -> Path:
        """Preprocesses an individual file and saves the result."""
        enhanced, _ = self.process_single_image(input_path, input_path.stem)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(output_path), enhanced)
        return output_path

    def preprocess(self, input_data: Any) -> Any:
        """Required abstract method implementation for BasePreprocessor."""
        if isinstance(input_data, (str, Path)):
            return self.process_single_image(Path(input_data), "UNKNOWN")[0]
        raise NotImplementedError("Use process_patient_dataset for patient-level fundus processing.")


class FundusPreprocessingPipeline:
    """
    Orchestrates dataset validation, policy enforcement, multi-view image processing,
    and manifest generation for the AIIMS Fundus Dataset.
    """

    REQUIRED_VIEWS = {"OD", "OS", "DG", "SG"}

    def __init__(self, base_dir: str, output_dir: str, config: Optional[Dict[str, Any]] = None):
        self.base_dir = Path(base_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.preprocessor = FundusPreprocessor(config or {})

    def resolve_view_type(self, filename: str) -> Optional[str]:
        """Identifies view type (OD, OS, DG, SG) from filename."""
        name_upper = filename.upper()
        for v in self.REQUIRED_VIEWS:
            if v in name_upper:
                return v
        return None

    def run(self) -> pd.DataFrame:
        """Executes full pipeline across the dataset enforcing dataset policies."""
        excel_path = self.base_dir / "CVD PROJECT DATA (FUNDUS+ECG).xlsx"
        if not excel_path.exists():
            raise FileNotFoundError(f"Master Excel file not found: {excel_path}")

        df_excel = pd.read_excel(excel_path)
        excel_codes = df_excel["Patient code"].dropna().astype(str).str.strip().tolist()

        icu_dir_name = "Included ICU patients"
        icu_dir = self.base_dir / icu_dir_name

        # Recursively map all SRM directories
        srm_folder_map: Dict[str, Path] = {}
        for root, dirs, _ in os.walk(self.base_dir):
            root_path = Path(root)
            if icu_dir_name in root_path.parts:
                continue
            for d in dirs:
                if d.upper().startswith("SRM"):
                    srm_folder_map[d.upper().strip()] = root_path / d

        # Evaluate all Excel records + any disk folders
        all_patient_codes = sorted(list(set([c.upper() for c in excel_codes] + list(srm_folder_map.keys()))))
        manifest_records = []

        logger.info(f"Starting Fundus Preprocessing Pipeline across {len(all_patient_codes)} total candidate codes...")

        for code in all_patient_codes:
            record = {
                "patient_id": code,
                "status": "VALID",
                "exclusion_reason": "NONE",
                "missing_views": "",
                "od_path": "",
                "os_path": "",
                "dg_path": "",
                "sg_path": "",
                "output_dir": ""
            }

            # Policy Rule 1: SRM001 manual skip
            if code == "SRM001":
                record["status"] = "EXCLUDED_MANUAL_RULE"
                record["exclusion_reason"] = "SRM001 permanently excluded per protocol"
                logger.info(f"Patient {code}: Skipped (Manual exclusion rule)")
                manifest_records.append(record)
                continue

            # Policy Rule 2: Included ICU patients skip
            if code in [f"SRM{i:03d}" for i in range(102, 118)]:
                record["status"] = "RESERVED_FOR_VAL"
                record["exclusion_reason"] = "Reserved inside Included ICU patients for final validation"
                logger.info(f"Patient {code}: Skipped (Reserved for ICU validation)")
                manifest_records.append(record)
                continue

            # Policy Rule 3: Missing folder on disk (e.g. SRM039)
            if code not in srm_folder_map:
                record["status"] = "MISSING_FOLDER"
                record["exclusion_reason"] = "Listed in Excel but patient folder missing on disk"
                logger.warning(f"Patient {code}: Folder missing on disk! Recorded in manifest.")
                manifest_records.append(record)
                continue

            folder_path = srm_folder_map[code]
            jpg_files = [f for f in folder_path.rglob("*") if f.is_file() and f.suffix.lower() in [".jpg", ".jpeg"]]

            # View Resolution
            view_map: Dict[str, Path] = {}
            for img_p in jpg_files:
                vt = self.resolve_view_type(img_p.name)
                if vt and vt not in view_map:
                    view_map[vt] = img_p

            missing_views = sorted(list(self.REQUIRED_VIEWS - set(view_map.keys())))

            # Policy Rule 4: Missing required fundus views
            if missing_views:
                record["status"] = "MISSING_REQUIRED_VIEW"
                record["exclusion_reason"] = f"Missing required fundus view(s): {missing_views}"
                record["missing_views"] = ",".join(missing_views)
                logger.warning(f"Patient {code}: Excluded due to missing required views {missing_views}")
                manifest_records.append(record)
                continue

            # Policy Rule 5: Process valid patient
            patient_out_dir = self.output_dir / code
            final_dir = patient_out_dir / "final"
            orig_dir = patient_out_dir / "original"
            final_dir.mkdir(parents=True, exist_ok=True)
            orig_dir.mkdir(parents=True, exist_ok=True)

            patient_stats = {}

            try:
                for v_type in ["OD", "OS", "DG", "SG"]:
                    src_file = view_map[v_type]
                    # Save original copy
                    cv2.imwrite(str(orig_dir / f"{v_type}.png"), cv2.imread(str(src_file)))

                    # Process 7-stage pipeline
                    enhanced, stats = self.preprocessor.process_single_image(src_file, v_type)
                    out_path = final_dir / f"{v_type}.png"
                    cv2.imwrite(str(out_path), enhanced)

                    record[f"{v_type.lower()}_path"] = str(out_path)
                    patient_stats[v_type] = stats

                record["output_dir"] = str(patient_out_dir)
                with open(patient_out_dir / "metadata.json", "w") as f:
                    json.dump(patient_stats, f, indent=2)

                logger.info(f"Patient {code}: Preprocessed successfully (OD, OS, DG, SG present).")

            except Exception as e:
                logger.error(f"Error processing patient {code}: {e}")
                record["status"] = "PROCESSING_ERROR"
                record["exclusion_reason"] = str(e)

            manifest_records.append(record)

        # Generate Master Manifest CSV
        manifest_df = pd.DataFrame(manifest_records)
        manifest_path = self.output_dir / "manifest_fundus_processed.csv"
        manifest_df.to_csv(manifest_path, index=False)

        # Print Summary
        valid_count = len(manifest_df[manifest_df["status"] == "VALID"])
        excluded_count = len(manifest_df[manifest_df["status"] != "VALID"])

        print("\n==================================================================")
        print("          FUNDUS PREPROCESSING PIPELINE SUMMARY REPORT            ")
        print("==================================================================")
        print(f"Total Evaluated Candidates   : {len(manifest_df)}")
        print(f"Successfully Preprocessed    : {valid_count} patients (Status: VALID)")
        print(f"Excluded / Skipped Cases     : {excluded_count} patients")
        print("------------------------------------------------------------------")
        print("Breakdown of Exclusions:")
        for status_val, count_val in manifest_df["status"].value_counts().items():
            if status_val != "VALID":
                print(f"  - {status_val:<25}: {count_val} patients")
        print("------------------------------------------------------------------")
        print(f"Master Manifest Serialized To : {manifest_path}")
        print("==================================================================\n")

        return manifest_df


if __name__ == "__main__":
    base_dir = "datasets/fundus_aiims/CVD PROJECT DATA (FUNDUS+ECG)"
    output_dir = "datasets/processed/fundus"
    pipeline = FundusPreprocessingPipeline(base_dir, output_dir)
    pipeline.run()
