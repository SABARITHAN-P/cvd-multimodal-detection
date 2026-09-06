"""
Fundus Image Preprocessing Pipeline (Module 3A)
==============================================
Implements end-to-end retinal image enhancement:
1. Circular ROI Detection & Auto-Cropping
2. Optical Green-Channel Extraction (high vascular contrast)
3. CLAHE (Contrast Limited Adaptive Histogram Equalization)
4. Saves intermediate stages for visual research audit.
Implements scalable multi-image retinal enhancement per patient:
1. Multi-image detection: processes ALL images per patient (OD, OS, follow-ups).
2. Eye identification: parses OD (Right Eye), OS (Left Eye), and capture types.
3. Circular ROI Auto-Cropping: isolates retinal disk, eliminates black borders.
4. Optical Green-Channel Extraction: maximizes microvascular contrast.
5. CLAHE (Contrast Limited Adaptive Histogram Equalization).
6. Preserves image metadata in per-patient metadata.json.
7. Saves multi-tiered intermediate stages:
   processed/fundus/<PatientID>/{original, roi, green, clahe, final}/
"""

import json
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np

from cvd_framework.core.base_preprocessor import BasePreprocessor
from cvd_framework.utils.logger import get_logger

logger = get_logger("fundus_preprocessor")


class FundusPreprocessor(BasePreprocessor):
    """
    Standardized Fundus image preprocessing engine.
    Saves intermediate representations at every transformation stage.
    Scalable Fundus image preprocessing engine.
    Processes every available image for a patient without discarding any.
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__(config or {})
        crop_cfg = self.config.get("crop", {})
        self.crop_enabled = crop_cfg.get("enabled", True)
        self.crop_threshold = crop_cfg.get("threshold", 15)
        self.target_size = tuple(crop_cfg.get("target_size", [512, 512]))

        self.isolate_green = self.config.get("color", {}).get("isolate_green_channel", True)

        enh_cfg = self.config.get("enhancement", {})
        self.clahe_clip = enh_cfg.get("clip_limit", 2.0)
        self.clahe_grid = tuple(enh_cfg.get("tile_grid_size", [8, 8]))

    @staticmethod
    def detect_eye_laterality(filename: str) -> str:
        """
        Infers eye laterality and capture mode from clinical filename prefixes:
        - OD: Oculus Dexter (Right Eye color)
        - OS: Oculus Sinister (Left Eye color)
        - DG: Dexter Green (Right Eye red-free)
        - SG: Sinister Green (Left Eye red-free)
        """
        stem_upper = Path(filename).stem.upper()
        if stem_upper.startswith("OD"):
            return "OD_Right"
        elif stem_upper.startswith("OS"):
            return "OS_Left"
        elif stem_upper.startswith("DG"):
            return "DG_Right_RedFree"
        elif stem_upper.startswith("SG"):
            return "SG_Left_RedFree"
        elif "LEFT" in stem_upper:
            return "OS_Left"
        elif "RIGHT" in stem_upper:
            return "OD_Right"
        return "UNKNOWN"

    def crop_circular_roi(self, image: np.ndarray) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
        """
        Detects retinal disc boundary and crops out black background margins.
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
        _, thresh = cv2.threshold(gray, self.crop_threshold, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if contours:
            largest = max(contours, key=cv2.contourArea)
            x, y, w, h = cv2.boundingRect(largest)
            cropped = image[y:y+h, x:x+w]
            bbox = (x, y, w, h)
            bbox = (int(x), int(y), int(w), int(h))
        else:
            cropped = image
            bbox = (0, 0, image.shape[1], image.shape[0])
            bbox = (0, 0, int(image.shape[1]), int(image.shape[0]))

        resized = cv2.resize(cropped, self.target_size, interpolation=cv2.INTER_AREA)
        return resized, bbox

    def extract_green_channel(self, image: np.ndarray) -> np.ndarray:
        """
        Isolates the green channel (index 1 in BGR / RGB).
        Maximum optical absorption of hemoglobin occurs in green wavelengths.
        """
        if len(image.shape) == 3:
            return image[:, :, 1]
        return image

    def apply_clahe(self, gray_image: np.ndarray) -> np.ndarray:
        """
        Applies Contrast Limited Adaptive Histogram Equalization.
        """
        clahe = cv2.createCLAHE(clipLimit=self.clahe_clip, tileGridSize=self.clahe_grid)
        return clahe.apply(gray_image)

    def process_file(self, input_path: Path, output_path: Path) -> Path:
        """Implements BasePreprocessor interface."""
        patient_id = input_path.parent.name
        self.process_patient_images(patient_id, [input_path], output_path.parent)
        return output_path

    def process_patient_images(
        self,
        patient_id: str,
        image_paths: List[Path],
        output_base_dir: Path
    ) -> List[Dict[str, Any]]:
        """
        Preprocesses ALL fundus images for a patient.
        Never discards images. Preserves eye metadata and intermediate stages in:
        processed/fundus/<PatientID>/
        ├── original/
        ├── roi/
        ├── green/
        ├── clahe/
        ├── final/
        └── metadata.json
        """
        patient_dir = output_base_dir / patient_id
        dirs = {
            "original": patient_dir / "original",
            "roi": patient_dir / "roi",
            "green": patient_dir / "green",
            "clahe": patient_dir / "clahe",
            "final": patient_dir / "final"
        }
        for d in dirs.values():
            d.mkdir(parents=True, exist_ok=True)

        results = []
        for idx, img_path in enumerate(image_paths):
            if not img_path.exists():
                logger.warning(f"Fundus image not found: {img_path}")
                continue

            img = cv2.imread(str(img_path))
            if img is None:
                logger.warning(f"Could not read image: {img_path}")
                continue

            orig_h, orig_w = img.shape[:2]
            eye_laterality = self.detect_eye_laterality(img_path.name)
            stem = img_path.stem
            out_filename = f"{stem}.png"

            # 1. Original (PNG conversion)
            cv2.imwrite(str(dirs["original"] / out_filename), img)

            # 2. Circular ROI Crop & Resize
            if self.crop_enabled:
                cropped_resized, bbox = self.crop_circular_roi(img)
            else:
                cropped_resized = cv2.resize(img, self.target_size, interpolation=cv2.INTER_AREA)
                bbox = (0, 0, orig_w, orig_h)
            cv2.imwrite(str(dirs["roi"] / out_filename), cropped_resized)

            # 3. Green Channel
            if self.isolate_green:
                green = self.extract_green_channel(cropped_resized)
            else:
                green = cv2.cvtColor(cropped_resized, cv2.COLOR_BGR2GRAY)
            cv2.imwrite(str(dirs["green"] / out_filename), green)

            # 4. CLAHE
            clahe_img = self.apply_clahe(green)
            cv2.imwrite(str(dirs["clahe"] / out_filename), clahe_img)

            # 5. Final
            final_path = dirs["final"] / out_filename
            cv2.imwrite(str(final_path), clahe_img)

            img_meta = {
                "image_index": idx + 1,
                "original_filename": img_path.name,
                "eye_laterality": eye_laterality,
                "original_resolution": f"{orig_w}x{orig_h}",
                "cropped_bbox": bbox,
                "final_resolution": f"{self.target_size[0]}x{self.target_size[1]}",
                "mean_intensity": round(float(np.mean(clahe_img)), 2),
                "std_intensity": round(float(np.std(clahe_img)), 2),
                "final_path": str(final_path)
            }
            results.append(img_meta)

        # Write patient-level metadata.json
        meta_file = patient_dir / "metadata.json"
        with open(meta_file, "w", encoding="utf-8") as f:
            json.dump({
                "patient_id": patient_id,
                "total_images_processed": len(results),
                "images": results
            }, f, indent=2)

        return results
