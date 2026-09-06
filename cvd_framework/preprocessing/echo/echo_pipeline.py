"""
Echocardiography DICOM Preprocessing Pipeline (Module 3B)
=========================================================
Implements robust ultrasound video parsing:
1. DICOM Validation: Filters US modality and rejects SR (Structured Report) files.
2. Cine Loop Detection: Identifies multi-frame temporal sequences.
3. Chronological Frame Extraction.
4. Temporal Sector Cone Masking (via Maximum Intensity Projection).
5. Margin Cropping & Normalization (Standard 256x256).
6. Multi-Tiered Intermediate Output Caching for visual audit.
Implements robust, scalable multi-study ultrasound preprocessing:
1. Multiple DICOM Classification:
   - Cine Loops (NumberOfFrames > 1, Modality == US) -> cine_01/, cine_02/...
   - Still Images (NumberOfFrames <= 1, Modality == US) -> still/
   - Structured Reports (Modality == SR) -> metadata preserved, ignored for image filtering
2. Chronological Frame Extraction for every cine loop.
3. Temporal Sector Cone Masking (via Maximum Intensity Projection).
4. Frame Normalization (256x256, bilateral speckle filter).
5. Preserves DICOM metadata (UIDs, dates, frame rates) in metadata.json.
6. Folder hierarchy:
   processed/echo/<PatientID>/
   ├── cine_01/{raw, masked, normalized, final}/
   ├── cine_02/...
   ├── still/{raw, masked, normalized, final}/
   └── metadata.json
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np
import pydicom

from cvd_framework.core.base_preprocessor import BasePreprocessor
from cvd_framework.utils.logger import get_logger

logger = get_logger("echo_preprocessor")


class EchoPreprocessor(BasePreprocessor):
    """
    Standardized Echocardiography cine-loop preprocessing engine.
    Extracts ordered frames and eliminates UI calipers and non-acoustic margins.
    Scalable Echocardiography multi-cine and still-image preprocessing engine.
    Never assumes a single video per patient.
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__(config or {})
        norm_cfg = self.config.get("normalization", {})
        self.target_size = tuple(norm_cfg.get("target_size", [256, 256]))
        self.denoise = norm_cfg.get("denoise_filter", "bilateral")
        self.bilateral_params = norm_cfg.get("bilateral_params", {"d": 9, "sigma_color": 75, "sigma_space": 75})

        mask_cfg = self.config.get("masking", {})
        self.sector_only = mask_cfg.get("sector_cone_only", True)
        self.acoustic_threshold = 20

    def process_file(self, input_path: Path, output_path: Path) -> Path:
        """Implements BasePreprocessor interface."""
        patient_id = input_path.stem
        res = self.process_dicom_file(input_path, output_path, patient_id)
        return Path(res.get("output_dir", str(output_path)))

    def compute_sector_mask(self, frames_gray: np.ndarray) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
        """
        Computes a stable sector cone mask across the entire cine cycle
        using Maximum Intensity Projection (MIP).
        """
        # Temporal Maximum Intensity Projection ensures entire cardiac chamber coverage
        mip = np.max(frames_gray, axis=0)
        if frames_gray.ndim == 3:
            mip = np.max(frames_gray, axis=0)
        else:
            mip = frames_gray

        # Threshold acoustic backscatter
        _, binary = cv2.threshold(mip, self.acoustic_threshold, 255, cv2.THRESH_BINARY)

        # Morphological close to fuse speckle noise inside the cone
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        h, w = mip.shape

        if contours:
            largest = max(contours, key=cv2.contourArea)
            mask = np.zeros_like(mip)
            cv2.drawContours(mask, [largest], -1, 255, -1)
            mask = cv2.GaussianBlur(mask, (7, 7), 0)
            x, y, bw, bh = cv2.boundingRect(largest)
            bbox = (int(x), int(y), int(bw), int(bh))
        else:
            mask = np.full_like(mip, 255)
            bbox = (0, 0, int(w), int(h))

        return mask, bbox

    def process_frames_sequence(
        self,
        frames_gray: np.ndarray,
        target_dir: Path,
        mask: np.ndarray,
        bbox: Tuple[int, int, int, int]
    ) -> List[str]:
        """
        Processes a sequence of grayscale frames (cine or still),
        saving raw, masked, normalized, and final stages.
        """
        dirs = {
            "raw": target_dir / "raw",
            "masked": target_dir / "masked",
            "normalized": target_dir / "normalized",
            "final": target_dir / "final"
        }
        for d in dirs.values():
            d.mkdir(parents=True, exist_ok=True)

        num_frames = frames_gray.shape[0] if frames_gray.ndim == 3 else 1
        x, y, bw, bh = bbox
        final_paths = []

        for i in range(num_frames):
            frame_num = i + 1
            frame_name = f"frame_{frame_num:04d}.png"
            raw_f = frames_gray[i] if frames_gray.ndim == 3 else frames_gray

            # 1. Raw Frame
            cv2.imwrite(str(dirs["raw"] / frame_name), raw_f)

            # 2. Apply Sector Mask
            binary_mask = (mask > 128).astype(np.uint8) * 255
            masked_f = cv2.bitwise_and(raw_f, raw_f, mask=binary_mask)
            cv2.imwrite(str(dirs["masked"] / frame_name), masked_f)

            # 3. Crop Sector Bounding Box & Normalize Size
            cropped_f = masked_f[y:y+bh, x:x+bw]
            if cropped_f.size == 0:
                cropped_f = masked_f
            resized_f = cv2.resize(cropped_f, self.target_size, interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(dirs["normalized"] / frame_name), resized_f)

            # 4. Bilateral Denoising / Final
            if self.denoise == "bilateral":
                final_f = cv2.bilateralFilter(
                    resized_f,
                    d=self.bilateral_params.get("d", 9),
                    sigmaColor=self.bilateral_params.get("sigma_color", 75),
                    sigmaSpace=self.bilateral_params.get("sigma_space", 75)
                )
            else:
                final_f = resized_f

            final_path = dirs["final"] / frame_name
            cv2.imwrite(str(final_path), final_f)
            final_paths.append(str(final_path))

        return final_paths

    def process_patient_dicoms(
        self,
        patient_id: str,
        dicom_paths: List[Path],
        output_base_dir: Path
    ) -> Dict[str, Any]:
        """
        Preprocesses ALL DICOM files for a patient:
        - Segregates cine loops, still images, and structured reports.
        - Supports multiple cine loops (cine_01, cine_02...).
        - Preserves all DICOM metadata in metadata.json.
        """
        patient_dir = output_base_dir / patient_id
        patient_dir.mkdir(parents=True, exist_ok=True)

        cine_index = 1
        still_index = 1

        cine_results = []
        still_results = []
        sr_reports = []

        for dcm_path in dicom_paths:
            if not dcm_path.exists():
                logger.warning(f"DICOM file not found: {dcm_path}")
                continue

            try:
                ds = pydicom.dcmread(str(dcm_path))
            except Exception as e:
                logger.warning(f"Corrupted or unreadable DICOM file {dcm_path.name}: {e}")
                continue

            modality = str(getattr(ds, "Modality", "")).strip()
            sop_uid = str(getattr(ds, "SOPInstanceUID", "UNKNOWN"))
            series_uid = str(getattr(ds, "SeriesInstanceUID", "UNKNOWN"))
            study_date = str(getattr(ds, "StudyDate", "UNKNOWN"))
            instance_num = str(getattr(ds, "InstanceNumber", "N/A"))

            # Case A: Structured Report
            if modality == "SR":
                sr_reports.append({
                    "filename": dcm_path.name,
                    "modality": "SR",
                    "sop_instance_uid": sop_uid,
                    "study_date": study_date,
                    "status": "Metadata_Preserved"
                })
                continue

            # Case B: Ultrasound image or cine loop
            pixel_array = getattr(ds, "pixel_array", None)
            if pixel_array is None:
                logger.warning(f"No pixel array in {dcm_path.name}")
                continue

            # Shape handling
            if pixel_array.ndim == 2:
                frames = np.expand_dims(pixel_array, axis=0)
            elif pixel_array.ndim == 3 and pixel_array.shape[-1] == 3:
                frames = np.expand_dims(pixel_array, axis=0)
            else:
                frames = pixel_array

            num_frames = frames.shape[0]

            # Convert to grayscale
            frames_gray = []
            for i in range(num_frames):
                f = frames[i]
                if f.ndim == 3 and f.shape[-1] == 3:
                    g = cv2.cvtColor(f, cv2.COLOR_RGB2GRAY)
                else:
                    g = f.astype(np.uint8)
                frames_gray.append(g)
            frames_gray = np.array(frames_gray)

            # Compute sector mask
            mask, bbox = self.compute_sector_mask(frames_gray)

            if num_frames > 1:
                # Cine Loop
                cine_tag = f"cine_{cine_index:02d}"
                cine_dir = patient_dir / cine_tag
                final_paths = self.process_frames_sequence(frames_gray, cine_dir, mask, bbox)

                cine_results.append({
                    "cine_id": cine_tag,
                    "filename": dcm_path.name,
                    "modality": modality,
                    "frames_extracted": num_frames,
                    "original_dimensions": f"{frames_gray.shape[2]}x{frames_gray.shape[1]}",
                    "cone_bbox": bbox,
                    "sop_instance_uid": sop_uid,
                    "series_instance_uid": series_uid,
                    "study_date": study_date,
                    "instance_number": instance_num,
                    "output_dir": str(cine_dir / "final")
                })
                cine_index += 1
            else:
                # Still image
                still_tag = f"still_{still_index:02d}"
                still_dir = patient_dir / "still" / still_tag
                final_paths = self.process_frames_sequence(frames_gray[0], still_dir, mask, bbox)

                still_results.append({
                    "still_id": still_tag,
                    "filename": dcm_path.name,
                    "modality": modality,
                    "original_dimensions": f"{frames_gray.shape[2]}x{frames_gray.shape[1]}",
                    "cone_bbox": bbox,
                    "sop_instance_uid": sop_uid,
                    "study_date": study_date,
                    "output_file": final_paths[0] if final_paths else ""
                })
                still_index += 1

        metadata = {
            "patient_id": patient_id,
            "total_dicom_files_evaluated": len(dicom_paths),
            "cine_loops_count": len(cine_results),
            "still_images_count": len(still_results),
            "structured_reports_count": len(sr_reports),
            "cine_loops": cine_results,
            "still_images": still_results,
            "structured_reports": sr_reports
        }
        with open(patient_dir / "metadata.json", "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)

        return metadata

    def process_file(self, input_path: Path, output_path: Path) -> Path:
        """Implements BasePreprocessor interface."""
        patient_id = input_path.parent.name
        self.process_patient_dicoms(patient_id, [input_path], output_path.parent)
        return output_path
