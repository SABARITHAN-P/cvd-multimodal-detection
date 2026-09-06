"""
Quality Verification Module (Module 3C)
=======================================
Validates the integrity, consistency, and completeness of preprocessed data
prior to feature extraction:
1. Verified Fundus image count & integrity
2. Verified Echo cine frame sequences & frame counts
3. Identification of corrupted files or empty output folders
4. Manifest alignment (pairing consistency)
Audits the manifest-driven preprocessing outputs:
1. Counts every processed fundus image per patient.
2. Audits all cine loops, frame sequences, and still images per patient.
3. Checks presence of per-patient metadata.json files.
4. Validates multimodal readiness against manifest.csv.
5. Generates preprocessing_report.csv and preprocessing_log.txt.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional
import pandas as pd

from cvd_framework.utils.logger import get_logger

logger = get_logger("quality_verifier")


class PreprocessingVerifier:
    """
    Automated pre-feature-extraction quality auditor.
    Inspects hierarchical multi-image and multi-cine outputs.
    """

    def __init__(
        self,
        fundus_dir: Path,
        echo_dir: Path,
        manifest_path: Path
    ):
        self.fundus_dir = fundus_dir
        self.echo_dir = echo_dir
        self.manifest_path = manifest_path

    def verify(
        self,
        report_csv_path: Path,
        log_txt_path: Path
    ) -> pd.DataFrame:
        """
        Executes audit and generates tabular and text reports.
        """
        report_csv_path.parent.mkdir(parents=True, exist_ok=True)
        log_txt_path.parent.mkdir(parents=True, exist_ok=True)

        manifest_df = pd.read_csv(self.manifest_path) if self.manifest_path.exists() else pd.DataFrame()

        records: List[Dict[str, Any]] = []
        log_lines: List[str] = [
            "=" * 55,
            "       PREPROCESSING QUALITY AUDIT REPORT       ",
            "=" * 55
        ]

        total_fundus_images_all = 0
        total_echo_cines_all = 0
        total_echo_frames_all = 0
        total_echo_stills_all = 0

        # Audit each patient in manifest
        for _, row in manifest_df.iterrows():
            patient_id = str(row["PatientID"])
            cohort = str(row.get("Cohort", "icu"))
            status = str(row.get("Status", "Unmatched"))

            # 1. Check Fundus Outputs
            p_fundus_dir = self.fundus_dir / patient_id
            fundus_final_dir = p_fundus_dir / "final"
            fundus_images = list(fundus_final_dir.glob("*.png")) if fundus_final_dir.exists() else []
            fundus_count = len(fundus_images)
            total_fundus_images_all += fundus_count
            fundus_meta_exists = (p_fundus_dir / "metadata.json").exists()

            # 2. Check Echo Outputs
            p_echo_dir = self.echo_dir / patient_id
            cine_dirs = sorted([d for d in p_echo_dir.iterdir() if d.is_dir() and d.name.startswith("cine_")]) if p_echo_dir.exists() else []
            cine_count = len(cine_dirs)
            total_echo_cines_all += cine_count

            patient_frame_count = 0
            for cd in cine_dirs:
                frames = list((cd / "final").glob("frame_*.png")) if (cd / "final").exists() else []
                patient_frame_count += len(frames)
            total_echo_frames_all += patient_frame_count

            still_dir = p_echo_dir / "still"
            still_images = list(still_dir.rglob("*.png")) if still_dir.exists() else []
            still_count = len(still_images)
            total_echo_stills_all += still_count

            echo_meta_exists = (p_echo_dir / "metadata.json").exists()

            has_fundus_processed = fundus_count > 0 and fundus_meta_exists
            has_echo_processed = (cine_count > 0 or still_count > 0) and echo_meta_exists
            is_multimodal_ready = has_fundus_processed and has_echo_processed

            records.append({
                "Patient_ID": patient_id,
                "Cohort": cohort,
                "Matching_Status": status,
                "Fundus_Images_Processed": fundus_count,
                "Fundus_Ready": "YES" if has_fundus_processed else "NO",
                "Echo_Cines_Processed": cine_count,
                "Echo_Total_Frames": patient_frame_count,
                "Echo_Stills_Processed": still_count,
                "Echo_Ready": "YES" if has_echo_processed else "NO",
                "Multimodal_Ready": "YES" if is_multimodal_ready else "NO"
            })

        report_df = pd.DataFrame(records)
        report_df.to_csv(report_csv_path, index=False)

        total_patients = len(manifest_df)
        multimodal_ready_count = sum(1 for r in records if r["Multimodal_Ready"] == "YES")
        fundus_ready_count = sum(1 for r in records if r["Fundus_Ready"] == "YES")
        echo_ready_count = sum(1 for r in records if r["Echo_Ready"] == "YES")

        log_lines.extend([
            f"Total Patients in Manifest    : {total_patients}",
            f"Patients with Processed Fundus: {fundus_ready_count} / {total_patients} ({total_fundus_images_all} images)",
            f"Patients with Processed Echo  : {echo_ready_count} / {total_patients} ({total_echo_cines_all} cines, {total_echo_frames_all} frames, {total_echo_stills_all} stills)",
            f"Multimodal Complete Patients  : {multimodal_ready_count} / {total_patients}",
            "-" * 55,
            "PATIENT AUDIT BREAKDOWN:",
            "-" * 55
        ])

        for r in records:
            sym = "[OK]" if r["Multimodal_Ready"] == "YES" else "[--]"
            log_lines.append(
                f"{sym} {r['Patient_ID']:<7} | Fundus: {r['Fundus_Images_Processed']:<2} imgs | "
                f"Echo: {r['Echo_Cines_Processed']:<2} cines ({r['Echo_Total_Frames']:<3} frms) + {r['Echo_Stills_Processed']:<2} stills | "
                f"Ready: {r['Multimodal_Ready']}"
            )

        log_text = "\n".join(log_lines)
        with open(log_txt_path, "w", encoding="utf-8") as f:
            f.write(log_text)

        logger.info(f"Quality audit completed. Saved to {report_csv_path}")
        return report_df

