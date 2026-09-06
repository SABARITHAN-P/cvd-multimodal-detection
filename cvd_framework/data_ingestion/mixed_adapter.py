"""
Mixed Patients Cohort Adapter (Phase 2 Extension)
=================================================
Parses the 101 mixed patients across date folders, indexing fundus images,
clinical Excel annotations, and bridging to Echo DICOM when available.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional
import pandas as pd

from cvd_framework.utils.logger import get_logger

logger = get_logger("mixed_adapter")


class MixedCohortAdapter:
    """
    Adapter for the 101 mixed-patient dataset.
    Reads date folders (e.g. 30-01-23/SRM001), links clinical status,
    and formats records identical to ICU cohort.
    """

    def __init__(self, mixed_root_dir: Path, clinical_excel_path: Path):
        self.mixed_root_dir = mixed_root_dir
        self.clinical_excel_path = clinical_excel_path

    def load_patients(self) -> List[Dict[str, Any]]:
        """
        Scans date folders and matches with clinical Excel.
        """
        if not self.mixed_root_dir.exists():
            logger.warning(f"Mixed root directory not found: {self.mixed_root_dir}")
            return []

        excel_data = {}
        if self.clinical_excel_path.exists():
            try:
                df = pd.read_excel(self.clinical_excel_path)
                for _, row in df.iterrows():
                    pcode = str(row.get("Patient code", "")).strip()
                    if pcode and pcode.lower() != "nan":
                        excel_data[pcode] = {
                            "name_ref": str(row.get("Name (For reference in Echo images)", "")).strip(),
                            "age": str(row.get("Age (Years)", "")),
                            "gender": str(row.get("Sex", "")),
                            "status": str(row.get("Status", "")).strip(),
                            "annotation": str(row.get("Annotation", ""))
                        }
            except Exception as e:
                logger.warning(f"Failed to read mixed clinical Excel: {e}")

        patients = []
        for date_dir in sorted(self.mixed_root_dir.iterdir()):
            if not date_dir.is_dir() or date_dir.name == "Included ICU patients":
                continue

            for p_dir in sorted(date_dir.iterdir()):
                if not p_dir.is_dir():
                    continue

                patient_id = p_dir.name
                # Find all fundus images
                fundus_paths = []
                for ext in ["*.jpg", "*.JPG", "*.png", "*.PNG"]:
                    for img_p in p_dir.glob(ext):
                        fundus_paths.append(str(img_p))
                fundus_paths = sorted(list(set(fundus_paths)))

                # Find ECG PDF
                pdfs = [p for p in p_dir.glob("*.pdf")] + [p for p in p_dir.glob("*.PDF")]
                pdf_path = str(pdfs[0]) if pdfs else ""

                meta = excel_data.get(patient_id, {})
                status_val = meta.get("status", "Normal")
                label_val = 1 if "abnormal" in status_val.lower() else 0

                patients.append({
                    "PatientID": patient_id,
                    "Folder": patient_id,
                    "Cohort": "mixed",
                    "Extracted_PDF_Name": Path(pdf_path).stem if pdf_path else meta.get("name_ref", ""),
                    "Normalized_PDF_Name": meta.get("name_ref", ""),
                    "Matched_DICOM_Name": "NONE",
                    "DICOM_PatientID": "NONE",
                    "StudyDate": date_dir.name,
                    "SimilarityScore": 0.0,
                    "Status": "Pending_Echo",
                    "Has_Fundus": len(fundus_paths) > 0,
                    "Fundus_Count": len(fundus_paths),
                    "Fundus_Paths": ";".join(fundus_paths),
                    "Has_Echo": False,
                    "Echo_Count": 0,
                    "Echo_Files": "",
                    "Matched_DICOM_Files": "",
                    "Multimodal_Status": "Fundus_Only",
                    "Split": "unassigned",
                    "Diagnosis": meta.get("annotation", ""),
                    "Label": label_val
                })

        logger.info(f"Loaded {len(patients)} patients from mixed cohort.")
        return patients

