"""
Real AIIMS paired-patient crosswalk (Fundus SRM id <-> Echo DICOM PatientName).

No ID crosswalk file exists anywhere in this project's docs/outputs for the 17-patient
AIIMS paired dataset (CLAUDE.md just states the 16-abnormal/1-normal count). This module
builds it from scratch by reading the real, patient-identifying DICOM headers
(PatientName) of every file under datasets/echo_aiims/DICOM/ and matching them, by name,
against the two places real patient names already appear in the repo's Fundus data:
- datasets/fundus_aiims/.../Included ICU patients/SRM102-SRM117 (16 ICU/Abnormal
  patients; each folder's ECG report PDF filename carries the patient's name)
- datasets/fundus_aiims/.../30-01-23/SRM001 (the 1 Normal patient; "Mr Charles- ECG.PDF")

This match was done once, by hand, by reading each folder's ECG report filename and the
DICOM PatientName tag side by side (see MATCHED_PATIENTS below) -- not an automated
fuzzy-match, so it is exact, but it is also the single most important correctness
assumption of this whole joint-modality experiment and should be spot-checked before
trusting results built on it.

Of the 17, only 12 have at least one genuine multi-frame (cine) US DICOM -- the other 5
(INDRANI/SRM102, PONNAMBALAM/SRM106, RATHNA/SRM111, VEERASAMY KRISHNAN POST OP/SRM116,
ASHFAQUE/SRM117) have ONLY single-frame still DICOM images, so no temporal (HVG/HIM)
Echo feature can be built for them at all -- they are excluded from HAS_CINE.
"""
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

REPO_ROOT = Path(__file__).resolve().parents[3]
ECHO_DICOM_ROOT = REPO_ROOT / "datasets/echo_aiims/DICOM"
FUNDUS_AIIMS_ROOT = REPO_ROOT / "datasets/fundus_aiims/CVD PROJECT DATA (FUNDUS+ECG)"


@dataclass(frozen=True)
class AiimsPatient:
    srm_id: str
    dicom_patient_name: str  # exact PatientName tag value, for re-verification
    label: int  # 0 = Normal, 1 = Abnormal
    fundus_dir: str  # relative to FUNDUS_AIIMS_ROOT
    has_cine: bool
    note: str = ""


# fundus_dir values are relative to FUNDUS_AIIMS_ROOT
MATCHED_PATIENTS: List[AiimsPatient] = [
    AiimsPatient("SRM001", "CHARLES^^^^", 0, "30-01-23/SRM001", True, "the 1 Normal patient"),
    AiimsPatient("SRM102", "INDRANI^^^^", 1, "Included ICU patients/SRM102", False, "no cine DICOM"),
    AiimsPatient("SRM103", "GOVINTHAMMAL^^^^", 1, "Included ICU patients/SRM103", True),
    AiimsPatient("SRM104", "REVATHI^^^^", 1, "Included ICU patients/SRM104", True),
    AiimsPatient("SRM105", "MR.SEKAR^^^^", 1, "Included ICU patients/SRM105", True),
    AiimsPatient("SRM106", "PONNAMBALAM^^^^", 1, "Included ICU patients/SRM106", False, "no cine DICOM"),
    AiimsPatient("SRM107", "SANTHANAKUMAR^^^^", 1, "Included ICU patients/SRM107", True),
    AiimsPatient("SRM108", "MUMTHAJ^^^^", 1, "Included ICU patients/SRM108", True),
    AiimsPatient("SRM109", "MRS.SARASU^^^^", 1, "Included ICU patients/SRM109", True),
    AiimsPatient("SRM110", "MUTHU VALLAVAN^^^^", 1, "Included ICU patients/SRM110", True),
    AiimsPatient("SRM111", "RATHNA^^^^", 1, "Included ICU patients/SRM111", False, "no cine DICOM"),
    AiimsPatient("SRM112", "SAKTHI^^^^", 1, "Included ICU patients/SRM112", True),
    AiimsPatient("SRM113", "ELUMALAI^^^^", 1, "Included ICU patients/SRM113", True),
    AiimsPatient("SRM114", "GANESAN^^^^", 1, "Included ICU patients/SRM114", True),
    AiimsPatient("SRM115", "SIVAKUMAR^^^^", 1, "Included ICU patients/SRM115", True),
    AiimsPatient("SRM116", "VEERASAMY KRISHNAN  POST OP^^^^", 1, "Included ICU patients/SRM116", False, "no cine DICOM"),
    AiimsPatient("SRM117", "ASHFAQUE^^^^", 1, "Included ICU patients/SRM117", False, "no cine DICOM"),
]

CINE_PATIENTS: List[AiimsPatient] = [p for p in MATCHED_PATIENTS if p.has_cine]

FUNDUS_VIEW_PREFIXES = {"OD": "OD", "OS": "OS", "DG": "DG", "SG": "SG"}


def resolve_fundus_view_paths(patient: AiimsPatient) -> "dict[str, Path]":
    """Returns {view: path} for the first matching OD*/OS*/DG*/SG* image file in the
    patient's raw folder. Raises if a required view is entirely missing."""
    folder = FUNDUS_AIIMS_ROOT / patient.fundus_dir
    paths: "dict[str, Path]" = {}
    for view, prefix in FUNDUS_VIEW_PREFIXES.items():
        candidates = sorted(folder.glob(f"{prefix}*.JPG")) + sorted(folder.glob(f"{prefix}*.jpg"))
        if not candidates:
            raise FileNotFoundError(f"{patient.srm_id}: no raw '{view}' image found in {folder}")
        paths[view] = candidates[0]
    return paths
