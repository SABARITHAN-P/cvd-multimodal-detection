"""
Dataset Scanner & Validator for CVD Detection Using Multimodal Fundus and Echocardiogram (Phase 1: Fundus Pipeline)
======================================================================
Scans the AIIMS Fundus Dataset and validates patient folder mapping
against the master Excel spreadsheet ('CVD PROJECT DATA (FUNDUS+ECG).xlsx').

Validation Rules:
1. Reads Patient code column from Excel.
2. Recursively discovers all SRMxxx patient folders across date subdirectories.
3. Matches folder names to Excel Patient codes (case-insensitive).
4. Ignores all ECG PDF files and counts valid fundus JPG/JPEG images.
5. Skips SRM001.
6. Skips the entire 'Included ICU patients' directory (SRM102-SRM117).
"""

import os
import glob
from pathlib import Path

try:
    import pandas as pd
except ImportError:
    raise ImportError("pandas and openpyxl are required for dataset scanning.")


def scan_and_validate_dataset(base_dir: str):
    base_path = Path(base_dir)
    excel_path = base_path / "CVD PROJECT DATA (FUNDUS+ECG).xlsx"

    if not excel_path.exists():
        raise FileNotFoundError(f"Master Excel file not found at: {excel_path}")

    # 1. Read Excel metadata
    df = pd.read_excel(excel_path)
    if "Patient code" not in df.columns:
        raise KeyError("Expected 'Patient code' column in master Excel file.")

    raw_excel_codes = df["Patient code"].dropna().astype(str).str.strip().tolist()
    total_excel_records = len(raw_excel_codes)

    # Check duplicates in Excel
    excel_counts = pd.Series(raw_excel_codes).value_counts()
    duplicate_excel_codes = excel_counts[excel_counts > 1].to_dict()

    # 2. Recursively discover all SRMxxx directories
    icu_dir_name = "Included ICU patients"
    icu_dir = base_path / icu_dir_name
    skipped_icu_patients = []
    if icu_dir.exists() and icu_dir.is_dir():
        skipped_icu_patients = sorted([d.name for d in icu_dir.iterdir() if d.is_dir() and d.name.upper().startswith("SRM")])

    # Search for all SRM directories under base_path (excluding ICU dir)
    all_srm_folders = []
    for root, dirs, _ in os.walk(base_path):
        root_path = Path(root)
        # Skip walking into Included ICU patients
        if icu_dir_name in root_path.parts:
            continue
        for d in dirs:
            if d.upper().startswith("SRM"):
                all_srm_folders.append(root_path / d)

    total_patient_folders = len(all_srm_folders)

    # Check duplicate folder names
    folder_names = [d.name.upper() for d in all_srm_folders]
    folder_counts = pd.Series(folder_names).value_counts()
    duplicate_patient_folders = folder_counts[folder_counts > 1].index.tolist()

    # Identify and skip SRM001
    skipped_srm001 = [d.name for d in all_srm_folders if d.name.upper().strip() == "SRM001"]
    active_patient_folders = [d for d in all_srm_folders if d.name.upper().strip() != "SRM001"]

    # Normalize codes for matching
    excel_codes_set = set(c.upper() for c in set(raw_excel_codes) if c.upper() != "SRM001")
    folder_codes_map = {d.name.upper(): d for d in active_patient_folders}
    folder_codes_set = set(folder_codes_map.keys())

    # Matching logic
    matched_codes = sorted(list(folder_codes_set.intersection(excel_codes_set)))
    missing_folders = sorted(list(excel_codes_set - folder_codes_set))
    missing_excel_records = sorted(list(folder_codes_set - excel_codes_set))

    # Scan for fundus JPG images in active candidate folders (ignoring PDFs)
    missing_fundus_images = []
    patient_image_counts = {}

    for code, folder_path in folder_codes_map.items():
        jpg_files = []
        for file_path in folder_path.rglob("*"):
            if file_path.is_file() and file_path.suffix.lower() in [".jpg", ".jpeg"]:
                jpg_files.append(file_path)

        patient_image_counts[code] = len(jpg_files)
        if len(jpg_files) == 0:
            missing_fundus_images.append(code)

    report = {
        "excel_path": str(excel_path),
        "total_excel_records": total_excel_records,
        "total_patient_folders_found": total_patient_folders,
        "skipped_srm001": skipped_srm001,
        "skipped_icu_patients_count": len(skipped_icu_patients),
        "skipped_icu_patients": skipped_icu_patients,
        "active_patient_folders": len(active_patient_folders),
        "matched_patients_count": len(matched_codes),
        "matched_patients": matched_codes,
        "missing_folders": missing_folders,
        "missing_excel_records": missing_excel_records,
        "missing_fundus_images": missing_fundus_images,
        "duplicate_excel_codes": duplicate_excel_codes,
        "duplicate_patient_folders": duplicate_patient_folders,
        "patient_image_counts": patient_image_counts
    }

    return report


def print_validation_report(report: dict):
    print("\n==================================================================")
    print("           CARDIOVISION DATASET VALIDATION REPORT                 ")
    print("==================================================================")
    print(f"Master Excel File            : {report['excel_path']}")
    print(f"Total Excel Records          : {report['total_excel_records']}")
    print(f"Total Patient Folders Found  : {report['total_patient_folders_found']}")
    print("------------------------------------------------------------------")
    print(f"Skipped SRM001               : {report['skipped_srm001']} (Reason: Manual exclusion rule)")
    print(f"Skipped ICU Patients Directory: {report['skipped_icu_patients_count']} folders inside 'Included ICU patients'")
    print(f"                                (Reason: Reserved for validation)")
    print("------------------------------------------------------------------")
    print(f"Active Candidate Folders     : {report['active_patient_folders']}")
    print(f"Successfully Matched Patients: {report['matched_patients_count']}")
    print(f"Missing Folders (in Excel)   : {len(report['missing_folders'])} -> {report['missing_folders']}")
    print(f"Missing Excel Records        : {len(report['missing_excel_records'])} -> {report['missing_excel_records']}")
    print(f"Missing Fundus Images (0 JPGs): {len(report['missing_fundus_images'])} -> {report['missing_fundus_images']}")
    print(f"Duplicate Excel Patient Codes: {report['duplicate_excel_codes']}")
    print(f"Duplicate Patient Folders    : {report['duplicate_patient_folders']}")
    print("==================================================================\n")

    # Inconsistency Evaluation
    inconsistencies = []
    if len(report['missing_folders']) > 0:
        inconsistencies.append(f"ERROR: {len(report['missing_folders'])} patients exist in Excel but have no corresponding folder on disk.")
    if len(report['missing_excel_records']) > 0:
        inconsistencies.append(f"ERROR: {len(report['missing_excel_records'])} folders exist on disk but have no entry in the Excel file.")
    if len(report['missing_fundus_images']) > 0:
        inconsistencies.append(f"ERROR: {len(report['missing_fundus_images'])} matched patient folders contain 0 fundus JPG images.")
    if len(report['duplicate_excel_codes']) > 0:
        inconsistencies.append(f"ERROR: Duplicate patient codes found in Excel: {report['duplicate_excel_codes']}.")
    if len(report['duplicate_patient_folders']) > 0:
        inconsistencies.append(f"ERROR: Duplicate patient folder names found: {report['duplicate_patient_folders']}.")

    if inconsistencies:
        print("STATUS: [FAILED] INCONSISTENCIES FOUND DURING VALIDATION!")
        for inc in inconsistencies:
            print(f"  - {inc}")
    else:
        print("STATUS: [PASSED] DATASET VALIDATION PASSED PERFECTLY WITH ZERO INCONSISTENCIES!")


if __name__ == "__main__":
    base_dir = "datasets/fundus_aiims/CVD PROJECT DATA (FUNDUS+ECG)"
    report = scan_and_validate_dataset(base_dir)
    print_validation_report(report)

