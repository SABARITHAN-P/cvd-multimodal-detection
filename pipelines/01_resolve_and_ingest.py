"""
Pipeline Step 01: Resolve Patient Identity & Build Dataset Manifest
===================================================================
1. Scans ICU folders (SRM102-SRM117) and automatically extracts patient names from ECG PDFs.
2. Reads every DICOM file in the repository and groups them by PatientID.
3. Performs fuzzy matching using RapidFuzz (token_sort_ratio, token_set_ratio, WRatio).
4. Generates manifest.csv, unmatched.csv, and summary report.

Usage:
    python pipelines/01_resolve_and_ingest.py
    python pipelines/01_resolve_and_ingest.py --use-aliases
"""

import argparse
from pathlib import Path
import sys

from cvd_framework.data_ingestion.patient_echo_resolver import PatientEchoResolver
from cvd_framework.utils.config_parser import load_yaml_config
from cvd_framework.utils.logger import get_logger

logger = get_logger("01_resolve_and_ingest")


def main():
    parser = argparse.ArgumentParser(description="Patient-to-Echo Identity Resolver & Manifest Builder")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/datasets/icu_dataset.yaml",
        help="Path to ICU dataset configuration YAML"
    )
    parser.add_argument(
        "--min-similarity",
        type=float,
        default=None,
        help="Minimum similarity score (0-100) to accept a match (overrides config)"
    )
    parser.add_argument(
        "--use-aliases",
        action="store_true",
        help="Enable verified hospital spelling/phonetic aliases for edge cases"
    )
    parser.add_argument(
        "--include-mixed",
        action="store_true",
        help="Include the 100+ mixed patients in the master manifest (Phase 2 ready)"
    )
    args = parser.parse_args()

    config = load_yaml_config(args.config)

    icu_root = Path(config["paths"]["icu_root_dir"])
    dicom_dir = Path(config["paths"]["dicom_root_dir"])
    manifest_path = Path(config["paths"]["manifest_output"])
    unmatched_path = Path(config["paths"]["unmatched_output"])
    report_path = Path(config["paths"]["report_output"])

    matching_cfg = config.get("matching", {})
    min_sim = args.min_similarity if args.min_similarity is not None else matching_cfg.get("min_similarity", 90.0)
    ambiguity_margin = matching_cfg.get("ambiguity_margin", 3.0)

    use_aliases = args.use_aliases or matching_cfg.get("use_manual_aliases", False)
    aliases = matching_cfg.get("manual_aliases", {}) if use_aliases else {}

    print("\n" + "=" * 50)
    print("   MODULE 1A: PATIENT-TO-ECHO IDENTITY RESOLVER   ")
    print("=" * 50)
    print(f"ICU Root Directory : {icu_root.resolve()}")
    print(f"DICOM Directory    : {dicom_dir.resolve()}")
    print(f"Similarity Cutoff  : {min_sim}%")
    print(f"Aliases Enabled    : {use_aliases}")
    print("=" * 50 + "\n")

    resolver = PatientEchoResolver(
        min_similarity=min_sim,
        ambiguity_margin=ambiguity_margin,
        manual_aliases=aliases
    )

    # 1. Scan and Match
    results = resolver.match_patients(icu_root=icu_root, dicom_dir=dicom_dir)

    # 2. Get total unique DICOM patients
    dicom_studies = resolver.scan_dicom_repository(dicom_dir)
    total_dicom_patients = len(dicom_studies)

    # 3. Generate outputs
    summary = resolver.generate_outputs(
        results=results,
        total_dicom_patients=total_dicom_patients,
        manifest_path=manifest_path,
        unmatched_path=unmatched_path,
        report_path=report_path,
        icu_root=icu_root
    )

    if args.include_mixed:
        from cvd_framework.data_ingestion.mixed_adapter import MixedCohortAdapter
        import pandas as pd
        mixed_cfg = load_yaml_config("configs/datasets/mixed_dataset.yaml")
        mixed_adapter = MixedCohortAdapter(
            mixed_root_dir=Path(mixed_cfg["paths"]["mixed_root_dir"]),
            clinical_excel_path=Path(mixed_cfg["paths"]["clinical_excel_path"])
        )
        mixed_patients = mixed_adapter.load_patients()
        if mixed_patients:
            current_df = pd.read_csv(manifest_path)
            mixed_df = pd.DataFrame(mixed_patients)
            full_df = pd.concat([current_df, mixed_df], ignore_index=True)
            full_df.to_csv(manifest_path, index=False)
            print(f"[OK] Appended {len(mixed_patients)} mixed cohort patients to master manifest (Total: {len(full_df)}).")

    # 4. Display Summary Report
    print(summary)
    print(f"\n[OK] Manifest saved to: {manifest_path.resolve()}")
    print(f"[OK] Unmatched list saved to: {unmatched_path.resolve()}")
    print(f"[OK] Full report saved to: {report_path.resolve()}\n")


if __name__ == "__main__":
    main()
