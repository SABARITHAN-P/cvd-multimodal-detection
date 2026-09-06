"""
Quality Verification Pipeline Step (Module 3C)
==============================================
Verifies integrity, completeness, and consistency across both modalities:
- Validates Fundus images (size, non-empty, resolution)
- Validates Echo cine frame counts and sequences
- Confirms manifest consistency
- Generates preprocessing_report.csv and preprocessing_log.txt

Usage:
    python pipelines/verify_preprocessing.py
"""

from pathlib import Path
import shutil
import pandas as pd

from cvd_framework.preprocessing.quality_verifier import PreprocessingVerifier
from cvd_framework.utils.logger import get_logger

logger = get_logger("verify_preprocessing")


def main():
    fundus_dir = Path("data/processed/fundus")
    echo_dir = Path("data/processed/echo")
    manifest_path = Path("data/processed/manifest.csv")

    report_csv = Path("data/processed/reports/preprocessing_report.csv")
    log_txt = Path("data/processed/reports/preprocessing_log.txt")

    print("\n" + "=" * 50)
    print("   MODULE 3C: PREPROCESSING QUALITY AUDITOR   ")
    print("=" * 50)

    verifier = PreprocessingVerifier(
        fundus_dir=fundus_dir,
        echo_dir=echo_dir,
        manifest_path=manifest_path
    )

    report_df = verifier.verify(
        report_csv_path=report_csv,
        log_txt_path=log_txt
    )

    # Mirror to outputs/reports
    output_reports_dir = Path("outputs/reports")
    output_reports_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(report_csv, output_reports_dir / report_csv.name)
    shutil.copy2(log_txt, output_reports_dir / log_txt.name)

    # Print log
    with open(log_txt, "r", encoding="utf-8") as f:
        print(f.read())

    print("\n" + "=" * 50)
    print("             PREPROCESSING REPORT TABLE            ")
    print("=" * 50)
    print(report_df.to_string(index=False))
    print("=" * 50)
    print(f"\n[OK] Reports saved to:")
    print(f"     - {report_csv.resolve()}")
    print(f"     - {log_txt.resolve()}")
    print(f"     - {output_reports_dir.resolve()}\n")


if __name__ == "__main__":
    main()

