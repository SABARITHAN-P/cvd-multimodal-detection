"""
Unit Tests for PatientEchoResolver
==================================
Tests name normalization, PDF string cleaning, and RapidFuzz matching rules.
"""

import pytest
from cvd_framework.data_ingestion.patient_echo_resolver import PatientEchoResolver


def test_clean_pdf_name_examples():
    """Verify all examples provided in the requirements."""
    examples = {
        "Mr Charles ECG.pdf": "CHARLES",
        "Mrs Latha ECG 1.pdf": "LATHA",
        "Indrani ECG 2710232.pdf": "INDRANI",
        "Indrani ECG 2710232 (1).PDF": "INDRANI",
        "Ganesan ECG2.pdf": "GANESAN",
        "Dr Elumalai ECG.pdf": "ELUMALAI",
        "Sivakumar ECG.pdf": "SIVAKUMAR",
        "PONNAMBALAM-ECG.pdf": "PONNAMBALAM",
        "MRS.SARASU  -ECG (2).pdf": "SARASU",
        "Mr. Muthuvalavan - ECG (1).PDF": "MUTHUVALAVAN",
        "VEERASAMY KRISHNAN POST OP- ECG.pdf": "VEERASAMY KRISHNAN",
        "Mr. Ashfique Mahood ECG.PDF": "ASHFIQUE MAHOOD",
        "Mrs. Govindhammal - report (1).pdf": "GOVINDHAMMAL"
    }

    for raw, expected in examples.items():
        actual = PatientEchoResolver.clean_pdf_name(raw)
        assert actual == expected, f"Failed on '{raw}': expected '{expected}', got '{actual}'"


def test_clean_dicom_name():
    """Verify DICOM PatientName cleanup removing ^^^^ and titles."""
    dicom_names = {
        "CHARLES^^^^": "CHARLES",
        "INDRANI^^^^": "INDRANI",
        "GOVINTHAMMAL^^^^": "GOVINTHAMMAL",
        "MR.SEKAR^^^^": "SEKAR",
        "MRS.SARASU^^^^": "SARASU"
    }

    for raw, expected in dicom_names.items():
        actual = PatientEchoResolver.clean_dicom_name(raw)
        assert actual == expected, f"Failed on '{raw}': expected '{expected}', got '{actual}'"

