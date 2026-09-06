"""
Patient-to-Echo Identity Resolver
=================================
Automated fuzzy matching module linking ICU patient folders with corresponding DICOM studies.
Follows Clean Architecture, using RapidFuzz for high-accuracy token-based name matching.
Generates comprehensive manifest with multi-fundus paths and multi-echo DICOM listings.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import re
import pandas as pd
import pydicom
from rapidfuzz import fuzz

from cvd_framework.utils.logger import get_logger

logger = get_logger("patient_echo_resolver")


@dataclass
class DicomStudyGroup:
    """Grouped DICOM study files belonging to a single unique patient."""
    raw_patient_name: str
    normalized_patient_name: str
    patient_id: str
    study_date: str
    study_id: str
    all_files: List[str] = field(default_factory=list)
    video_files: List[str] = field(default_factory=list)
    image_files: List[str] = field(default_factory=list)
    report_files: List[str] = field(default_factory=list)
    video_frame_counts: List[int] = field(default_factory=list)


@dataclass
class PatientMatchResult:
    """Result of matching an ICU folder's ECG PDF to a DICOM study."""
    folder_name: str
    extracted_pdf_name: str
    normalized_pdf_name: str
    matched_dicom_name: Optional[str]
    patient_id: Optional[str]
    study_date: Optional[str]
    similarity_score: float
    matched_dicom_files: List[str]
    video_files: List[str]
    status: str  # "Matched", "Manual Review", "Unmatched"
    possible_matches: List[Tuple[str, float]] = field(default_factory=list)
    reason: str = ""


class PatientEchoResolver:
    """
    Robust patient matching engine.
    Scans ICU patient folders, extracts names from ECG PDFs, parses DICOM metadata,
    and executes RapidFuzz token matching against strict similarity thresholds.
    """

    def __init__(
        self,
        min_similarity: float = 90.0,
        ambiguity_margin: float = 3.0,
        manual_aliases: Optional[Dict[str, str]] = None
    ):
        """
        Args:
            min_similarity: Minimum RapidFuzz score (0-100) to accept a match automatically.
            ambiguity_margin: Score delta between top 2 candidates triggering "Manual Review".
            manual_aliases: Optional dictionary of known spelling/phonetic overrides.
        """
        self.min_similarity = min_similarity
        self.ambiguity_margin = ambiguity_margin
        self.manual_aliases = manual_aliases or {}

    @staticmethod
    def clean_pdf_name(raw_filename: str) -> str:
        """
        Cleans an ECG PDF filename to isolate the core patient name.
        Removes extensions, titles, ECG identifiers, report labels, numbers,
        brackets, and non-alphabetic noise.
        """
        # Remove .pdf extension
        """Cleans ECG PDF filename to isolate core patient name."""
        name = re.sub(r"\.pdf$", "", raw_filename, flags=re.IGNORECASE)

        # Remove ECG keywords and suffixes (e.g. ECG1, ECG 2, ECG-1, ECG_Report)
        name = re.sub(r"\bECG[_\-\s]*(\d+)?\b", " ", name, flags=re.IGNORECASE)
        name = re.sub(r"\bECG\b", " ", name, flags=re.IGNORECASE)
        name = re.sub(r"\breport[_\-\s]*(\d+)?\b", " ", name, flags=re.IGNORECASE)
        name = re.sub(r"\breport\b", " ", name, flags=re.IGNORECASE)
        name = re.sub(r"\bPOST\s*OP\b", " ", name, flags=re.IGNORECASE)

        # Remove medical and courtesy titles
        name = re.sub(r"\b(MR|MRS|MS|MISS|DR|PROF)\.?\b", " ", name, flags=re.IGNORECASE)

        # Remove numeric identifiers, brackets, parentheses
        name = re.sub(r"[\(\)\[\]\{\}\d]", " ", name)

        # Remove punctuation, hyphens, underscores, slashes
        name = re.sub(r"[_\-\.,;:/\\+]", " ", name)

        # Normalize whitespace and uppercase
        cleaned = " ".join(name.upper().split())
        return cleaned

    @staticmethod
    def clean_dicom_name(raw_patient_name: str) -> str:
        """
        Normalizes DICOM PatientName tag.
        Strips '^' delimiters, titles, punctuation, and extra whitespace.
        """
        """Normalizes DICOM PatientName tag."""
        name = raw_patient_name.replace("^", " ")
        name = re.sub(r"\b(MR|MRS|MS|MISS|DR|PROF)\.?\b", " ", name, flags=re.IGNORECASE)
        name = re.sub(r"\bPOST\s*OP\b", " ", name, flags=re.IGNORECASE)
        name = re.sub(r"[_\-\.,;:/\\+]", " ", name)
        cleaned = " ".join(name.upper().split())
        return cleaned

    def scan_dicom_repository(self, dicom_dir: Path) -> Dict[str, DicomStudyGroup]:
        """
        Reads every DICOM file in the directory and groups them by unique PatientID.
        Categorizes cine loops (videos), static captures (images), and structured reports (SR).
        """
        """Reads every DICOM file in the directory and groups them by unique PatientID."""
        if not dicom_dir.exists():
            raise FileNotFoundError(f"DICOM directory does not exist: {dicom_dir.resolve()}")

        studies: Dict[str, DicomStudyGroup] = {}

        for file_path in sorted(dicom_dir.iterdir()):
            if not file_path.is_file():
                continue

            try:
                ds = pydicom.dcmread(str(file_path), stop_before_pixels=True, force=True)
                raw_name = str(getattr(ds, "PatientName", "UNKNOWN")).strip()
                patient_id = str(getattr(ds, "PatientID", "UNKNOWN")).strip()
                study_date = str(getattr(ds, "StudyDate", "UNKNOWN")).strip()
                study_id = str(getattr(ds, "StudyID", "UNKNOWN")).strip()
                modality = str(getattr(ds, "Modality", "UNKNOWN")).strip()
                frames = int(getattr(ds, "NumberOfFrames", 1))

                if patient_id not in studies:
                    studies[patient_id] = DicomStudyGroup(
                        raw_patient_name=raw_name,
                        normalized_patient_name=self.clean_dicom_name(raw_name),
                        patient_id=patient_id,
                        study_date=study_date,
                        study_id=study_id,
                        all_files=[],
                        video_files=[],
                        image_files=[],
                        report_files=[],
                        video_frame_counts=[]
                    )

                study = studies[patient_id]
                study.all_files.append(file_path.name)

                if modality == "SR":
                    study.report_files.append(file_path.name)
                elif frames > 1:
                    study.video_files.append(file_path.name)
                    study.video_frame_counts.append(frames)
                else:
                    study.image_files.append(file_path.name)

            except Exception as e:
                logger.warning(f"Skipping unreadable DICOM file {file_path.name}: {e}")

        logger.info(f"Scanned {len(list(dicom_dir.iterdir()))} DICOM files. Found {len(studies)} unique patient studies.")
        return studies

    def scan_icu_folders(self, icu_root: Path) -> List[Tuple[Path, Path]]:
        """
        Scans all patient folders under the ICU root directory.
        Locates the single ECG PDF in each folder.
        """
        """Scans all patient folders under ICU root and locates the single ECG PDF."""
        if not icu_root.exists():
            raise FileNotFoundError(f"ICU root directory does not exist: {icu_root.resolve()}")

        folders = sorted([d for d in icu_root.iterdir() if d.is_dir()])
        icu_pairs = []

        for folder in folders:
            # Case-insensitive search for PDF
            pdfs = [f for f in folder.iterdir() if f.is_file() and f.suffix.lower() == ".pdf"]
            if pdfs:
                icu_pairs.append((folder, pdfs[0]))
            else:
                logger.warning(f"No ECG PDF found in {folder.name}")

        logger.info(f"Found {len(folders)} ICU folders, {len(icu_pairs)} containing an ECG PDF.")
        return icu_pairs

    def match_patients(
        self,
        icu_root: Path,
        dicom_dir: Path
    ) -> List[PatientMatchResult]:
        """
        Executes end-to-end matching between ICU folders and DICOM studies.
        """
        """Executes end-to-end matching between ICU folders and DICOM studies."""
        dicom_studies = self.scan_dicom_repository(dicom_dir)
        icu_pairs = self.scan_icu_folders(icu_root)
        results: List[PatientMatchResult] = []

        for folder, pdf_path in icu_pairs:
            extracted_name = pdf_path.stem
            normalized_name = self.clean_pdf_name(pdf_path.name)

            # Check manual aliases if provided
            lookup_name = self.manual_aliases.get(normalized_name, normalized_name)

            scored_candidates: List[Tuple[float, DicomStudyGroup]] = []
            for study in dicom_studies.values():
                s_ts = fuzz.token_sort_ratio(lookup_name, study.normalized_patient_name)
                s_set = fuzz.token_set_ratio(lookup_name, study.normalized_patient_name)
                s_w = fuzz.WRatio(lookup_name, study.normalized_patient_name)
                best_score = float(max(s_ts, s_set, s_w))
                scored_candidates.append((best_score, study))

            # Rank candidates by score descending
            scored_candidates.sort(key=lambda x: x[0], reverse=True)
            top_score, top_study = scored_candidates[0]
            second_score = scored_candidates[1][0] if len(scored_candidates) > 1 else 0.0

            possible_matches = [(c[1].raw_patient_name, c[0]) for c in scored_candidates[:3]]

            # Apply matching rules
            if top_score >= self.min_similarity:
                if (top_score - second_score) <= self.ambiguity_margin and second_score >= self.min_similarity:
                    status = "Manual Review"
                    reason = f"Ambiguous match: top score ({top_score:.1f}) is within {self.ambiguity_margin}% of second score ({second_score:.1f})"
                else:
                    status = "Matched"
                    reason = f"Similarity score {top_score:.1f}% satisfies threshold ({self.min_similarity}%)"
            else:
                status = "Unmatched"
                reason = f"Score {top_score:.1f}% is below threshold ({self.min_similarity}%). Top candidate: {top_study.raw_patient_name}"

            result = PatientMatchResult(
                folder_name=folder.name,
                extracted_pdf_name=extracted_name,
                normalized_pdf_name=normalized_name,
                matched_dicom_name=top_study.raw_patient_name if status == "Matched" else None,
                patient_id=top_study.patient_id if status == "Matched" else None,
                study_date=top_study.study_date if status == "Matched" else None,
                similarity_score=round(top_score, 1),
                matched_dicom_files=top_study.all_files if status == "Matched" else [],
                video_files=top_study.video_files if status == "Matched" else [],
                status=status,
                possible_matches=possible_matches,
                reason=reason
            )
            results.append(result)

        return results

    def generate_outputs(
        self,
        results: List[PatientMatchResult],
        total_dicom_patients: int,
        manifest_path: Path,
        unmatched_path: Path,
        report_path: Optional[Path] = None,
        icu_root: Optional[Path] = None
    ) -> str:
        """Saves manifest.csv, unmatched.csv, and produces the summary report."""
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        unmatched_path.parent.mkdir(parents=True, exist_ok=True)

        # 1. Build manifest.csv
        manifest_rows = []
        for r in results:
            folder_dir = (icu_root / r.folder_name) if icu_root else None

            fundus_paths = []
            if folder_dir and folder_dir.exists():
                for ext in ["*.jpg", "*.JPG", "*.png", "*.PNG"]:
                    for img_p in folder_dir.glob(ext):
                        fundus_paths.append(str(img_p))
            fundus_paths = sorted(list(set(fundus_paths)))

            has_fundus = len(fundus_paths) > 0
            has_echo = len(r.matched_dicom_files) > 0 and r.status == "Matched"

            if has_fundus and has_echo:
                multimodal_status = "Complete"
            elif has_fundus:
                multimodal_status = "Fundus_Only"
            elif has_echo:
                multimodal_status = "Echo_Only"
            else:
                multimodal_status = "Incomplete"

            manifest_rows.append({
                "PatientID": r.folder_name,
                "Folder": r.folder_name,
                "Cohort": "icu",
                "Extracted_PDF_Name": r.extracted_pdf_name,
                "Normalized_PDF_Name": r.normalized_pdf_name,
                "Matched_DICOM_Name": r.matched_dicom_name or "NONE",
                "DICOM_PatientID": r.patient_id or "NONE",
                "StudyDate": r.study_date or "NONE",
                "SimilarityScore": r.similarity_score,
                "Status": r.status,
                "Has_Fundus": has_fundus,
                "Fundus_Count": len(fundus_paths),
                "Fundus_Paths": ";".join(fundus_paths),
                "Has_Echo": has_echo,
                "Echo_Count": len(r.matched_dicom_files),
                "Echo_Files": ";".join(r.matched_dicom_files),
                "Matched_DICOM_Files": ";".join(r.matched_dicom_files),
                "Multimodal_Status": multimodal_status,
                "Split": "unassigned"
            })
        manifest_df = pd.DataFrame(manifest_rows)
        manifest_df.to_csv(manifest_path, index=False)
        logger.info(f"Saved manifest to {manifest_path} ({len(manifest_df)} patients indexed)")

        # 2. Build unmatched.csv
        unmatched_rows = []
        for r in results:
            if r.status != "Matched":
                unmatched_rows.append({
                    "Folder": r.folder_name,
                    "ExtractedName": r.extracted_pdf_name,
                    "PossibleMatches": ";".join([f"{m[0]}" for m in r.possible_matches]),
                    "SimilarityScores": ";".join([f"{m[1]:.1f}" for m in r.possible_matches]),
                    "Reason": r.reason
                })
        unmatched_df = pd.DataFrame(unmatched_rows)
        unmatched_df.to_csv(unmatched_path, index=False)
        logger.info(f"Saved unmatched report to {unmatched_path}")

        # 3. Generate Summary Report
        matched_count = sum(1 for r in results if r.status == "Matched")
        unmatched_count = len(results) - matched_count
        matched_scores = [r.similarity_score for r in results if r.status == "Matched"]
        avg_score = (sum(matched_scores) / len(matched_scores)) if matched_scores else 0.0

        summary_lines = [
            "=" * 48,
            "          PATIENT MATCHING SUMMARY REPORT          ",
            "=" * 48,
            f"ICU Folders Found      : {len(results)}",
            f"ECG PDFs Found         : {len(results)}",
            f"Unique DICOM Patients  : {total_dicom_patients}",
            "-" * 48,
            f"Matched Patients       : {matched_count}",
            f"Unmatched Patients     : {unmatched_count}",
            f"Average Match Score    : {avg_score:.1f}%",
            "=" * 48,
            "\nMATCHED RECORDS DETAIL:",
            "-" * 48
        ]

        for r in results:
            status_symbol = "[OK]" if r.status == "Matched" else "[--]"
            summary_lines.append(
                f"{status_symbol} {r.folder_name:<7} | {r.normalized_pdf_name:<18} -> "
                f"{r.matched_dicom_name or 'NO MATCH':<18} | "
                f"Score: {r.similarity_score:5.1f}% | Status: {r.status}"
            )

        summary_text = "\n".join(summary_lines)

        if report_path:
            report_path.parent.mkdir(parents=True, exist_ok=True)
            with open(report_path, "w", encoding="utf-8") as f:
                f.write(summary_text)

        return summary_text

