"""
Echo Primary Two-View Patient Universe (fold-agnostic, leakage-free by construction)
=======================================================================================
Loads the frozen Echo patient manifest (outputs/reports/echo_hmcqu/patient_manifest.csv,
produced by src/data_ingestion/echo_hmcqu_manifest.py -- not touched here) and restricts
it to the approved primary two-view cohort (CLAUDE.md Decision 009):

    a4c_available == True
    AND a2c_available == True
    AND a2c_tau_extension == False

No additional filtering is applied: patients are never dropped for QC flags, outlier
geometry, filename-flag audit status, or any other reason -- e.g. ES000071's
NONSTANDARD_RESOLUTION / NONSTANDARD_FPS / LAYOUT_TOP_BANNER flags are metadata only
and never cause exclusion here.

PATIENT-LEVEL LABEL (CLAUDE.md Decision 011): the manifest carries per-VIEW labels
(a4c_video_label, a2c_video_label) that disagree for 21.9% of dual-view patients
(docs/echo_label_rule_analysis.md); there is no patient-level label anywhere in the
source dataset. Per Decision 011, the patient-level label is the A4C view's own label
(Rule A): "non-MI" -> 0 (Normal), "MI" -> 1 (Abnormal). This is the same `label` value
used for BOTH the A4C and A2C per-view HIM feature records of a given patient, so that
patient_feature_vector.combine_patient_view_features' conflicting-label check (which
compares the two records' labels, not the two views' own raw video labels) never fires
spuriously on the known A4C/A2C view-label disagreements.

CV GROUPING KEY: computed strictly AFTER the primary-cohort filter (a duplicate whose
only other member falls outside the primary cohort, e.g. ES000174, must not force
ES000089 into anything other than its own singleton group). Per CLAUDE.md Decision 010:
group_id = dup_group_id if present and non-empty, else patient_id.

This module performs NO video reading, NO preprocessing, NO feature extraction, and NO
CV splitting -- it only builds the leakage-free patient-level table those later stages
consume. It never modifies the manifest file itself.
"""

from pathlib import Path
from typing import Union

import pandas as pd

from src.core.exceptions import FeatureExtractionError

DEFAULT_MANIFEST_PATH = "outputs/reports/echo_hmcqu/patient_manifest.csv"
EXPECTED_PRIMARY_COHORT_SIZE = 130

_LABEL_MAP = {"non-mi": 0, "mi": 1}


def _as_bool(series: pd.Series) -> pd.Series:
    """Robustly interprets a manifest column as boolean regardless of whether pandas'
    CSV parser already inferred dtype=bool or left it as an object/str column (which
    happens when the column also contains empty/NaN values for unavailable views)."""
    return series.map(lambda v: str(v).strip().lower() == "true")


def _non_empty_str(series: pd.Series) -> pd.Series:
    return series.map(lambda v: isinstance(v, str) and v.strip() != "" and v.strip().lower() != "nan")


def load_patient_universe(
    manifest_path: Union[str, Path] = DEFAULT_MANIFEST_PATH,
    *,
    expected_cohort_size: int = EXPECTED_PRIMARY_COHORT_SIZE,
) -> pd.DataFrame:
    """
    Builds the leakage-free primary two-view Echo patient universe.

    Returns a DataFrame with one row per primary-cohort patient and columns:
        patient_id, label, a4c_video_label, a2c_video_label, a4c_path, a2c_path,
        dup_group_id, group_id

    Raises FeatureExtractionError if:
        - the manifest file does not exist;
        - any resulting patient_id is duplicated;
        - the resulting cohort size != expected_cohort_size (set expected_cohort_size=None
          to skip this check, e.g. if the manifest is intentionally a different size in a
          test fixture);
        - any row is missing a non-empty a4c_path or a2c_path;
        - any row's a4c_video_label is not one of {"MI", "non-MI"} (case-insensitive);
        - any resulting group_id is null/empty.
    """
    manifest_path = Path(manifest_path)
    if not manifest_path.exists():
        raise FeatureExtractionError(f"Echo patient manifest not found: {manifest_path}")

    manifest_df = pd.read_csv(manifest_path, dtype=str, keep_default_na=False)

    a4c_available = _as_bool(manifest_df["a4c_available"])
    a2c_available = _as_bool(manifest_df["a2c_available"])
    a2c_tau_extension = _as_bool(manifest_df["a2c_tau_extension"])

    primary_mask = a4c_available & a2c_available & ~a2c_tau_extension
    primary_df = manifest_df.loc[primary_mask].copy().reset_index(drop=True)

    if primary_df.empty:
        raise FeatureExtractionError(
            "Primary Echo cohort filter (a4c_available AND a2c_available AND NOT "
            "a2c_tau_extension) produced zero patients; check the manifest path/content."
        )

    duplicated_ids = primary_df["patient_id"][primary_df["patient_id"].duplicated()].tolist()
    if duplicated_ids:
        raise FeatureExtractionError(
            f"Primary Echo cohort contains duplicate patient_id value(s): {sorted(set(duplicated_ids))}"
        )

    if expected_cohort_size is not None and len(primary_df) != expected_cohort_size:
        raise FeatureExtractionError(
            f"Primary Echo cohort filter produced {len(primary_df)} patients; expected exactly "
            f"{expected_cohort_size} (CLAUDE.md Decision 009). This mismatch means the manifest "
            f"content has changed or the filter is no longer correct -- stop and investigate "
            f"rather than silently proceeding with a different cohort size."
        )

    for column in ("a4c_path", "a2c_path"):
        missing = primary_df.loc[~_non_empty_str(primary_df[column]), "patient_id"].tolist()
        if missing:
            raise FeatureExtractionError(
                f"Primary-cohort patient(s) missing a non-empty '{column}' in the manifest: {missing}"
            )

    normalized_a4c_label = primary_df["a4c_video_label"].str.strip().str.lower()
    unrecognized = primary_df.loc[~normalized_a4c_label.isin(_LABEL_MAP.keys()), "patient_id"].tolist()
    if unrecognized:
        raise FeatureExtractionError(
            f"Primary-cohort patient(s) with an a4c_video_label outside {{'MI', 'non-MI'}} "
            f"(cannot apply Decision 011's A4C-only patient-level label rule): {unrecognized}"
        )
    label = normalized_a4c_label.map(_LABEL_MAP).astype(int)

    dup_group_id = primary_df["dup_group_ids"].where(_non_empty_str(primary_df["dup_group_ids"]), other=pd.NA)
    group_id = dup_group_id.fillna(primary_df["patient_id"])

    if group_id.isna().any() or (group_id.astype(str).str.strip() == "").any():
        raise FeatureExtractionError("Internal error: one or more computed group_id values are null/empty.")

    universe = pd.DataFrame(
        {
            "patient_id": primary_df["patient_id"],
            "label": label,
            "a4c_video_label": primary_df["a4c_video_label"],
            "a2c_video_label": primary_df["a2c_video_label"],
            "a4c_path": primary_df["a4c_path"],
            "a2c_path": primary_df["a2c_path"],
            "dup_group_id": dup_group_id,
            "group_id": group_id,
        }
    ).reset_index(drop=True)

    return universe
