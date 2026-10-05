"""
Experimental View-Ablation Patient Cohorts (A4C-only / A2C-only / A4C+A2C)
=============================================================================
Reads the frozen Echo patient manifest (outputs/reports/echo_hmcqu/patient_manifest.csv)
DIRECTLY, rather than through src.feature_extraction.echo.echo_patient_universe
(which only returns the two-view primary cohort of 130 patients) -- that module is
not modified here; this is a separate, experiment-local loader needed because the
view-ablation study requires an A4C-only cohort (every patient with a usable A4C
video, regardless of A2C availability) and an A2C-only cohort (every patient with a
non-TAU-extension A2C video, regardless of A4C availability) that
echo_patient_universe.load_patient_universe cannot produce.

PATIENT-LEVEL LABEL: every cohort below uses the same canonical patient-level label
as the frozen pipeline -- the A4C view's own video label (CLAUDE.md Decision 011,
Rule A: "non-MI" -> 0, "MI" -> 1) -- even for the A2C-only arm. This is a deliberate
choice to keep the three view-ablation arms' ground truth comparable (same patient
gets the same label in every arm it appears in); the A4C-only *video content* is
still never used as a feature in the A2C-only arm, only as the label source, which
mirrors how the frozen pipeline already uses the A4C label for A2C's own per-view
HIM record (patient_feature_vector.py's conflicting-label check).

TAU EXTENSION: per CLAUDE.md Decision 009, HMC-QU-TAU/2CH_Extension A2C clips are
never treated as a main A2C view; they are excluded from the A2C-only cohort here,
exactly as they are from the frozen two-view primary cohort.

This module performs NO video reading, preprocessing, or feature extraction.
"""

from pathlib import Path
from typing import Union

import pandas as pd

from src.core.exceptions import FeatureExtractionError

DEFAULT_MANIFEST_PATH = "outputs/reports/echo_hmcqu/patient_manifest.csv"
_LABEL_MAP = {"non-mi": 0, "mi": 1}


def _as_bool(series: pd.Series) -> pd.Series:
    return series.map(lambda v: str(v).strip().lower() == "true")


def _non_empty_str(series: pd.Series) -> pd.Series:
    return series.map(lambda v: isinstance(v, str) and v.strip() != "" and v.strip().lower() != "nan")


def _derive_label(video_label_series: pd.Series, *, patient_ids: pd.Series, view_name: str) -> pd.Series:
    normalized = video_label_series.str.strip().str.lower()
    unrecognized = patient_ids[~normalized.isin(_LABEL_MAP.keys())].tolist()
    if unrecognized:
        raise FeatureExtractionError(
            f"Patient(s) with a {view_name}_video_label outside {{'MI', 'non-MI'}}: {unrecognized}"
        )
    return normalized.map(_LABEL_MAP).astype(int)


def _group_id(df: pd.DataFrame, dup_col: str) -> pd.Series:
    dup = df[dup_col].where(_non_empty_str(df[dup_col]), other=pd.NA)
    group = dup.fillna(df["patient_id"])
    if group.isna().any() or (group.astype(str).str.strip() == "").any():
        raise FeatureExtractionError(f"Internal error: null/empty group_id derived from '{dup_col}'.")
    return group


def _load_manifest(manifest_path: Union[str, Path]) -> pd.DataFrame:
    manifest_path = Path(manifest_path)
    if not manifest_path.exists():
        raise FeatureExtractionError(f"Echo patient manifest not found: {manifest_path}")
    return pd.read_csv(manifest_path, dtype=str, keep_default_na=False)


def load_a4c_only_cohort(manifest_path: Union[str, Path] = DEFAULT_MANIFEST_PATH) -> pd.DataFrame:
    """
    Every patient with a usable A4C video, regardless of A2C availability.
    Columns: patient_id, label, a4c_path, dup_group_id, group_id.
    """
    manifest_df = _load_manifest(manifest_path)
    a4c_available = _as_bool(manifest_df["a4c_available"])
    df = manifest_df.loc[a4c_available].copy().reset_index(drop=True)
    if df.empty:
        raise FeatureExtractionError("A4C-only cohort filter produced zero patients.")

    missing_path = df.loc[~_non_empty_str(df["a4c_path"]), "patient_id"].tolist()
    if missing_path:
        raise FeatureExtractionError(f"A4C-available patient(s) missing a4c_path: {missing_path}")

    label = _derive_label(df["a4c_video_label"], patient_ids=df["patient_id"], view_name="a4c")
    dup_group_id = df["a4c_dup_group_id"].where(_non_empty_str(df["a4c_dup_group_id"]), other=pd.NA)

    return pd.DataFrame(
        {
            "patient_id": df["patient_id"],
            "label": label,
            "a4c_path": df["a4c_path"],
            "a4c_cycle_start": df["a4c_cycle_start"].astype(int),
            "a4c_cycle_end": df["a4c_cycle_end"].astype(int),
            "dup_group_id": dup_group_id,
            "group_id": _group_id(df.assign(a4c_dup_group_id=dup_group_id), "a4c_dup_group_id"),
        }
    ).reset_index(drop=True)


def load_a2c_only_cohort(manifest_path: Union[str, Path] = DEFAULT_MANIFEST_PATH) -> pd.DataFrame:
    """
    Every patient with a usable, non-TAU-extension A2C video, regardless of
    A4C availability. Label is still the A4C video's own label (see module
    docstring). Columns: patient_id, label, a2c_path, dup_group_id, group_id.
    """
    manifest_df = _load_manifest(manifest_path)
    a2c_available = _as_bool(manifest_df["a2c_available"])
    a2c_tau_extension = _as_bool(manifest_df["a2c_tau_extension"])
    df = manifest_df.loc[a2c_available & ~a2c_tau_extension].copy().reset_index(drop=True)
    if df.empty:
        raise FeatureExtractionError("A2C-only cohort filter produced zero patients.")

    missing_path = df.loc[~_non_empty_str(df["a2c_path"]), "patient_id"].tolist()
    if missing_path:
        raise FeatureExtractionError(f"A2C-available patient(s) missing a2c_path: {missing_path}")

    missing_a4c_label = df.loc[~_non_empty_str(df["a4c_video_label"]), "patient_id"].tolist()
    if missing_a4c_label:
        raise FeatureExtractionError(
            f"A2C-only cohort patient(s) missing the canonical A4C-derived label: {missing_a4c_label}"
        )
    label = _derive_label(df["a4c_video_label"], patient_ids=df["patient_id"], view_name="a4c")
    dup_group_id = df["a2c_dup_group_id"].where(_non_empty_str(df["a2c_dup_group_id"]), other=pd.NA)

    return pd.DataFrame(
        {
            "patient_id": df["patient_id"],
            "label": label,
            "a2c_path": df["a2c_path"],
            "a2c_cycle_start": df["a2c_cycle_start"].astype(int),
            "a2c_cycle_end": df["a2c_cycle_end"].astype(int),
            "dup_group_id": dup_group_id,
            "group_id": _group_id(df.assign(a2c_dup_group_id=dup_group_id), "a2c_dup_group_id"),
        }
    ).reset_index(drop=True)


def load_two_view_cohort(manifest_path: Union[str, Path] = DEFAULT_MANIFEST_PATH) -> pd.DataFrame:
    """
    The A4C+A2C arm's cohort: delegates to the frozen, already-validated
    echo_patient_universe.load_patient_universe (130-patient primary
    cohort) -- reused unmodified, not reimplemented here -- then enriches
    the result (read-only join, no mutation of the frozen loader) with each
    view's cycle_start/cycle_end from the raw manifest, needed only by the
    cycle-restricted preprocessing variant (cycle_preprocessing.py).
    """
    from src.feature_extraction.echo.echo_patient_universe import load_patient_universe

    cohort = load_patient_universe(manifest_path)
    manifest_df = _load_manifest(manifest_path)
    cycle_cols = manifest_df[["patient_id", "a4c_cycle_start", "a4c_cycle_end", "a2c_cycle_start", "a2c_cycle_end"]].copy()
    merged = cohort.merge(cycle_cols, on="patient_id", how="left", validate="one_to_one")
    cycle_columns = ("a4c_cycle_start", "a4c_cycle_end", "a2c_cycle_start", "a2c_cycle_end")
    missing = merged[merged[list(cycle_columns)].isna().any(axis=1) | (merged[list(cycle_columns)] == "").any(axis=1)]
    if not missing.empty:
        raise FeatureExtractionError(
            f"Internal error: two-view cohort patient(s) missing cycle columns after merge: "
            f"{missing['patient_id'].tolist()}"
        )
    for col in cycle_columns:
        merged[col] = merged[col].astype(int)
    return merged
