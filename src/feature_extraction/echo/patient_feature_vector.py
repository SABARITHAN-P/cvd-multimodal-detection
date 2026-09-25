"""
Patient-Level 62-D Echo Feature Vector (A4C + A2C concatenation)
====================================================================
Combines one patient's already-computed A4C and A2C
`view_feature_vector.PatientViewHIMFeatures` records (each a 31-D HIM
vector, produced by the existing, unmodified per-view pipeline) into one
62-dimensional patient-level Echo feature vector, per the approved
methodology decision (`CLAUDE.md` Decision 009;
`docs/echo_feature_extraction_design.md` SS18):

    [A4C_<feature_1>, ..., A4C_<feature_31>, A2C_<feature_1>, ..., A2C_<feature_31>]

Dimensions 1-31 are the A4C view's 31 HIM features (in the exact order
`view_feature_vector.compute_patient_view_him_features` already produced
them -- never re-sorted, re-derived, averaged, pooled, or re-weighted).
Dimensions 32-62 are the A2C view's 31 HIM features, same rule. Each output
feature name is the corresponding per-view feature name prefixed with its
view identifier (e.g. "A4C_mean", "A2C_glcm_contrast_d1_a0"), so view
identity is explicit and the underlying feature concept is never renamed.

This module performs NO feature extraction, resampling, HVG/HIM
computation, healthy-reference selection, scaling, feature selection,
dimensionality reduction, oversampling, or classification -- it only
combines two already-computed PatientViewHIMFeatures records that the
caller obtained from the existing, unmodified `view_feature_vector` module.
It fits no statistic and reads no dataset/manifest itself, so it introduces
no leakage surface of its own.

MISSING A2C: for a patient with no genuine A2C representation (e.g.
`ES000026`, `ES000130` in the HMC-QU cohort), `combine_patient_view_features`
is called with `a2c=None` and returns a `PatientEchoIneligible` record
instead of a `PatientEchoFeatureVector` -- never a 62-D vector with
zero-filled, duplicated, or fabricated A2C values, and never silently
dropped. Callers building the two-view classifier matrix simply filter for
`PatientEchoFeatureVector` results; `PatientEchoIneligible` results remain
available for manifest/audit purposes.
"""

from dataclasses import dataclass
from typing import List, Optional, Union

import numpy as np

from src.core.exceptions import FeatureExtractionError
from src.feature_extraction.echo.view_feature_vector import PatientViewHIMFeatures

EXPECTED_VIEW_LENGTH = 31
A4C_VIEW_LABEL = "A4C"
A2C_VIEW_LABEL = "A2C"


@dataclass(frozen=True)
class PatientEchoFeatureVector:
    """
    One patient's 62-D two-view Echo feature vector.

    Fields:
        patient_id: the patient identifier, taken from the (matching) A4C
            and A2C records.
        label: the patient's class label, if both view records agree on one
            (passthrough metadata; this module performs no labelling logic).
        feature_names: 62 names, `["A4C_" + name for name in a4c.feature_names]`
            followed by `["A2C_" + name for name in a2c.feature_names]` --
            the underlying per-view names and order are never altered.
        values: shape (62,) float64 array; values[:31] == a4c.values,
            values[31:] == a2c.values, exactly (copied, never re-scaled,
            re-weighted, or otherwise transformed).
    """

    patient_id: str
    label: Optional[str]
    feature_names: List[str]
    values: np.ndarray


@dataclass(frozen=True)
class PatientEchoIneligible:
    """
    Result for a patient who cannot form a two-view 62-D vector (currently:
    A2C is missing). NOT a feature vector -- callers must not treat this as
    a zero/placeholder 62-D row. The patient remains fully available in the
    caller's own manifest/audit data; this record only states that the
    two-view representation does not apply to them.
    """

    patient_id: str
    label: Optional[str]
    reason: str
    available_view: str


def combine_patient_view_features(
    a4c: PatientViewHIMFeatures,
    a2c: Optional[PatientViewHIMFeatures],
) -> Union[PatientEchoFeatureVector, PatientEchoIneligible]:
    """
    Combines one patient's A4C and A2C per-view HIM feature records into a
    62-D patient-level vector, or returns a PatientEchoIneligible record if
    `a2c` is None (missing A2C).

    Validation (raises FeatureExtractionError, never silently coerces):
        - `a4c` must have view == "A4C" and exactly 31 finite values.
        - if `a2c` is given: must have view == "A2C", exactly 31 finite
          values, and the SAME patient_id as `a4c` (rejects accidental
          cross-patient pairing). If both records carry a non-None label
          and the labels disagree, this is also rejected -- two records
          for the same patient must not carry conflicting labels.

    Never mutates `a4c`/`a2c` or their `.values` arrays. Deterministic:
    identical input always produces an identical result.
    """
    _validate_view_record(a4c, expected_view=A4C_VIEW_LABEL)

    if a2c is None:
        return PatientEchoIneligible(
            patient_id=a4c.patient_id,
            label=a4c.label,
            reason=(
                "No A2C view representation available for this patient; "
                "the two-view 62-D representation requires both A4C and "
                "A2C, per the approved methodology decision. This patient "
                "remains A4C-only eligible; no A2C values were fabricated, "
                "zero-filled, duplicated, or imputed."
            ),
            available_view=A4C_VIEW_LABEL,
        )

    _validate_view_record(a2c, expected_view=A2C_VIEW_LABEL)

    if a2c.patient_id != a4c.patient_id:
        raise FeatureExtractionError(
            f"Cannot combine A4C and A2C records from different patients: "
            f"A4C patient_id='{a4c.patient_id}' vs A2C patient_id='{a2c.patient_id}'."
        )
    if a4c.label is not None and a2c.label is not None and a4c.label != a2c.label:
        raise FeatureExtractionError(
            f"A4C and A2C records for patient '{a4c.patient_id}' carry "
            f"conflicting labels: A4C label='{a4c.label}' vs A2C label='{a2c.label}'."
        )

    feature_names = [f"{A4C_VIEW_LABEL}_{name}" for name in a4c.feature_names] + [
        f"{A2C_VIEW_LABEL}_{name}" for name in a2c.feature_names
    ]
    values = np.concatenate([a4c.values, a2c.values]).astype(np.float64)

    return PatientEchoFeatureVector(
        patient_id=a4c.patient_id,
        label=a4c.label if a4c.label is not None else a2c.label,
        feature_names=feature_names,
        values=values,
    )


def _validate_view_record(record: PatientViewHIMFeatures, *, expected_view: str) -> None:
    if record.view != expected_view:
        raise FeatureExtractionError(
            f"Expected a '{expected_view}' view record for patient "
            f"'{record.patient_id}'; got view='{record.view}'."
        )
    if len(record.feature_names) != EXPECTED_VIEW_LENGTH:
        raise FeatureExtractionError(
            f"'{expected_view}' record for patient '{record.patient_id}' must have "
            f"exactly {EXPECTED_VIEW_LENGTH} feature names; got {len(record.feature_names)}."
        )
    values = np.asarray(record.values, dtype=np.float64)
    if values.shape != (EXPECTED_VIEW_LENGTH,):
        raise FeatureExtractionError(
            f"'{expected_view}' record for patient '{record.patient_id}' must have "
            f"exactly {EXPECTED_VIEW_LENGTH} values; got shape {values.shape}."
        )
    if not np.all(np.isfinite(values)):
        raise FeatureExtractionError(
            f"'{expected_view}' record for patient '{record.patient_id}' contains "
            f"non-finite (NaN/Inf) value(s); rejected."
        )
