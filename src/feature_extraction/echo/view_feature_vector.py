"""
Patient-View HIM Feature Vector Orchestration (Echo, one view at a time)
===========================================================================
Composes the already-validated Echo modules -- temporal_resampling, hvg,
him_distance -- into one 31-dimensional HIM feature vector for ONE
(patient, view) pair:

    31 temporal feature sequences (frame_features.extract_temporal_feature_sequences)
        -> resample each to 50 (temporal_resampling.resample_to_fixed_length)
        -> build one HVG per channel (hvg.build_hvg)
        -> HIM distance to that channel's fold-scoped healthy representative
           (him_distance.compute_him_distance, against a graph already
           selected by healthy_reference.select_healthy_representative)
        -> 31 scalar HIM values, in the same channel order frame_features.py
           itself defines.

This module does not compute frame-level features, does not resample, does
not build HVGs, and does not compute HIM itself -- it only calls the
existing, already-validated functions from those modules, once per channel,
and assembles their outputs into one ordered record. Nothing here changes
frame_features.py, temporal_resampling.py, hvg.py, him_distance.py, or
healthy_reference.py.

SCOPE (deliberately limited to one view): combining a patient's A4C and A2C
results into one patient-level vector, and how the 2 A4C-only patients
should be represented at the feature level, are NOT decided anywhere in the
repository -- see docs/echo_feature_extraction_design.md SS16 ("Options ...
contribute more values per view, with counts still undetermined") and
docs/echo_supervisor_questions.md ("the exact combination rule ... is not
decided"). docs/echo_preprocessing_design.md SS9 additionally already
forbids fabricating/zero-filling a missing A2C representation, requiring
instead an explicit typed "missing" state -- but does not specify what the
feature-level record should contain in that case. Per instruction, this
module stops at the per-view vector and does not invent either the
view-combination rule or the missing-view feature encoding.

LEAKAGE SAFETY: `healthy_representatives` must be supplied by the caller,
already selected from ONLY that CV fold's training-fold Normal patients
(via healthy_reference.select_healthy_representative, called once per
channel, once per fold, by the caller). This module builds no reference
itself, reads no dataset/manifest, and does not distinguish training from
validation/test patients -- it is the caller's responsibility to never pass
a reference selected from validation/test data, exactly as with
FundusHealthyReferenceManager and the healthy_reference module it wraps.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

from src.core.exceptions import FeatureExtractionError
from src.feature_extraction.echo.him_distance import (
    DEFAULT_GAMMA,
    DEFAULT_XI,
    build_spectral_cache,
    compute_him_distance,
)
from src.feature_extraction.echo.hvg import build_hvg
from src.feature_extraction.echo.temporal_resampling import resample_to_fixed_length


@dataclass(frozen=True)
class PatientViewHIMFeatures:
    """
    One (patient, view) HIM feature record.

    Fields:
        patient_id: the patient identifier, carried through unchanged (this
            module never derives or normalizes it).
        view: the view label (e.g. "A4C"/"A2C"), carried through unchanged.
        label: the patient's class label, if the caller supplies one (kept
            purely as passthrough metadata -- this module performs no
            labelling logic).
        feature_names: the 31 channel names, in the exact order frame_features.py
            itself produces them (7 first-order metrics, then 24 GLCM
            channels ordered by distance, then angle, then property) --
            taken directly from the `temporal_sequences` argument's own key
            order, never re-sorted or re-derived here.
        values: shape (len(feature_names),) float64 array; values[k] is the
            HIM distance between channel feature_names[k]'s patient-view
            HVG and that channel's supplied healthy representative HVG.
        xi_used, gamma_used: the HIM parameters used for every channel in
            this record.
    """

    patient_id: str
    view: str
    label: Optional[str]
    feature_names: List[str]
    values: np.ndarray
    xi_used: float
    gamma_used: float


def compute_patient_view_him_features(
    patient_id: str,
    view: str,
    temporal_sequences: Dict[str, np.ndarray],
    healthy_representatives: Dict[str, np.ndarray],
    *,
    label: Optional[str] = None,
    xi: float = DEFAULT_XI,
    gamma: float = DEFAULT_GAMMA,
) -> PatientViewHIMFeatures:
    """
    Builds one PatientViewHIMFeatures record for one (patient, view) pair.

    `temporal_sequences` must be the direct output of
    frame_features.extract_temporal_feature_sequences for this patient's
    this view's video (channel name -> variable-length 1D array; any length
    >= 1, per that function's own contract). Its key order is used as the
    canonical, deterministic feature ordering for the returned record --
    this module never re-sorts or re-derives the channel list, so the
    output column order always matches frame_features.py's own definition.

    `healthy_representatives` must contain, for every key present in
    `temporal_sequences`, that channel's fold-scoped healthy representative
    HVG adjacency matrix (from healthy_reference.select_healthy_representative,
    called once per channel by the caller, using only that fold's
    training-fold Normal patients -- see module docstring). Extra keys
    beyond what `temporal_sequences` needs are ignored; any channel missing
    from `healthy_representatives` raises FeatureExtractionError rather than
    silently skipping that channel or substituting a different one.

    For each channel, independently: resamples the sequence to exactly 50
    values, builds that channel's HVG, builds that channel's healthy
    representative's HVG spectral cache, and computes the HIM distance
    between the two. Channels are never combined, averaged, or compared
    using another channel's representative.

    Raises FeatureExtractionError for: an empty `temporal_sequences`; any
    channel present in `temporal_sequences` but absent from
    `healthy_representatives`; any per-channel validation failure already
    enforced by resample_to_fixed_length / build_hvg / build_spectral_cache
    (propagated unchanged, not re-wrapped).

    Never mutates `temporal_sequences`, its arrays, or
    `healthy_representatives`. Deterministic: identical input always
    produces an identical result.
    """
    if not patient_id:
        raise FeatureExtractionError("patient_id must be a non-empty string")
    if not view:
        raise FeatureExtractionError("view must be a non-empty string")
    if len(temporal_sequences) == 0:
        raise FeatureExtractionError(
            f"Cannot build a HIM feature vector for patient '{patient_id}' view "
            f"'{view}' from zero temporal feature channels."
        )

    feature_names = list(temporal_sequences.keys())
    missing = [name for name in feature_names if name not in healthy_representatives]
    if missing:
        raise FeatureExtractionError(
            f"Missing healthy representative(s) for channel(s) {missing} needed by "
            f"patient '{patient_id}' view '{view}'; every channel present in "
            f"temporal_sequences must have its own fold-scoped representative."
        )

    values = np.empty(len(feature_names), dtype=np.float64)
    for idx, name in enumerate(feature_names):
        resampled = resample_to_fixed_length(temporal_sequences[name])
        patient_graph = build_hvg(resampled)
        patient_cache = build_spectral_cache(patient_graph, gamma=gamma)
        representative_cache = build_spectral_cache(healthy_representatives[name], gamma=gamma)
        values[idx] = compute_him_distance(
            patient_cache, representative_cache, xi=xi, gamma=gamma
        ).HIM

    return PatientViewHIMFeatures(
        patient_id=patient_id,
        view=view,
        label=label,
        feature_names=feature_names,
        values=values,
        xi_used=xi,
        gamma_used=gamma,
    )
