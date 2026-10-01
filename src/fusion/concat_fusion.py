"""
136D Class-Conditional Echo Feature Fusion (Decision 022 / 022A)
=============================================================================
Constructs the frozen fused representation for a Fundus patient:

    [Fundus Baseline 12D | Estimated Normal Echo 62D | Estimated Abnormal Echo 62D]
    = 136D

Purely deterministic concatenation of already-computed, fold-valid inputs --
this module never fits, refits, or touches GW, Ridge, or any scaler, and it
never sees or uses a patient's true label. Both class-conditional Echo
estimates are always retained; there is no selection mechanism here.

Inputs are expected to come from the existing Decision 021K interfaces:
`ClassRidgeMapping.predict()` (src/fusion/gw/ridge_mapping.py), called once
per class on the same Fundus feature the caller also supplies here as
`fundus_baseline`.
"""
import numpy as np

from src.core.exceptions import FeatureExtractionError

FUNDUS_DIM = 12
ECHO_DIM = 62
FUSED_DIM = FUNDUS_DIM + 2 * ECHO_DIM  # 136

FUNDUS_SLICE = slice(0, FUNDUS_DIM)
NORMAL_ECHO_SLICE = slice(FUNDUS_DIM, FUNDUS_DIM + ECHO_DIM)
ABNORMAL_ECHO_SLICE = slice(FUNDUS_DIM + ECHO_DIM, FUSED_DIM)


def fuse_patient_features(
    fundus_baseline: np.ndarray,
    echo_hat_normal: np.ndarray,
    echo_hat_abnormal: np.ndarray,
) -> np.ndarray:
    """
    Concatenates [fundus_baseline | echo_hat_normal | echo_hat_abnormal] into
    the frozen 136-D fused representation, in that exact block order.

    Accepts either a single patient (1-D inputs, shapes (12,), (62,), (62,))
    or a batch (2-D inputs, shapes (n,12), (n,62), (n,62)); returns the
    matching shape ((136,) or (n,136)).

    Raises FeatureExtractionError on dimension mismatches or non-finite
    input. Accepts no label argument of any kind -- there is nothing here
    for a caller to pass a true label through.
    """
    fundus_baseline = np.asarray(fundus_baseline, dtype=np.float64)
    echo_hat_normal = np.asarray(echo_hat_normal, dtype=np.float64)
    echo_hat_abnormal = np.asarray(echo_hat_abnormal, dtype=np.float64)

    if fundus_baseline.ndim not in (1, 2):
        raise FeatureExtractionError(f"fundus_baseline must be 1-D or 2-D, got shape {fundus_baseline.shape}")
    if fundus_baseline.ndim != echo_hat_normal.ndim or fundus_baseline.ndim != echo_hat_abnormal.ndim:
        raise FeatureExtractionError(
            f"all three inputs must share the same number of dimensions (all 1-D or all 2-D), "
            f"got fundus={fundus_baseline.ndim}D, normal={echo_hat_normal.ndim}D, abnormal={echo_hat_abnormal.ndim}D"
        )

    axis = 0 if fundus_baseline.ndim == 1 else 1
    for name, arr, expected in [
        ("fundus_baseline", fundus_baseline, FUNDUS_DIM),
        ("echo_hat_normal", echo_hat_normal, ECHO_DIM),
        ("echo_hat_abnormal", echo_hat_abnormal, ECHO_DIM),
    ]:
        if arr.shape[axis] != expected:
            raise FeatureExtractionError(f"{name} must have dimension {expected} along axis {axis}, got shape {arr.shape}")

    if fundus_baseline.ndim == 2:
        n = fundus_baseline.shape[0]
        if echo_hat_normal.shape[0] != n or echo_hat_abnormal.shape[0] != n:
            raise FeatureExtractionError(
                f"batch size mismatch: fundus={fundus_baseline.shape[0]}, "
                f"normal={echo_hat_normal.shape[0]}, abnormal={echo_hat_abnormal.shape[0]}"
            )

    for name, arr in [
        ("fundus_baseline", fundus_baseline),
        ("echo_hat_normal", echo_hat_normal),
        ("echo_hat_abnormal", echo_hat_abnormal),
    ]:
        if not np.all(np.isfinite(arr)):
            raise FeatureExtractionError(f"{name} contains NaN/Inf")

    fused = np.concatenate([fundus_baseline, echo_hat_normal, echo_hat_abnormal], axis=axis)
    assert fused.shape[axis] == FUSED_DIM
    return fused


# ---------------------------------------------------------------------------
# ORS-EMD-augmented fusion -- new experiment, NOT part of the frozen Decision
# 022/022A pipeline. Concatenates
#   [Fundus Baseline 12D | RGB ORS-EMD distances 2D | Normal Echo est 62D | Abnormal Echo est 62D]
#   = 138D
# instead of the frozen 136D vector, so the final classifier input also
# carries the 2 ORS-EMD representative-distance features, not just the GW
# coupling learned from the augmented cost matrix
# (see src/fusion/gw/costs.py::compute_fundus_cost_matrix_ors_emd_augmented).
# ---------------------------------------------------------------------------

ORS_EMD_DIM = 2
FUSED_DIM_ORS_EMD_AUGMENTED = FUNDUS_DIM + ORS_EMD_DIM + 2 * ECHO_DIM  # 138

FUNDUS_SLICE_AUGMENTED = slice(0, FUNDUS_DIM)
ORS_EMD_SLICE = slice(FUNDUS_DIM, FUNDUS_DIM + ORS_EMD_DIM)
NORMAL_ECHO_SLICE_AUGMENTED = slice(FUNDUS_DIM + ORS_EMD_DIM, FUNDUS_DIM + ORS_EMD_DIM + ECHO_DIM)
ABNORMAL_ECHO_SLICE_AUGMENTED = slice(FUNDUS_DIM + ORS_EMD_DIM + ECHO_DIM, FUSED_DIM_ORS_EMD_AUGMENTED)


def fuse_patient_features_ors_emd_augmented(
    fundus_baseline: np.ndarray,
    ors_emd_distances: np.ndarray,
    echo_hat_normal: np.ndarray,
    echo_hat_abnormal: np.ndarray,
) -> np.ndarray:
    """
    Concatenates [fundus_baseline | ors_emd_distances | echo_hat_normal |
    echo_hat_abnormal] into the 138-D ORS-EMD-augmented fused representation,
    in that exact block order. `ors_emd_distances` must be the patient's
    RGB ORS-EMD [d_normal, d_abnormal] representative-distance pair (see
    `src.fusion.gw.costs.compute_ors_emd_representative_distances`).

    Accepts either a single patient (1-D inputs, shapes (12,), (2,), (62,),
    (62,)) or a batch (2-D inputs, shapes (n,12), (n,2), (n,62), (n,62));
    returns the matching shape ((138,) or (n,138)). Accepts no label
    argument, same as `fuse_patient_features`.
    """
    fundus_baseline = np.asarray(fundus_baseline, dtype=np.float64)
    ors_emd_distances = np.asarray(ors_emd_distances, dtype=np.float64)
    echo_hat_normal = np.asarray(echo_hat_normal, dtype=np.float64)
    echo_hat_abnormal = np.asarray(echo_hat_abnormal, dtype=np.float64)

    dims = {fundus_baseline.ndim, ors_emd_distances.ndim, echo_hat_normal.ndim, echo_hat_abnormal.ndim}
    if dims != {1} and dims != {2}:
        raise FeatureExtractionError(
            f"all four inputs must share the same number of dimensions (all 1-D or all 2-D), "
            f"got fundus={fundus_baseline.ndim}D, ors_emd={ors_emd_distances.ndim}D, "
            f"normal={echo_hat_normal.ndim}D, abnormal={echo_hat_abnormal.ndim}D"
        )

    axis = 0 if fundus_baseline.ndim == 1 else 1
    for name, arr, expected in [
        ("fundus_baseline", fundus_baseline, FUNDUS_DIM),
        ("ors_emd_distances", ors_emd_distances, ORS_EMD_DIM),
        ("echo_hat_normal", echo_hat_normal, ECHO_DIM),
        ("echo_hat_abnormal", echo_hat_abnormal, ECHO_DIM),
    ]:
        if arr.shape[axis] != expected:
            raise FeatureExtractionError(f"{name} must have dimension {expected} along axis {axis}, got shape {arr.shape}")

    if fundus_baseline.ndim == 2:
        n = fundus_baseline.shape[0]
        if ors_emd_distances.shape[0] != n or echo_hat_normal.shape[0] != n or echo_hat_abnormal.shape[0] != n:
            raise FeatureExtractionError(
                f"batch size mismatch: fundus={fundus_baseline.shape[0]}, ors_emd={ors_emd_distances.shape[0]}, "
                f"normal={echo_hat_normal.shape[0]}, abnormal={echo_hat_abnormal.shape[0]}"
            )

    for name, arr in [
        ("fundus_baseline", fundus_baseline),
        ("ors_emd_distances", ors_emd_distances),
        ("echo_hat_normal", echo_hat_normal),
        ("echo_hat_abnormal", echo_hat_abnormal),
    ]:
        if not np.all(np.isfinite(arr)):
            raise FeatureExtractionError(f"{name} contains NaN/Inf")

    fused = np.concatenate([fundus_baseline, ors_emd_distances, echo_hat_normal, echo_hat_abnormal], axis=axis)
    assert fused.shape[axis] == FUSED_DIM_ORS_EMD_AUGMENTED
    return fused
