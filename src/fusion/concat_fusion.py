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
