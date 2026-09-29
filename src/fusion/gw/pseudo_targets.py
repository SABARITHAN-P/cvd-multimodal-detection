"""
Barycentric 62-D Echo Pseudo-Target Construction (Decision 021 / 021J)
==========================================================================
Converts a class-specific GW coupling P (n_fundus x n_echo) into one 62-D
"pseudo-target" per TRAINING Fundus patient:

    y_hat_i = sum_j (P_ij / mu_i) * Y_j

Because mu_i = 1/n (uniform Fundus-side marginal), this is exactly:

    y_hat_i = n * sum_j P_ij * Y_j

Each row of the normalized coupling (P_ij / mu_i) sums to 1, so this is a
genuine convex (barycentric) combination of the fixed 62-D Echo target
vectors Y_j -- never a supervised prediction, never a claim of patient-level
correspondence (Decision 021's own scientific-claim boundary).

Pseudo-targets exist ONLY for Fundus patients that were part of the GW
solve (i.e. training patients) -- this module raises rather than silently
producing one for an out-of-sample patient, since that is explicitly the
job of the (not-yet-implemented) Ridge out-of-sample stage, per Decision 021.
"""
from typing import Sequence

import numpy as np

from src.core.exceptions import FeatureExtractionError


def compute_barycentric_pseudo_targets(
    P: np.ndarray,
    Y: np.ndarray,
    mu: np.ndarray = None,
) -> np.ndarray:
    """
    P: (n_fundus, n_echo) GW coupling.
    Y: (n_echo, 62) fixed Echo target vectors, in the same row order as P's
       columns.
    mu: (n_fundus,) Fundus-side marginal used to fit P (defaults to uniform
        1/n_fundus if not given, matching the GW solver's own default).

    Returns: (n_fundus, 62) pseudo-target matrix.

    Raises FeatureExtractionError if shapes are inconsistent, if any row of
    P has (near-)zero mass (division would be undefined), or if the
    resulting normalized row does not sum to ~1 (a defensive check, since a
    P that fails this was never a valid coupling in the first place).
    """
    P = np.asarray(P, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    if P.ndim != 2:
        raise FeatureExtractionError(f"P must be 2D; got shape {P.shape}")
    n_fundus, n_echo = P.shape
    if Y.shape != (n_echo, 62):
        raise FeatureExtractionError(
            f"Y must have shape ({n_echo}, 62) to match P's {n_echo} target columns; got {Y.shape}"
        )
    if not np.all(np.isfinite(P)) or not np.all(np.isfinite(Y)):
        raise FeatureExtractionError("P and Y must be finite (no NaN/Inf)")

    mu = np.full(n_fundus, 1.0 / n_fundus) if mu is None else np.asarray(mu, dtype=np.float64)
    if mu.shape != (n_fundus,):
        raise FeatureExtractionError(f"mu must have shape ({n_fundus},); got {mu.shape}")

    row_mass = P.sum(axis=1)
    if np.any(row_mass < 1e-12):
        raise FeatureExtractionError(
            "One or more coupling rows have (near-)zero total mass; cannot normalize -- "
            "this indicates an invalid/degenerate coupling upstream, not a valid GW solve."
        )
    if not np.allclose(row_mass, mu, atol=1e-4):
        # row_mass should equal mu exactly (up to solver tolerance) for a
        # valid coupling -- i.e. P_ij/mu_i summed over j should be ~1. If
        # not, P's own row marginal did not actually match mu -- surface
        # this rather than silently producing a mis-normalized pseudo-target.
        raise FeatureExtractionError(
            "Coupling row masses do not match the supplied mu within tolerance -- "
            f"max deviation {np.max(np.abs(row_mass - mu)):.3e}. Verify GW convergence "
            "before computing pseudo-targets."
        )

    pseudo_targets = (P / mu[:, None]) @ Y  # (n_fundus, 62)
    return pseudo_targets


def pseudo_targets_for_patients(
    P: np.ndarray,
    Y: np.ndarray,
    fundus_train_ids: Sequence[str],
    echo_target_ids: Sequence[str],
    mu: np.ndarray = None,
) -> dict:
    """Convenience wrapper: returns {fundus_patient_id: 62-D pseudo-target}.

    `fundus_train_ids` must be in the same order as P's rows, and
    `echo_target_ids` in the same order as P's columns / Y's rows -- this
    module does not re-derive that ordering, it only labels the already-
    computed pseudo_targets array.
    """
    if len(fundus_train_ids) != P.shape[0]:
        raise FeatureExtractionError(
            f"fundus_train_ids length ({len(fundus_train_ids)}) must match P.shape[0] ({P.shape[0]})"
        )
    if len(echo_target_ids) != P.shape[1]:
        raise FeatureExtractionError(
            f"echo_target_ids length ({len(echo_target_ids)}) must match P.shape[1] ({P.shape[1]})"
        )
    pseudo = compute_barycentric_pseudo_targets(P, Y, mu=mu)
    return {pid: pseudo[i] for i, pid in enumerate(fundus_train_ids)}
