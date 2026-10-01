"""
Class-Conditional GW Orchestration, One Outer Fundus Fold (Decision 021J)
=============================================================================
Ties together costs.py (C_X/C_Y), solver.py (entropic GW) and
pseudo_targets.py (barycentric pseudo-targets) into the two class-specific
transport problems -- Normal and Abnormal -- for ONE Fundus outer CV fold.

LEAKAGE BOUNDARY (enforced explicitly, not merely by convention):
    - Only D_train^f Fundus patients (this fold's training partition) may
      be passed as `fundus_train_ids`. This module has no way to detect a
      caller's mistake here -- the caller (the eventual fold-orchestration
      driver, not yet implemented) is responsible for supplying only
      training-fold patients, exactly as every other fold-scoped component
      in this project already requires of its own caller
      (healthy_reference.py, FundusHealthyReferenceManager, etc.).
    - The Echo target cohort must be the fixed T_GENOT roster (Decision 016)
      -- this module accepts it as a plain argument and does not read or
      regenerate the roster itself, so it cannot accidentally include T_test
      or AIIMS patients unless the caller passes them in by mistake.
    - This module NEVER accepts or reads Fundus validation-fold patients,
      T_test, or AIIMS patient IDs under any parameter name.

Does NOT implement Ridge or any downstream stage.
"""
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Union

import numpy as np
import pandas as pd

from src.core.exceptions import FeatureExtractionError
from src.fusion.gw.costs import (
    compute_echo_cost_matrix,
    compute_echo_patient_graphs,
    compute_fundus_cost_matrix,
    compute_fundus_cost_matrix_ors_emd_augmented,
)
from src.fusion.gw.pseudo_targets import compute_barycentric_pseudo_targets
from src.fusion.gw.solver import GWResult, entropic_gw


@dataclass(frozen=True)
class ClassGWOutput:
    class_label: str
    fundus_ids: List[str]
    echo_ids: List[str]
    C_X: np.ndarray
    C_Y: np.ndarray
    gw_result: GWResult
    pseudo_targets: Dict[str, np.ndarray]  # {fundus_patient_id: 62-D vector}


def run_class_conditional_gw(
    class_label: str,
    fundus_train_ids: Sequence[str],
    fundus_patients_df: pd.DataFrame,
    fundus_bands_config: List[Dict],
    echo_target_ids: Sequence[str],
    echo_target_vectors: Dict[str, np.ndarray],
    echo_graphs_by_patient: Dict[str, Dict[str, np.ndarray]],
    eps: float = 0.01,
    sinkhorn_iters: int = 200,
    marginal_tol: float = 1e-6,
) -> ClassGWOutput:
    """
    Runs the class-specific GW problem for ONE class ("Normal" or
    "Abnormal") using ONLY the supplied `fundus_train_ids` (must already be
    this fold's training-fold, this-class patients -- not validated here
    beyond basic non-emptiness) and the fixed `echo_target_ids` (must
    already be this class's T_GENOT subset -- not T_test, not AIIMS).

    `echo_target_vectors` must supply each echo_target_id's frozen 62-D
    Echo vector (A4C 31-D || A2C 31-D), computed upstream using the fixed
    reference R -- this module does not construct R or compute these
    vectors itself.

    `echo_graphs_by_patient` must supply each echo_target_id's 62
    per-channel HVGs (for C_Y, which is reference-free and independent of
    the vectors above -- see costs.py).

    Raises FeatureExtractionError if inputs are empty, mismatched, or the
    strict GW convergence check (solver.py) fails -- never silently
    proceeds with a non-converged or invalid coupling.
    """
    if len(fundus_train_ids) < 2:
        raise FeatureExtractionError(f"class '{class_label}': need >=2 Fundus training patients, got {len(fundus_train_ids)}")
    if len(echo_target_ids) < 2:
        raise FeatureExtractionError(f"class '{class_label}': need >=2 Echo target patients, got {len(echo_target_ids)}")

    C_X = compute_fundus_cost_matrix(fundus_train_ids, fundus_patients_df, fundus_bands_config)
    C_Y = compute_echo_cost_matrix(echo_target_ids, echo_graphs_by_patient)

    gw_result = entropic_gw(C_X, C_Y, eps=eps, sinkhorn_iters=sinkhorn_iters, marginal_tol=marginal_tol)
    if not gw_result.converged:
        raise FeatureExtractionError(
            f"class '{class_label}': GW did not converge under the strict check "
            f"(row_err={gw_result.row_marginal_error:.3e}, col_err={gw_result.col_marginal_error:.3e}, "
            f"degenerate={gw_result.degenerate}, finite={gw_result.finite}); refusing to produce "
            f"pseudo-targets from an unconverged/invalid coupling."
        )

    Y = np.stack([echo_target_vectors[pid] for pid in echo_target_ids])
    pseudo = compute_barycentric_pseudo_targets(gw_result.P, Y)
    pseudo_dict = {pid: pseudo[i] for i, pid in enumerate(fundus_train_ids)}

    return ClassGWOutput(
        class_label=class_label,
        fundus_ids=list(fundus_train_ids),
        echo_ids=list(echo_target_ids),
        C_X=C_X, C_Y=C_Y, gw_result=gw_result,
        pseudo_targets=pseudo_dict,
    )


def run_class_conditional_gw_ors_emd_augmented(
    class_label: str,
    fundus_train_ids: Sequence[str],
    fundus_patients_df: pd.DataFrame,
    fundus_bands_config: List[Dict],
    ors_emd_distances: Dict[str, Dict[str, float]],
    echo_target_ids: Sequence[str],
    echo_target_vectors: Dict[str, np.ndarray],
    echo_graphs_by_patient: Dict[str, Dict[str, np.ndarray]],
    eps: float = 0.01,
    sinkhorn_iters: int = 200,
    marginal_tol: float = 1e-6,
) -> ClassGWOutput:
    """
    NEW EXPERIMENT (not part of the frozen Decision 020/021J pipeline): same
    as `run_class_conditional_gw`, except C_X is built by
    `compute_fundus_cost_matrix_ors_emd_augmented`, combining the 12 frozen
    Baseline view-band EMD terms with 2 additional terms from each patient's
    RGB ORS-EMD representative-distance values (`ors_emd_distances`, produced
    once per fold by `costs.compute_ors_emd_representative_distances` over
    BOTH classes together, then sliced here to this class's
    `fundus_train_ids`). C_Y, the GW solve, convergence check, and pseudo-
    target computation are all identical to `run_class_conditional_gw`.
    """
    if len(fundus_train_ids) < 2:
        raise FeatureExtractionError(f"class '{class_label}': need >=2 Fundus training patients, got {len(fundus_train_ids)}")
    if len(echo_target_ids) < 2:
        raise FeatureExtractionError(f"class '{class_label}': need >=2 Echo target patients, got {len(echo_target_ids)}")

    C_X = compute_fundus_cost_matrix_ors_emd_augmented(
        fundus_train_ids, fundus_patients_df, fundus_bands_config, ors_emd_distances
    )
    C_Y = compute_echo_cost_matrix(echo_target_ids, echo_graphs_by_patient)

    gw_result = entropic_gw(C_X, C_Y, eps=eps, sinkhorn_iters=sinkhorn_iters, marginal_tol=marginal_tol)
    if not gw_result.converged:
        raise FeatureExtractionError(
            f"class '{class_label}': GW did not converge under the strict check "
            f"(row_err={gw_result.row_marginal_error:.3e}, col_err={gw_result.col_marginal_error:.3e}, "
            f"degenerate={gw_result.degenerate}, finite={gw_result.finite}); refusing to produce "
            f"pseudo-targets from an unconverged/invalid coupling."
        )

    Y = np.stack([echo_target_vectors[pid] for pid in echo_target_ids])
    pseudo = compute_barycentric_pseudo_targets(gw_result.P, Y)
    pseudo_dict = {pid: pseudo[i] for i, pid in enumerate(fundus_train_ids)}

    return ClassGWOutput(
        class_label=class_label,
        fundus_ids=list(fundus_train_ids),
        echo_ids=list(echo_target_ids),
        C_X=C_X, C_Y=C_Y, gw_result=gw_result,
        pseudo_targets=pseudo_dict,
    )
