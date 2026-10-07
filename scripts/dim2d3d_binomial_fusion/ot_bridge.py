"""
Optimal-Transport Bridge: Fundus 2D -> estimated Echo 3D (unpaired-patient problem).

Reused unmodified from the project's existing, validated GW/Ridge infrastructure:
src.fusion.gw.solver.entropic_gw, src.fusion.gw.pseudo_targets.compute_barycentric_pseudo_targets,
src.fusion.gw.ridge_mapping.fit_class_ridge_mapping (all fully generic over feature
dimensionality -- none of them hardcode 12-D/62-D, so no modification was needed to
reuse them for this experiment's 12-D Fundus / 30-D flattened-Echo-tensor spaces).

NEW here (this experiment only): the intra-domain cost matrices C_X (Fundus) and C_Y
(Echo) are plain pairwise Euclidean distances over the FLATTENED 2D/3D feature arrays
-- not the frozen pipeline's EMD/HIM-based costs, which are tied to the 12-D Baseline
and 62-D single-HIM-per-channel representations, not these new 2D/3D ones. This mirrors
the precedent already set by the OT+Binomial experiment's own cost_matrices.py (plain
Euclidean cost for its own new feature spaces).

The fixed 104-patient Echo OT roster (R=40 Normal, T_GENOT_target=64 Abnormal) is
unaffected by Fundus fold boundaries, per this project's existing "fixed target cohort"
convention -- so the Echo-side 3D tensors and their class-conditional cost matrices are
computed ONCE, not per Fundus fold.
"""
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from src.fusion.gw.solver import entropic_gw

# The frozen pseudo_targets.compute_barycentric_pseudo_targets and
# ridge_mapping.fit_class_ridge_mapping both hardcode a 62-D Echo target check (tied
# to the frozen pipeline's representation), which this experiment's 30-D flattened
# Echo tensor does not match. Reused instead: the OT+Binomial experiment's own
# dimension-generic reimplementations of the IDENTICAL formulas (same barycentric
# math, same StandardScaler -> exact-LOO lambda-grid Ridge spec), which already exist
# precisely to generalize past that one hardcoded check -- not reimplemented a second
# time here.
from scripts.multimodal_fusion_experiment.gw_echo_mapping import (
    _barycentric_pseudo_targets, _fit_class_ridge_mapping_generic, _normalize_cost,
)

from scripts.dim2d3d_binomial_fusion.echo_3d_features import (
    build_or_load_segment_graph_cache, build_echo_3d_tensors, VIEWS, CHANNELS, N_SEGMENTS,
)

ECHO_TENSOR_SHAPE = (len(VIEWS), len(CHANNELS), N_SEGMENTS)  # (2, 3, 5)
ECHO_FLAT_DIM = len(VIEWS) * len(CHANNELS) * N_SEGMENTS       # 30


def _pairwise_euclidean(X: np.ndarray) -> np.ndarray:
    diff = X[:, None, :] - X[None, :, :]
    return np.sqrt((diff ** 2).sum(axis=-1))


def build_fixed_echo_roster_tensors(repo_root: Path = REPO_ROOT) -> Dict[str, np.ndarray]:
    """Computes (once) the fixed Echo OT roster's 3D HIM tensors, flattened to
    (n, ECHO_FLAT_DIM), split by class. Returns
    {"normal_ids": [...], "normal_flat": (40, 30), "abnormal_ids": [...], "abnormal_flat": (64, 30)}."""
    roster = pd.read_csv(repo_root / "outputs/reports/echo_hmcqu/echo_ot_roster.csv")
    normal_ids = roster.loc[roster["role"] == "R", "patient_id"].tolist()
    abnormal_ids = roster.loc[roster["role"] == "T_GENOT_target", "patient_id"].tolist()

    graph_cache = build_or_load_segment_graph_cache(repo_root)
    normal_tensor = build_echo_3d_tensors(normal_ids, normal_ids, graph_cache)
    abnormal_tensor = build_echo_3d_tensors(abnormal_ids, normal_ids, graph_cache)

    return {
        "normal_ids": normal_ids,
        "normal_flat": normal_tensor.reshape(len(normal_ids), ECHO_FLAT_DIM),
        "abnormal_ids": abnormal_ids,
        "abnormal_flat": abnormal_tensor.reshape(len(abnormal_ids), ECHO_FLAT_DIM),
    }


def fit_class_conditional_mapping(
    class_label: str, X_fundus_class_flat: np.ndarray, Y_echo_class_flat: np.ndarray,
):
    """One class's GW coupling (Fundus train patients of this class <-> fixed Echo
    roster sub-population of this class) + Ridge out-of-sample extension."""
    C_X = _normalize_cost(_pairwise_euclidean(X_fundus_class_flat))
    C_Y = _normalize_cost(_pairwise_euclidean(Y_echo_class_flat))
    result = entropic_gw(C_X, C_Y)

    n = X_fundus_class_flat.shape[0]
    mu = np.full(n, 1.0 / n)
    pseudo_targets = _barycentric_pseudo_targets(result.P, Y_echo_class_flat, mu)
    return _fit_class_ridge_mapping_generic(class_label, X_fundus_class_flat, pseudo_targets)


def estimate_echo_tensors_for_fundus_patients(
    normal_mapping, abnormal_mapping, X_fundus_flat: np.ndarray
) -> np.ndarray:
    """Applies BOTH class-conditional Ridge mappings to every Fundus patient (never
    using true labels), averages the two estimates elementwise (this experiment's own
    simplification -- the OT+Binomial experiment keeps both estimates separate and
    concatenated; here, a single averaged 3D tensor is what gets projected into the
    shared Bernoulli space downstream), and reshapes back to (n, 2, 3, N_SEGMENTS)."""
    est_normal = normal_mapping.predict(X_fundus_flat)
    est_abnormal = abnormal_mapping.predict(X_fundus_flat)
    averaged = (est_normal + est_abnormal) / 2.0
    n = X_fundus_flat.shape[0]
    return averaged.reshape(n, *ECHO_TENSOR_SHAPE)
