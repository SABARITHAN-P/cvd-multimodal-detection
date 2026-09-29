"""
Unit tests for the frozen 136D class-conditional Echo fusion
(src/fusion/concat_fusion.py), per Decision 022A.

Covers required items 1-10 from the Decision 022A task specification.
"""
import numpy as np
import pytest

from src.core.exceptions import FeatureExtractionError
from src.fusion.concat_fusion import (
    ABNORMAL_ECHO_SLICE,
    FUSED_DIM,
    NORMAL_ECHO_SLICE,
    FUNDUS_SLICE,
    fuse_patient_features,
)


def _sample(seed=0):
    rng = np.random.default_rng(seed)
    return rng.normal(size=12), rng.normal(size=62), rng.normal(size=62)


# --- 1. exact output dimension = 136 ----------------------------------------

def test_output_dimension_is_136():
    fundus, normal, abnormal = _sample()
    fused = fuse_patient_features(fundus, normal, abnormal)
    assert fused.shape == (136,)
    assert FUSED_DIM == 136


# --- 2. exact block ordering -------------------------------------------------

def test_block_ordering():
    fundus, normal, abnormal = _sample()
    fused = fuse_patient_features(fundus, normal, abnormal)
    assert np.array_equal(fused[:12], fundus)
    assert np.array_equal(fused[12:74], normal)
    assert np.array_equal(fused[74:136], abnormal)


# --- 3-5. exact slice constants ---------------------------------------------

def test_fundus_occupies_0_to_12():
    assert FUNDUS_SLICE == slice(0, 12)


def test_normal_echo_occupies_12_to_74():
    assert NORMAL_ECHO_SLICE == slice(12, 74)


def test_abnormal_echo_occupies_74_to_136():
    assert ABNORMAL_ECHO_SLICE == slice(74, 136)


def test_slices_match_actual_fused_output():
    fundus, normal, abnormal = _sample(seed=1)
    fused = fuse_patient_features(fundus, normal, abnormal)
    assert np.array_equal(fused[FUNDUS_SLICE], fundus)
    assert np.array_equal(fused[NORMAL_ECHO_SLICE], normal)
    assert np.array_equal(fused[ABNORMAL_ECHO_SLICE], abnormal)


# --- 6. deterministic output -------------------------------------------------

def test_deterministic_output():
    fundus, normal, abnormal = _sample(seed=2)
    f1 = fuse_patient_features(fundus, normal, abnormal)
    f2 = fuse_patient_features(fundus, normal, abnormal)
    assert np.array_equal(f1, f2)


# --- 7. batch input support --------------------------------------------------

def test_batch_input_support():
    rng = np.random.default_rng(3)
    n = 5
    fundus = rng.normal(size=(n, 12))
    normal = rng.normal(size=(n, 62))
    abnormal = rng.normal(size=(n, 62))
    fused = fuse_patient_features(fundus, normal, abnormal)
    assert fused.shape == (n, 136)
    assert np.array_equal(fused[:, :12], fundus)
    assert np.array_equal(fused[:, 12:74], normal)
    assert np.array_equal(fused[:, 74:136], abnormal)


def test_batch_size_mismatch_rejected():
    rng = np.random.default_rng(4)
    fundus = rng.normal(size=(5, 12))
    normal = rng.normal(size=(4, 62))
    abnormal = rng.normal(size=(5, 62))
    with pytest.raises(FeatureExtractionError, match="batch size mismatch"):
        fuse_patient_features(fundus, normal, abnormal)


# --- 8. mismatched dimensions rejected --------------------------------------

def test_rejects_wrong_fundus_dimension():
    _, normal, abnormal = _sample()
    with pytest.raises(FeatureExtractionError, match="fundus_baseline"):
        fuse_patient_features(np.zeros(10), normal, abnormal)


def test_rejects_wrong_echo_dimension():
    fundus, _, abnormal = _sample()
    with pytest.raises(FeatureExtractionError, match="echo_hat_normal"):
        fuse_patient_features(fundus, np.zeros(40), abnormal)


def test_rejects_mixed_ndim_inputs():
    rng = np.random.default_rng(5)
    fundus_1d = rng.normal(size=12)
    normal_2d = rng.normal(size=(1, 62))
    abnormal_1d = rng.normal(size=62)
    with pytest.raises(FeatureExtractionError, match="number of dimensions"):
        fuse_patient_features(fundus_1d, normal_2d, abnormal_1d)


# --- 9. NaN/Inf handling consistent with project conventions ---------------

def test_rejects_nan_input():
    fundus, normal, abnormal = _sample()
    fundus[0] = np.nan
    with pytest.raises(FeatureExtractionError, match="NaN/Inf"):
        fuse_patient_features(fundus, normal, abnormal)


def test_rejects_inf_input():
    fundus, normal, abnormal = _sample()
    normal[5] = np.inf
    with pytest.raises(FeatureExtractionError, match="NaN/Inf"):
        fuse_patient_features(fundus, normal, abnormal)


# --- 10. true labels are not accepted/used by the fusion function ----------

def test_signature_accepts_no_label_argument():
    import inspect
    sig = inspect.signature(fuse_patient_features)
    param_names = set(sig.parameters.keys())
    disallowed = {"label", "true_label", "y", "y_true", "class_label"}
    assert disallowed.isdisjoint(param_names)
    assert param_names == {"fundus_baseline", "echo_hat_normal", "echo_hat_abnormal"}


# --- isolation: changing one class estimate affects only its own block ----

def test_changing_normal_estimate_affects_only_normal_block():
    fundus, normal, abnormal = _sample(seed=6)
    baseline_fused = fuse_patient_features(fundus, normal, abnormal)

    perturbed_normal = normal + 5.0
    perturbed_fused = fuse_patient_features(fundus, perturbed_normal, abnormal)

    assert np.array_equal(perturbed_fused[FUNDUS_SLICE], baseline_fused[FUNDUS_SLICE])
    assert not np.array_equal(perturbed_fused[NORMAL_ECHO_SLICE], baseline_fused[NORMAL_ECHO_SLICE])
    assert np.array_equal(perturbed_fused[ABNORMAL_ECHO_SLICE], baseline_fused[ABNORMAL_ECHO_SLICE])


def test_changing_abnormal_estimate_affects_only_abnormal_block():
    fundus, normal, abnormal = _sample(seed=7)
    baseline_fused = fuse_patient_features(fundus, normal, abnormal)

    perturbed_abnormal = abnormal - 3.0
    perturbed_fused = fuse_patient_features(fundus, normal, perturbed_abnormal)

    assert np.array_equal(perturbed_fused[FUNDUS_SLICE], baseline_fused[FUNDUS_SLICE])
    assert np.array_equal(perturbed_fused[NORMAL_ECHO_SLICE], baseline_fused[NORMAL_ECHO_SLICE])
    assert not np.array_equal(perturbed_fused[ABNORMAL_ECHO_SLICE], baseline_fused[ABNORMAL_ECHO_SLICE])
