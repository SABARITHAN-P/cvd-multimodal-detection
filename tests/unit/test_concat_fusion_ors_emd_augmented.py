"""
Unit tests for the ORS-EMD-augmented 138D class-conditional Echo fusion
(src/fusion/concat_fusion.py::fuse_patient_features_ors_emd_augmented).

NEW EXPERIMENT -- not part of the frozen Decision 022/022A pipeline. Mirrors
test_concat_fusion.py's coverage for the frozen 136D fuse_patient_features,
adapted for the extra 2-D RGB ORS-EMD representative-distance block.
"""
import numpy as np
import pytest

from src.core.exceptions import FeatureExtractionError
from src.fusion.concat_fusion import (
    ABNORMAL_ECHO_SLICE_AUGMENTED,
    FUSED_DIM_ORS_EMD_AUGMENTED,
    FUNDUS_SLICE_AUGMENTED,
    NORMAL_ECHO_SLICE_AUGMENTED,
    ORS_EMD_SLICE,
    fuse_patient_features_ors_emd_augmented,
)


def _sample(seed=0):
    rng = np.random.default_rng(seed)
    return rng.normal(size=12), rng.normal(size=2), rng.normal(size=62), rng.normal(size=62)


def test_output_dimension_is_138():
    fundus, ors_emd, normal, abnormal = _sample()
    fused = fuse_patient_features_ors_emd_augmented(fundus, ors_emd, normal, abnormal)
    assert fused.shape == (138,)
    assert FUSED_DIM_ORS_EMD_AUGMENTED == 138


def test_block_ordering():
    fundus, ors_emd, normal, abnormal = _sample()
    fused = fuse_patient_features_ors_emd_augmented(fundus, ors_emd, normal, abnormal)
    assert np.array_equal(fused[:12], fundus)
    assert np.array_equal(fused[12:14], ors_emd)
    assert np.array_equal(fused[14:76], normal)
    assert np.array_equal(fused[76:138], abnormal)


def test_slice_constants():
    assert FUNDUS_SLICE_AUGMENTED == slice(0, 12)
    assert ORS_EMD_SLICE == slice(12, 14)
    assert NORMAL_ECHO_SLICE_AUGMENTED == slice(14, 76)
    assert ABNORMAL_ECHO_SLICE_AUGMENTED == slice(76, 138)


def test_slices_match_actual_fused_output():
    fundus, ors_emd, normal, abnormal = _sample(seed=1)
    fused = fuse_patient_features_ors_emd_augmented(fundus, ors_emd, normal, abnormal)
    assert np.array_equal(fused[FUNDUS_SLICE_AUGMENTED], fundus)
    assert np.array_equal(fused[ORS_EMD_SLICE], ors_emd)
    assert np.array_equal(fused[NORMAL_ECHO_SLICE_AUGMENTED], normal)
    assert np.array_equal(fused[ABNORMAL_ECHO_SLICE_AUGMENTED], abnormal)


def test_deterministic_output():
    fundus, ors_emd, normal, abnormal = _sample(seed=2)
    f1 = fuse_patient_features_ors_emd_augmented(fundus, ors_emd, normal, abnormal)
    f2 = fuse_patient_features_ors_emd_augmented(fundus, ors_emd, normal, abnormal)
    assert np.array_equal(f1, f2)


def test_batch_input_support():
    rng = np.random.default_rng(3)
    n = 5
    fundus = rng.normal(size=(n, 12))
    ors_emd = rng.normal(size=(n, 2))
    normal = rng.normal(size=(n, 62))
    abnormal = rng.normal(size=(n, 62))
    fused = fuse_patient_features_ors_emd_augmented(fundus, ors_emd, normal, abnormal)
    assert fused.shape == (n, 138)
    assert np.array_equal(fused[:, :12], fundus)
    assert np.array_equal(fused[:, 12:14], ors_emd)
    assert np.array_equal(fused[:, 14:76], normal)
    assert np.array_equal(fused[:, 76:138], abnormal)


def test_batch_size_mismatch_rejected():
    rng = np.random.default_rng(4)
    fundus = rng.normal(size=(5, 12))
    ors_emd = rng.normal(size=(5, 2))
    normal = rng.normal(size=(4, 62))
    abnormal = rng.normal(size=(5, 62))
    with pytest.raises(FeatureExtractionError, match="batch size mismatch"):
        fuse_patient_features_ors_emd_augmented(fundus, ors_emd, normal, abnormal)


def test_rejects_wrong_fundus_dimension():
    _, ors_emd, normal, abnormal = _sample()
    with pytest.raises(FeatureExtractionError, match="fundus_baseline"):
        fuse_patient_features_ors_emd_augmented(np.zeros(10), ors_emd, normal, abnormal)


def test_rejects_wrong_ors_emd_dimension():
    fundus, _, normal, abnormal = _sample()
    with pytest.raises(FeatureExtractionError, match="ors_emd_distances"):
        fuse_patient_features_ors_emd_augmented(fundus, np.zeros(3), normal, abnormal)


def test_rejects_mixed_ndim_inputs():
    rng = np.random.default_rng(5)
    fundus_1d = rng.normal(size=12)
    ors_emd_2d = rng.normal(size=(1, 2))
    normal_1d = rng.normal(size=62)
    abnormal_1d = rng.normal(size=62)
    with pytest.raises(FeatureExtractionError, match="number of dimensions"):
        fuse_patient_features_ors_emd_augmented(fundus_1d, ors_emd_2d, normal_1d, abnormal_1d)


def test_rejects_nan_input():
    fundus, ors_emd, normal, abnormal = _sample()
    ors_emd[0] = np.nan
    with pytest.raises(FeatureExtractionError, match="NaN/Inf"):
        fuse_patient_features_ors_emd_augmented(fundus, ors_emd, normal, abnormal)


def test_signature_accepts_no_label_argument():
    import inspect
    sig = inspect.signature(fuse_patient_features_ors_emd_augmented)
    param_names = set(sig.parameters.keys())
    disallowed = {"label", "true_label", "y", "y_true", "class_label"}
    assert disallowed.isdisjoint(param_names)
    assert param_names == {"fundus_baseline", "ors_emd_distances", "echo_hat_normal", "echo_hat_abnormal"}


def test_changing_ors_emd_block_affects_only_its_own_block():
    fundus, ors_emd, normal, abnormal = _sample(seed=6)
    baseline_fused = fuse_patient_features_ors_emd_augmented(fundus, ors_emd, normal, abnormal)

    perturbed_ors_emd = ors_emd + 5.0
    perturbed_fused = fuse_patient_features_ors_emd_augmented(fundus, perturbed_ors_emd, normal, abnormal)

    assert np.array_equal(perturbed_fused[FUNDUS_SLICE_AUGMENTED], baseline_fused[FUNDUS_SLICE_AUGMENTED])
    assert not np.array_equal(perturbed_fused[ORS_EMD_SLICE], baseline_fused[ORS_EMD_SLICE])
    assert np.array_equal(perturbed_fused[NORMAL_ECHO_SLICE_AUGMENTED], baseline_fused[NORMAL_ECHO_SLICE_AUGMENTED])
    assert np.array_equal(perturbed_fused[ABNORMAL_ECHO_SLICE_AUGMENTED], baseline_fused[ABNORMAL_ECHO_SLICE_AUGMENTED])
