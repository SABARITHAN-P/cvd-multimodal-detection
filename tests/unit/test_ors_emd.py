"""
Unit Tests: Optimal Representative Selection via Pairwise EMD (ORS-EMD)
============================================================================
Validates pairwise EMD matrix symmetry and zero-diagonal, correct D_intra/
D_inter computation, correct representative selection (argmin), the
structural leakage guard (validation patients can never enter
representative selection), determinism, correct classification-direction
sign convention, and absence of NaN/Inf -- using small synthetic band
histograms and synthetic CV folds, never the real thesis feature tables or
real fundus images.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.core.exceptions import FeatureExtractionError
from src.evaluation.ors_emd import (
    build_global_pairwise_emd_cache,
    compute_d_intra_d_inter,
    get_pairwise_emd,
    pairwise_emd,
    run_ors_emd_fold,
    select_representative,
    verify_emd_range,
)

VIEWS = ["V1"]
BANDS = ["low"]


def _hist_at(center: float, spread: float = 0.02, n: int = 20) -> tuple:
    """A small synthetic band histogram concentrated near `center` in [0,1]."""
    centers = np.clip(np.linspace(center - spread, center + spread, n), 0.0, 1.0)
    weights = np.ones(n) / n
    return centers, weights


def _patient_hist(center: float) -> dict:
    return {"V1": {"low": _hist_at(center)}}


# ---------------------------------------------------------------------------
# Pairwise EMD: symmetry, zero diagonal, NaN/Inf, [0,1] boundedness
# ---------------------------------------------------------------------------


def test_pairwise_emd_is_symmetric():
    a = _patient_hist(0.2)
    b = _patient_hist(0.7)
    assert pairwise_emd(a, b, VIEWS, BANDS) == pairwise_emd(b, a, VIEWS, BANDS)


def test_pairwise_emd_zero_for_identical_histograms():
    a = _patient_hist(0.4)
    assert pairwise_emd(a, a, VIEWS, BANDS) == pytest.approx(0.0, abs=1e-10)


def test_get_pairwise_emd_zero_diagonal_via_cache():
    hists = {"P1": _patient_hist(0.2), "P2": _patient_hist(0.8)}
    cache = build_global_pairwise_emd_cache(hists, VIEWS, BANDS)
    assert get_pairwise_emd(cache, "P1", "P1") == 0.0
    assert get_pairwise_emd(cache, "P2", "P2") == 0.0


def test_pairwise_emd_no_nan_or_inf():
    a, b = _patient_hist(0.1), _patient_hist(0.9)
    value = pairwise_emd(a, b, VIEWS, BANDS)
    assert np.isfinite(value)


def test_global_cache_stores_each_unique_pair_exactly_once():
    hists = {p: _patient_hist(i / 10) for i, p in enumerate(["A", "B", "C", "D"])}
    cache = build_global_pairwise_emd_cache(hists, VIEWS, BANDS)
    # 4 patients -> C(4,2) = 6 unique unordered pairs
    assert len(cache) == 6
    # every key is canonically ordered (i < j)
    assert all(i < j for i, j in cache.keys())


def test_verify_emd_range_confirms_zero_to_one_boundedness():
    hists = {p: _patient_hist(v) for p, v in [("A", 0.0), ("B", 0.5), ("C", 1.0)]}
    cache = build_global_pairwise_emd_cache(hists, VIEWS, BANDS)
    stats = verify_emd_range(cache)
    assert 0.0 <= stats["min"] <= stats["max"] <= 1.0


def test_verify_emd_range_raises_on_out_of_bounds_values():
    with pytest.raises(FeatureExtractionError):
        verify_emd_range({("A", "B"): 1.5})


# ---------------------------------------------------------------------------
# D_intra / D_inter: correct calculation, hand-verifiable
# ---------------------------------------------------------------------------


def test_d_intra_d_inter_hand_computed_values():
    # Same-class patients at 0.1 and 0.3 (distance to candidate at 0.0 -> ~0.1, ~0.3)
    # Opposite-class patients at 0.8 and 1.0
    hists = {
        "N1": _patient_hist(0.0),  # candidate
        "N2": _patient_hist(0.1),
        "N3": _patient_hist(0.3),
        "A1": _patient_hist(0.8),
        "A2": _patient_hist(1.0),
    }
    cache = build_global_pairwise_emd_cache(hists, VIEWS, BANDS)
    same_class = ["N1", "N2", "N3"]
    opposite_class = ["A1", "A2"]
    allowed = same_class + opposite_class

    d_intra, d_inter = compute_d_intra_d_inter(cache, "N1", same_class, opposite_class, allowed)

    expected_intra = np.mean([get_pairwise_emd(cache, "N1", "N2"), get_pairwise_emd(cache, "N1", "N3")])
    expected_inter = np.mean([get_pairwise_emd(cache, "N1", "A1"), get_pairwise_emd(cache, "N1", "A2")])
    assert d_intra == pytest.approx(expected_intra)
    assert d_inter == pytest.approx(expected_inter)
    # candidate is much closer to its own class than the opposite class
    assert d_intra < d_inter


def test_d_intra_excludes_candidate_itself():
    hists = {"N1": _patient_hist(0.0), "N2": _patient_hist(0.2), "A1": _patient_hist(0.9)}
    cache = build_global_pairwise_emd_cache(hists, VIEWS, BANDS)
    d_intra, _ = compute_d_intra_d_inter(cache, "N1", ["N1", "N2"], ["A1"], ["N1", "N2", "A1"])
    # only N2 remains after excluding N1 itself
    assert d_intra == pytest.approx(get_pairwise_emd(cache, "N1", "N2"))


# ---------------------------------------------------------------------------
# Representative selection: correct argmin behavior
# ---------------------------------------------------------------------------


def test_select_representative_returns_the_true_argmin_of_independently_computed_composites():
    """
    D_composite = alpha*D_intra + (1-alpha)*(1-D_inter) does not necessarily pick the
    geometric centroid of the same-class cluster -- a point farther from the OPPOSITE
    class can win too, since (1-D_inter) rewards inter-class distance as well. That is
    a correct property of the paper's formula, not a bug, so this test does not assert
    which named patient "should" win; instead it independently hand-computes
    D_composite for every candidate via direct pairwise_emd calls and asserts
    select_representative returns whichever candidate that independent computation
    says is the true minimum -- proving the argmin logic itself is correct.
    """
    hists = {
        "N_center": _patient_hist(0.12),
        "N_edge1": _patient_hist(0.02),
        "N_edge2": _patient_hist(0.25),
        "A1": _patient_hist(0.85),
        "A2": _patient_hist(0.90),
    }
    cache = build_global_pairwise_emd_cache(hists, VIEWS, BANDS)
    normal_ids = ["N_center", "N_edge1", "N_edge2"]
    abnormal_ids = ["A1", "A2"]
    alpha = 0.5

    representative, scores = select_representative(cache, normal_ids, abnormal_ids, normal_ids + abnormal_ids, alpha=alpha)

    independent_composites = {}
    for k in normal_ids:
        others = [j for j in normal_ids if j != k]
        d_intra = np.mean([pairwise_emd(hists[k], hists[j], VIEWS, BANDS) for j in others])
        d_inter = np.mean([pairwise_emd(hists[k], hists[j], VIEWS, BANDS) for j in abnormal_ids])
        independent_composites[k] = alpha * d_intra + (1 - alpha) * (1 - d_inter)

    expected_representative = min(independent_composites, key=independent_composites.get)
    assert representative == expected_representative
    assert set(scores.keys()) == set(normal_ids)
    assert all(np.isfinite(v["d_composite"]) for v in scores.values())
    for k in normal_ids:
        assert scores[k]["d_composite"] == pytest.approx(independent_composites[k])


def test_select_representative_raises_when_referencing_id_outside_allowed_set():
    hists = {"N1": _patient_hist(0.1), "N2": _patient_hist(0.2), "A1": _patient_hist(0.9)}
    cache = build_global_pairwise_emd_cache(hists, VIEWS, BANDS)
    with pytest.raises(FeatureExtractionError):
        # allowed_ids omits "A1" -- must raise, not silently proceed
        select_representative(cache, ["N1", "N2"], ["A1"], allowed_ids=["N1", "N2"], alpha=0.5)


# ---------------------------------------------------------------------------
# Leakage guard: validation patients can never enter representative selection
# ---------------------------------------------------------------------------


def test_representative_selection_cannot_reference_a_validation_patient():
    """Explicit proof: if a caller mistakenly includes a validation patient's id
    in the candidate/opposite-class pool, selection must raise rather than
    silently use it."""
    hists = {
        "TRAIN_N1": _patient_hist(0.1), "TRAIN_N2": _patient_hist(0.15),
        "TRAIN_A1": _patient_hist(0.8), "TRAIN_A2": _patient_hist(0.85),
        "VAL_N1": _patient_hist(0.12), "VAL_A1": _patient_hist(0.82),
    }
    cache = build_global_pairwise_emd_cache(hists, VIEWS, BANDS)
    train_ids = ["TRAIN_N1", "TRAIN_N2", "TRAIN_A1", "TRAIN_A2"]

    # Correct usage: representative selection restricted to train_ids only -- must succeed.
    rep, _ = select_representative(cache, ["TRAIN_N1", "TRAIN_N2"], ["TRAIN_A1", "TRAIN_A2"], train_ids, alpha=0.5)
    assert rep in ["TRAIN_N1", "TRAIN_N2"]

    # Incorrect (leaky) usage: a validation patient sneaks into the candidate pool -- must raise.
    with pytest.raises(FeatureExtractionError):
        select_representative(cache, ["TRAIN_N1", "VAL_N1"], ["TRAIN_A1", "TRAIN_A2"], train_ids, alpha=0.5)
    with pytest.raises(FeatureExtractionError):
        select_representative(cache, ["TRAIN_N1", "TRAIN_N2"], ["TRAIN_A1", "VAL_A1"], train_ids, alpha=0.5)


# ---------------------------------------------------------------------------
# Classification direction: score sign matches hard-label rule
# ---------------------------------------------------------------------------


def test_classification_score_sign_matches_hard_label_rule():
    hists = {"R_N": _patient_hist(0.1), "R_A": _patient_hist(0.9), "V_close_to_normal": _patient_hist(0.15), "V_close_to_abnormal": _patient_hist(0.85)}
    cache = build_global_pairwise_emd_cache(hists, VIEWS, BANDS)

    for patient, expected_label in [("V_close_to_normal", 0), ("V_close_to_abnormal", 1)]:
        d_norm = get_pairwise_emd(cache, patient, "R_N")
        d_abn = get_pairwise_emd(cache, patient, "R_A")
        score = d_norm - d_abn
        pred = 0 if d_norm < d_abn else 1
        assert pred == expected_label
        # score sign must agree with the hard-label rule
        assert (score < 0) == (pred == 0)


# ---------------------------------------------------------------------------
# Full fold orchestration: determinism, no NaN/Inf, leakage audit
# ---------------------------------------------------------------------------


def _make_synthetic_fold_dfs(n_normal_train=12, n_abnormal_train=6, n_normal_val=3, n_abnormal_val=2):
    train_rows = [{"patient_id": f"N{i}", "label": 0} for i in range(n_normal_train)]
    train_rows += [{"patient_id": f"A{i}", "label": 1} for i in range(n_abnormal_train)]
    val_rows = [{"patient_id": f"VN{i}", "label": 0} for i in range(n_normal_val)]
    val_rows += [{"patient_id": f"VA{i}", "label": 1} for i in range(n_abnormal_val)]
    return pd.DataFrame(train_rows), pd.DataFrame(val_rows)


def _make_synthetic_cache_for_fold(train_df, val_df):
    rng = np.random.default_rng(42)
    all_ids = list(train_df["patient_id"]) + list(val_df["patient_id"])
    label_map = dict(zip(train_df["patient_id"], train_df["label"]))
    label_map.update(dict(zip(val_df["patient_id"], val_df["label"])))
    hists = {}
    for pid in all_ids:
        base = 0.15 if label_map[pid] == 0 else 0.85
        hists[pid] = _patient_hist(float(np.clip(base + rng.normal(0, 0.03), 0, 1)))
    return build_global_pairwise_emd_cache(hists, VIEWS, BANDS)


@pytest.fixture
def synthetic_fold():
    train_df, val_df = _make_synthetic_fold_dfs()
    cache = _make_synthetic_cache_for_fold(train_df, val_df)
    return train_df, val_df, cache


@pytest.fixture
def synthetic_classifier_config():
    return {
        "feature_selection": {"anova": {"enabled": False}, "pca": {"enabled": False}},
        "smote": {"enabled": True, "k_neighbors": 3, "random_state": 42},
    }


def test_run_ors_emd_fold_produces_finite_metrics_and_no_nan_inf(synthetic_fold, synthetic_classifier_config):
    train_df, val_df, cache = synthetic_fold
    classifiers = {"decision_tree": {"max_depth": 2, "random_state": 42}, "knn": {"n_neighbors": 3}}

    result = run_ors_emd_fold(train_df, val_df, cache, alpha=0.5, classifiers=classifiers, classifier_eval_config=synthetic_classifier_config, seed=42)

    for v in result["metrics_a"].values():
        assert np.isfinite(v)
    for clf_metrics in result["metrics_b"].values():
        for v in clf_metrics.values():
            assert np.isfinite(v)


def test_run_ors_emd_fold_is_deterministic_with_fixed_seed(synthetic_fold, synthetic_classifier_config):
    train_df, val_df, cache = synthetic_fold
    classifiers = {"decision_tree": {"max_depth": 2, "random_state": 42}}

    r1 = run_ors_emd_fold(train_df, val_df, cache, alpha=0.5, classifiers=classifiers, classifier_eval_config=synthetic_classifier_config, seed=42)
    r2 = run_ors_emd_fold(train_df, val_df, cache, alpha=0.5, classifiers=classifiers, classifier_eval_config=synthetic_classifier_config, seed=42)

    assert r1["r_normal"] == r2["r_normal"]
    assert r1["r_abnormal"] == r2["r_abnormal"]
    assert r1["metrics_a"] == r2["metrics_a"]
    assert r1["metrics_b"]["decision_tree"] == r2["metrics_b"]["decision_tree"]


def test_run_ors_emd_fold_representatives_are_training_patients_only(synthetic_fold, synthetic_classifier_config):
    train_df, val_df, cache = synthetic_fold
    classifiers = {"knn": {"n_neighbors": 3}}
    result = run_ors_emd_fold(train_df, val_df, cache, alpha=0.5, classifiers=classifiers, classifier_eval_config=synthetic_classifier_config, seed=42)

    train_ids = set(train_df["patient_id"])
    val_ids = set(val_df["patient_id"])
    assert result["r_normal"] in train_ids
    assert result["r_abnormal"] in train_ids
    assert result["r_normal"] not in val_ids
    assert result["r_abnormal"] not in val_ids


def test_run_ors_emd_fold_raises_on_train_val_overlap(synthetic_classifier_config):
    train_df, val_df = _make_synthetic_fold_dfs()
    val_df = pd.concat([val_df, train_df.iloc[[0]]], ignore_index=True)  # inject a leaking overlap
    cache = _make_synthetic_cache_for_fold(train_df, val_df)
    with pytest.raises(FeatureExtractionError):
        run_ors_emd_fold(train_df, val_df, cache, alpha=0.5, classifiers={"knn": {"n_neighbors": 3}}, classifier_eval_config=synthetic_classifier_config, seed=42)
