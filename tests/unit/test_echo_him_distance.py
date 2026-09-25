"""
Unit tests for the HIM distance module (src/feature_extraction/echo/him_distance.py).

Covers Hamming, Ipsen-Mikhailov, and HIM exactly per the source audit
(Jurman et al. Eq.1/4/5; Ipsen & Mikhailov's underlying spectral model).
The N=8 worked example (class Q) is Jurman et al.'s own regression fixture
(p.6-7), used only to validate the mathematical sub-formulas -- it does not
weaken the production N=50 contract, which is exercised by every other test
via real 50-node HVGs built with hvg.build_hvg.
"""

import numpy as np
import pytest

from src.core.exceptions import FeatureExtractionError
from src.feature_extraction.echo.hvg import SEQUENCE_LENGTH, build_hvg
from src.feature_extraction.echo.him_distance import (
    DEFAULT_GAMMA,
    DEFAULT_XI,
    GraphSpectralCache,
    HIMResult,
    _build_spectral_cache_unchecked,
    build_spectral_cache,
    compute_hamming,
    compute_him,
    compute_him_distance,
    compute_ipsen_mikhailov,
)

# ---------------------------------------------------------------------------
# Fixtures: two distinct, real 50-node HVGs for the production-path tests.
# ---------------------------------------------------------------------------


def _sequence(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.normal(size=SEQUENCE_LENGTH)


@pytest.fixture
def graph_a() -> np.ndarray:
    return build_hvg(_sequence(1))


@pytest.fixture
def graph_b() -> np.ndarray:
    return build_hvg(_sequence(2))


@pytest.fixture
def cache_a(graph_a) -> GraphSpectralCache:
    return build_spectral_cache(graph_a)


@pytest.fixture
def cache_b(graph_b) -> GraphSpectralCache:
    return build_spectral_cache(graph_b)


# ---------------------------------------------------------------------------
# A. Identical graph
# ---------------------------------------------------------------------------


def test_identical_graph_gives_zero_distances(graph_a):
    cache1 = build_spectral_cache(graph_a)
    cache2 = build_spectral_cache(graph_a)
    result = compute_him_distance(cache1, cache2)
    assert result.H == pytest.approx(0.0, abs=1e-12)
    assert result.IM == pytest.approx(0.0, abs=1e-6)
    assert result.HIM == pytest.approx(0.0, abs=1e-6)


# ---------------------------------------------------------------------------
# B-D. Symmetry
# ---------------------------------------------------------------------------


def test_hamming_symmetry(graph_a, graph_b):
    assert compute_hamming(graph_a, graph_b) == pytest.approx(compute_hamming(graph_b, graph_a))


def test_im_symmetry(cache_a, cache_b):
    im_ab = compute_ipsen_mikhailov(cache_a, cache_b, DEFAULT_GAMMA)
    im_ba = compute_ipsen_mikhailov(cache_b, cache_a, DEFAULT_GAMMA)
    assert im_ab == pytest.approx(im_ba, abs=1e-9)


def test_him_symmetry(cache_a, cache_b):
    result_ab = compute_him_distance(cache_a, cache_b)
    result_ba = compute_him_distance(cache_b, cache_a)
    assert result_ab.HIM == pytest.approx(result_ba.HIM, abs=1e-9)


# ---------------------------------------------------------------------------
# E-F. xi endpoints
# ---------------------------------------------------------------------------


def test_xi_zero_gives_hamming(cache_a, cache_b):
    result = compute_him_distance(cache_a, cache_b, xi=0.0)
    assert result.HIM == pytest.approx(result.H, abs=1e-12)


def test_large_xi_approaches_im(cache_a, cache_b):
    result = compute_him_distance(cache_a, cache_b, xi=1e8)
    assert result.HIM == pytest.approx(result.IM, abs=1e-3)


# ---------------------------------------------------------------------------
# G-H. Invalid xi / gamma
# ---------------------------------------------------------------------------


def test_negative_xi_rejected():
    with pytest.raises(FeatureExtractionError):
        compute_him(H=0.1, IM=0.2, xi=-1.0)


def test_zero_or_negative_gamma_rejected(cache_a, cache_b):
    with pytest.raises(FeatureExtractionError):
        compute_ipsen_mikhailov(cache_a, cache_b, gamma=0.0)
    with pytest.raises(FeatureExtractionError):
        compute_ipsen_mikhailov(cache_a, cache_b, gamma=-0.1)
    with pytest.raises(FeatureExtractionError):
        build_spectral_cache(cache_a.adjacency, gamma=0.0)


# ---------------------------------------------------------------------------
# I-M. Invalid adjacency
# ---------------------------------------------------------------------------


def test_rejects_non_50x50_shape():
    bad = np.zeros((49, 49), dtype=np.int64)
    with pytest.raises(FeatureExtractionError):
        build_spectral_cache(bad)


def test_rejects_non_binary_adjacency(graph_a):
    bad = graph_a.astype(np.float64).copy()
    bad[0, 1] = 0.5
    bad[1, 0] = 0.5
    with pytest.raises(FeatureExtractionError):
        build_spectral_cache(bad)


def test_rejects_non_symmetric_adjacency(graph_a):
    bad = graph_a.copy()
    bad[0, 1], bad[1, 0] = 1, 0
    with pytest.raises(FeatureExtractionError):
        build_spectral_cache(bad)


def test_rejects_non_zero_diagonal(graph_a):
    bad = graph_a.copy()
    bad[0, 0] = 1
    with pytest.raises(FeatureExtractionError):
        build_spectral_cache(bad)


def test_rejects_mismatched_graph_sizes(graph_a):
    small = np.zeros((8, 8), dtype=np.int64)
    with pytest.raises(FeatureExtractionError):
        compute_hamming(graph_a, small)


# ---------------------------------------------------------------------------
# N. Determinism
# ---------------------------------------------------------------------------


def test_deterministic(cache_a, cache_b):
    first = compute_him_distance(cache_a, cache_b)
    second = compute_him_distance(cache_a, cache_b)
    assert first == second


# ---------------------------------------------------------------------------
# O. Fixed default gamma actually used
# ---------------------------------------------------------------------------


def test_default_gamma_is_jurman_n50_value(cache_a, cache_b):
    assert DEFAULT_GAMMA == pytest.approx(0.4752742)
    result = compute_him_distance(cache_a, cache_b)
    assert result.gamma_used == DEFAULT_GAMMA
    assert cache_a.gamma == DEFAULT_GAMMA  # built with the default via the fixture


def test_default_xi_is_one():
    assert DEFAULT_XI == 1.0


# ---------------------------------------------------------------------------
# P. Gamma mismatch / cache safety
# ---------------------------------------------------------------------------


def test_cache_gamma_mismatch_rejected(graph_a, graph_b):
    cache_a_default = build_spectral_cache(graph_a, gamma=DEFAULT_GAMMA)
    cache_b_other = build_spectral_cache(graph_b, gamma=0.6)
    with pytest.raises(FeatureExtractionError):
        compute_ipsen_mikhailov(cache_a_default, cache_b_other, gamma=DEFAULT_GAMMA)
    with pytest.raises(FeatureExtractionError):
        # Requesting a gamma that matches neither cache is also rejected.
        compute_ipsen_mikhailov(cache_a_default, cache_b_other, gamma=0.7)


# ---------------------------------------------------------------------------
# Q. Jurman N=8 worked example (p.6-7) -- external regression fixture only.
# Uses the internal, size-agnostic cache helper; does NOT relax the
# production N=50 contract exercised by every test above.
# ---------------------------------------------------------------------------

_JURMAN_AI1 = np.array(
    [
        [0, 1, 0, 0, 1, 0, 0, 1],
        [1, 0, 0, 0, 0, 0, 1, 1],
        [0, 0, 0, 0, 0, 1, 1, 0],
        [0, 0, 0, 0, 1, 1, 0, 0],
        [1, 0, 0, 1, 0, 0, 0, 0],
        [0, 0, 1, 1, 0, 0, 0, 0],
        [0, 1, 1, 0, 0, 0, 0, 1],
        [1, 1, 0, 0, 0, 0, 1, 0],
    ],
    dtype=np.int64,
)

_JURMAN_AI2 = np.array(
    [
        [0, 1, 0, 0, 0, 1, 1, 0],
        [1, 0, 0, 0, 1, 1, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 1, 1],
        [0, 1, 0, 0, 0, 0, 0, 0],
        [1, 1, 0, 0, 0, 0, 0, 0],
        [1, 0, 0, 1, 0, 0, 0, 1],
        [0, 0, 0, 1, 0, 0, 1, 0],
    ],
    dtype=np.int64,
)

_JURMAN_GAMMA_N8 = 0.4450034  # gamma used by Jurman for this specific N=8 example (p.7)


def test_jurman_n8_worked_example_hamming():
    # Exact: Hamming is plain integer arithmetic, no numerical-integration tolerance needed.
    h = compute_hamming(_JURMAN_AI1, _JURMAN_AI2)
    assert h == pytest.approx(0.5, abs=1e-9)


def test_jurman_n8_worked_example_im_and_him():
    cache1 = _build_spectral_cache_unchecked(_JURMAN_AI1, gamma=_JURMAN_GAMMA_N8)
    cache2 = _build_spectral_cache_unchecked(_JURMAN_AI2, gamma=_JURMAN_GAMMA_N8)
    im = compute_ipsen_mikhailov(cache1, cache2, gamma=_JURMAN_GAMMA_N8)
    # Generous tolerance: our numerical integration (scipy.integrate.quad,
    # project-specific truncation bound) is not expected to reproduce
    # Jurman's own R-computed value to many decimal places -- only to
    # confirm the formula is implemented correctly.
    assert im == pytest.approx(0.1004144, abs=1e-2)

    h = compute_hamming(_JURMAN_AI1, _JURMAN_AI2)
    him = compute_him(h, im, xi=1.0)
    assert him == pytest.approx(0.3606127, abs=1e-2)


# ---------------------------------------------------------------------------
# R. Numerical integration truncation-bound stability
# ---------------------------------------------------------------------------


def test_im_stable_under_larger_truncation_bound(cache_a, cache_b, monkeypatch):
    """
    Validates the project-specific truncation choice (omega_max =
    max(omegas) + 10*gamma) by checking that using a larger multiplier
    changes the result by less than a small documented tolerance --
    confirming the approved default is already effectively converged.
    """
    import src.feature_extraction.echo.him_distance as him_mod

    default_im = compute_ipsen_mikhailov(cache_a, cache_b, DEFAULT_GAMMA)

    original_quad = him_mod.quad

    def _wider_quad(func, a, b, **kwargs):
        all_omegas = np.concatenate([cache_a.omegas, cache_b.omegas])
        wider_b = float(all_omegas.max()) + 50.0 * DEFAULT_GAMMA  # 5x the default margin
        return original_quad(func, a, wider_b, **kwargs)

    monkeypatch.setattr(him_mod, "quad", _wider_quad)
    wider_im = compute_ipsen_mikhailov(cache_a, cache_b, DEFAULT_GAMMA)

    assert wider_im == pytest.approx(default_im, abs=1e-6)


# ---------------------------------------------------------------------------
# Range checks
# ---------------------------------------------------------------------------


def test_him_result_fields_within_expected_range(cache_a, cache_b):
    result = compute_him_distance(cache_a, cache_b)
    assert isinstance(result, HIMResult)
    tol = 1e-6
    assert -tol <= result.H <= 1 + tol
    assert -tol <= result.IM <= 1 + tol
    assert -tol <= result.HIM <= 1 + tol


# ---------------------------------------------------------------------------
# S. Non-negativity across several distinct graph pairs (HIM-review addendum)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed_pair", [(10, 11), (20, 21), (30, 31), (40, 41)])
def test_him_components_are_non_negative(seed_pair):
    seed1, seed2 = seed_pair
    cache1 = build_spectral_cache(build_hvg(_sequence(seed1)))
    cache2 = build_spectral_cache(build_hvg(_sequence(seed2)))
    result = compute_him_distance(cache1, cache2)
    assert result.H >= 0.0
    assert result.IM >= 0.0
    assert result.HIM >= 0.0


# ---------------------------------------------------------------------------
# T. Output is a single scalar suitable for direct inclusion in a feature
# vector (HIM-review addendum: confirms suitability for the planned
# [HIM_feature_1, ..., HIM_feature_N] Echo feature vector, without building
# that vector or any pipeline here).
# ---------------------------------------------------------------------------


def test_him_output_is_a_single_python_float(cache_a, cache_b):
    result = compute_him_distance(cache_a, cache_b)
    assert isinstance(result.HIM, float)
    assert not isinstance(result.HIM, np.ndarray)


# ---------------------------------------------------------------------------
# U. Equal graph-size requirement, explicit (HIM-review addendum): two
# distinct 50-node graphs are always comparable; the production entry point
# never silently pads/truncates a mismatched size (see test_rejects_mismatched_graph_sizes
# and test_rejects_non_50x50_shape above for the rejection side).
# ---------------------------------------------------------------------------


def test_equal_size_fifty_node_graphs_are_comparable(cache_a, cache_b):
    assert cache_a.adjacency.shape == cache_b.adjacency.shape == (SEQUENCE_LENGTH, SEQUENCE_LENGTH)
    result = compute_him_distance(cache_a, cache_b)
    assert isinstance(result, HIMResult)
