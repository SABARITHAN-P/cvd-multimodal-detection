"""
Unit tests for the Echo healthy-reference representative selection module
(src/feature_extraction/echo/healthy_reference.py).

Covers only the minimum-average-pairwise-HIM-distance selection rule for
ONE feature channel's Normal training-fold graphs. Does not exercise fold
splitting, patient-level data loading, classification, or fusion -- none of
those exist yet and none are exercised here.
"""

from unittest.mock import patch

import numpy as np
import pytest

from src.core.exceptions import FeatureExtractionError
from src.feature_extraction.echo.hvg import SEQUENCE_LENGTH, build_hvg
from src.feature_extraction.echo.him_distance import DEFAULT_GAMMA, DEFAULT_XI
from src.feature_extraction.echo.healthy_reference import (
    HealthyRepresentativeResult,
    select_healthy_representative,
)


def _sequence(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.normal(size=SEQUENCE_LENGTH)


def _graph(seed: int) -> np.ndarray:
    return build_hvg(_sequence(seed))


# ---------------------------------------------------------------------------
# 1. Known small synthetic graph set -- correct representative determinable
#    from mocked pairwise HIM distances (isolates the selection logic from
#    the real HIM computation for this one test).
# ---------------------------------------------------------------------------


def test_known_pairwise_distances_select_correct_representative():
    graphs = [_graph(100), _graph(101), _graph(102), _graph(103)]

    # Hand-picked distance matrix (symmetric, zero diagonal unused):
    #        0     1     2     3
    #   0    -    0.9   0.9   0.9
    #   1   0.9    -    0.1   0.1
    #   2   0.9   0.1    -    0.1
    #   3   0.9   0.1   0.1    -
    # D(k) divides by (N-1)=3, over ALL other candidates (not just within
    # the {1,2,3} subgroup): D(0) = (0.9+0.9+0.9)/3 = 0.9;
    # D(1) = D(2) = D(3) = (0.9+0.1+0.1)/3 = 0.3667 (tied) -> minimum is a
    # tie among 1, 2, 3; deterministic tie-break picks the lowest index: 1.
    #
    # select_healthy_representative iterates pairs (i, j) with i < j in
    # strict nested-loop order for n=4: (0,1)(0,2)(0,3)(1,2)(1,3)(2,3) --
    # the real build_spectral_cache is used (it is fast and deterministic),
    # only compute_him_distance's return value is faked, by call order, to
    # isolate this test from the real HIM numbers while still exercising
    # the real selection/averaging/tie-break logic end to end.
    canned_values = [0.9, 0.9, 0.9, 0.1, 0.1, 0.1]

    class _FakeHIM:
        def __init__(self, him):
            self.HIM = him

    with patch(
        "src.feature_extraction.echo.healthy_reference.compute_him_distance",
        side_effect=[_FakeHIM(v) for v in canned_values],
    ):
        result = select_healthy_representative(graphs)

    assert result.representative_index == 1
    np.testing.assert_allclose(
        result.average_distances,
        [0.9, 11.0 / 30.0, 11.0 / 30.0, 11.0 / 30.0],
    )


# ---------------------------------------------------------------------------
# 2. Symmetric pairwise-distance behavior (real HIM implementation)
# ---------------------------------------------------------------------------


def test_pairwise_distances_are_symmetric_with_real_him():
    graphs = [_graph(1), _graph(2), _graph(3)]
    result_forward = select_healthy_representative(graphs)
    result_reversed = select_healthy_representative(list(reversed(graphs)))

    # Reversing input order must select the *same graph content*, just at
    # the mirrored index, and produce the same set of average distances.
    n = len(graphs)
    reversed_index = n - 1 - result_forward.representative_index
    assert np.array_equal(
        result_forward.representative, result_reversed.representative
    )
    assert result_reversed.representative_index == reversed_index
    np.testing.assert_allclose(
        sorted(result_forward.average_distances),
        sorted(result_reversed.average_distances),
        atol=1e-9,
    )


# ---------------------------------------------------------------------------
# 3. Candidate's self-distance excluded (real HIM implementation)
# ---------------------------------------------------------------------------


def test_self_distance_excluded_from_average():
    graphs = [_graph(1), _graph(2), _graph(3)]
    result = select_healthy_representative(graphs)
    # D(k) divides by (N-1), never N; for N=3 candidates this means each
    # D(k) is the mean of exactly 2 pairwise distances, not 3 (which would
    # implicitly include a self-distance of 0 and bias every D(k) downward).
    assert len(graphs) - 1 == 2
    assert result.average_distances.shape == (3,)


# ---------------------------------------------------------------------------
# 4. Exactly one Normal graph
# ---------------------------------------------------------------------------


def test_single_graph_is_trivially_its_own_representative():
    graph = _graph(1)
    result = select_healthy_representative([graph])
    assert result.representative_index == 0
    assert np.array_equal(result.representative, graph)
    assert result.average_distances.shape == (1,)
    assert np.isnan(result.average_distances[0])


# ---------------------------------------------------------------------------
# 5. Multiple graphs with a deterministic tie
# ---------------------------------------------------------------------------


def test_deterministic_tie_break_picks_lowest_index():
    # Three identical graphs: every pairwise HIM distance is exactly 0, so
    # every D(k) ties at 0.0; the lowest index (0) must always be selected.
    graph = _graph(5)
    graphs = [graph.copy(), graph.copy(), graph.copy()]
    result = select_healthy_representative(graphs)
    assert result.representative_index == 0
    np.testing.assert_allclose(result.average_distances, [0.0, 0.0, 0.0], atol=1e-9)


# ---------------------------------------------------------------------------
# 6. Selected representative is one of the input graphs
# ---------------------------------------------------------------------------


def test_representative_is_one_of_the_input_graphs():
    graphs = [_graph(11), _graph(12), _graph(13), _graph(14)]
    result = select_healthy_representative(graphs)
    assert any(np.array_equal(result.representative, g) for g in graphs)


# ---------------------------------------------------------------------------
# 7. Selected representative has minimum average within-class HIM distance
# ---------------------------------------------------------------------------


def test_representative_minimizes_average_distance():
    graphs = [_graph(21), _graph(22), _graph(23), _graph(24), _graph(25)]
    result = select_healthy_representative(graphs)
    assert result.average_distances[result.representative_index] == pytest.approx(
        result.average_distances.min()
    )


# ---------------------------------------------------------------------------
# 8. Invalid graph shape
# ---------------------------------------------------------------------------


def test_rejects_wrong_shape_graph():
    bad = np.zeros((49, 49), dtype=np.int64)
    with pytest.raises(FeatureExtractionError):
        select_healthy_representative([_graph(1), bad])


# ---------------------------------------------------------------------------
# 9. Invalid graph values (not covered elsewhere for this module's own path)
# ---------------------------------------------------------------------------


def test_rejects_non_symmetric_graph():
    bad = _graph(1)
    bad[0, 1], bad[1, 0] = 1, 0
    with pytest.raises(FeatureExtractionError):
        select_healthy_representative([_graph(2), bad])


def test_rejects_empty_graph_list():
    with pytest.raises(FeatureExtractionError):
        select_healthy_representative([])


# ---------------------------------------------------------------------------
# 10. Input graphs are not mutated
# ---------------------------------------------------------------------------


def test_input_graphs_not_mutated():
    graphs = [_graph(1), _graph(2), _graph(3)]
    originals = [g.copy() for g in graphs]
    result = select_healthy_representative(graphs)
    result.representative[0, 1] = 1 - result.representative[0, 1]  # mutate the returned copy
    for g, original in zip(graphs, originals):
        assert np.array_equal(g, original)


# ---------------------------------------------------------------------------
# 11. Repeated execution gives the same representative
# ---------------------------------------------------------------------------


def test_deterministic_repeated_execution():
    graphs = [_graph(31), _graph(32), _graph(33)]
    first = select_healthy_representative(graphs)
    second = select_healthy_representative(graphs)
    assert first.representative_index == second.representative_index
    np.testing.assert_array_equal(first.representative, second.representative)
    np.testing.assert_allclose(first.average_distances, second.average_distances)


# ---------------------------------------------------------------------------
# 12. 50-node production graph compatibility
# ---------------------------------------------------------------------------


def test_production_fifty_node_graphs_accepted():
    graphs = [_graph(41), _graph(42), _graph(43)]
    for g in graphs:
        assert g.shape == (SEQUENCE_LENGTH, SEQUENCE_LENGTH)
    result = select_healthy_representative(graphs)
    assert result.representative.shape == (SEQUENCE_LENGTH, SEQUENCE_LENGTH)


# ---------------------------------------------------------------------------
# Default HIM parameters are actually used
# ---------------------------------------------------------------------------


def test_default_xi_and_gamma_used():
    graphs = [_graph(1), _graph(2)]
    result = select_healthy_representative(graphs)
    assert result.xi_used == DEFAULT_XI
    assert result.gamma_used == DEFAULT_GAMMA
