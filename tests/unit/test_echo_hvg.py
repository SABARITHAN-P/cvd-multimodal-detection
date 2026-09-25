"""
Unit tests for the Echo HVG module (src/feature_extraction/echo/hvg.py).

Covers only the horizontal-visibility graph construction confirmed from
Chavan et al., pp. 280-281, 284. No HIM/Hamming/Ipsen-Mikhailov behavior is
exercised here -- that module does not exist yet.
"""

import numpy as np
import pytest

from src.core.exceptions import FeatureExtractionError
from src.feature_extraction.echo.hvg import (
    SEQUENCE_LENGTH,
    build_hvg,
    visibility_adjacency,
)


def _path_graph(n: int) -> np.ndarray:
    """Expected adjacency when only adjacent nodes are ever connected."""
    expected = np.zeros((n, n), dtype=np.int64)
    for i in range(n - 1):
        expected[i, i + 1] = 1
        expected[i + 1, i] = 1
    return expected


def test_manual_five_point_sequence():
    # y = [3, 1, 2, 1, 4]. Hand-derived from y_k < min(y_i, y_j) for i < k < j:
    #   adjacent pairs (0,1)(1,2)(2,3)(3,4) always connect.
    #   (0,2): intermediate y1=1 < min(y0,y2)=min(3,2)=2  -> connected
    #   (0,3): intermediates y1=1,y2=2; max=2, min(y0,y3)=min(3,1)=1; 2<1 false -> not connected
    #   (0,4): intermediates y1,y2,y3 -> max=2; min(y0,y4)=min(3,4)=3; 2<3 -> connected
    #   (1,3): intermediate y2=2; min(y1,y3)=min(1,1)=1; 2<1 false -> not connected
    #   (1,4): intermediates y2,y3 -> max=2; min(y1,y4)=min(1,4)=1; 2<1 false -> not connected
    #   (2,4): intermediate y3=1; min(y2,y4)=min(2,4)=2; 1<2 -> connected
    sequence = [3, 1, 2, 1, 4]
    expected = np.array(
        [
            [0, 1, 1, 0, 1],
            [1, 0, 1, 0, 0],
            [1, 1, 0, 1, 1],
            [0, 0, 1, 0, 1],
            [1, 0, 1, 1, 0],
        ],
        dtype=np.int64,
    )
    result = visibility_adjacency(sequence)
    assert np.array_equal(result, expected)


def test_constant_sequence_connects_only_adjacent_nodes():
    # Strict inequality: an intermediate value equal to both endpoints
    # never satisfies y_k < min(y_i, y_j), so only adjacent nodes connect.
    sequence = np.full(SEQUENCE_LENGTH, 7.0)
    result = build_hvg(sequence)
    assert np.array_equal(result, _path_graph(SEQUENCE_LENGTH))


def test_monotonically_increasing_sequence_connects_only_adjacent_nodes():
    # For i < k < j in a strictly increasing sequence, y_i < y_k < y_j, so
    # y_k > min(y_i, y_j) = y_i always -> only adjacent nodes connect.
    sequence = np.arange(SEQUENCE_LENGTH, dtype=np.float64)
    result = build_hvg(sequence)
    assert np.array_equal(result, _path_graph(SEQUENCE_LENGTH))


def test_monotonically_decreasing_sequence_connects_only_adjacent_nodes():
    sequence = np.arange(SEQUENCE_LENGTH, dtype=np.float64)[::-1]
    result = build_hvg(sequence)
    assert np.array_equal(result, _path_graph(SEQUENCE_LENGTH))


def test_symmetry():
    rng = np.random.default_rng(42)
    sequence = rng.normal(size=SEQUENCE_LENGTH)
    result = build_hvg(sequence)
    assert np.array_equal(result, result.T)


def test_zero_diagonal():
    rng = np.random.default_rng(7)
    sequence = rng.normal(size=SEQUENCE_LENGTH)
    result = build_hvg(sequence)
    assert np.all(np.diag(result) == 0)


def test_binary_adjacency():
    rng = np.random.default_rng(11)
    sequence = rng.normal(size=SEQUENCE_LENGTH)
    result = build_hvg(sequence)
    assert set(np.unique(result).tolist()).issubset({0, 1})


def test_adjacent_nodes_are_always_connected():
    rng = np.random.default_rng(3)
    sequence = rng.normal(size=SEQUENCE_LENGTH)
    result = build_hvg(sequence)
    for i in range(SEQUENCE_LENGTH - 1):
        assert result[i, i + 1] == 1


@pytest.mark.parametrize("bad_sequence", [[0.0] * 49, [0.0] * 51, []])
def test_rejects_wrong_length(bad_sequence):
    with pytest.raises(FeatureExtractionError):
        build_hvg(bad_sequence)


def test_rejects_nan():
    sequence = [0.0] * SEQUENCE_LENGTH
    sequence[10] = float("nan")
    with pytest.raises(FeatureExtractionError):
        build_hvg(sequence)


def test_rejects_inf():
    sequence = [0.0] * SEQUENCE_LENGTH
    sequence[25] = float("inf")
    with pytest.raises(FeatureExtractionError):
        build_hvg(sequence)


def test_rejects_negative_inf():
    sequence = [0.0] * SEQUENCE_LENGTH
    sequence[0] = float("-inf")
    with pytest.raises(FeatureExtractionError):
        build_hvg(sequence)


def test_rejects_non_numeric_input():
    sequence = ["a"] * SEQUENCE_LENGTH
    with pytest.raises(FeatureExtractionError):
        build_hvg(sequence)


def test_deterministic():
    rng = np.random.default_rng(99)
    sequence = rng.normal(size=SEQUENCE_LENGTH)
    first = build_hvg(sequence)
    second = build_hvg(sequence)
    assert np.array_equal(first, second)


# ---------------------------------------------------------------------------
# Additional validation tests (HVG-stage review, Chavan et al. re-verification)
# ---------------------------------------------------------------------------


def test_output_has_exactly_fifty_nodes():
    rng = np.random.default_rng(21)
    sequence = rng.normal(size=SEQUENCE_LENGTH)
    result = build_hvg(sequence)
    assert result.shape == (50, 50)


def test_no_self_loops():
    # Restated explicitly (beyond test_zero_diagonal) per the HVG-stage
    # review checklist: a node can never be connected to itself, since the
    # visibility condition only ever compares distinct indices i < j.
    rng = np.random.default_rng(23)
    sequence = rng.normal(size=SEQUENCE_LENGTH)
    result = build_hvg(sequence)
    for i in range(SEQUENCE_LENGTH):
        assert result[i, i] == 0


def test_no_duplicate_edge_representation():
    # The adjacency matrix stores each undirected edge as a single
    # symmetric pair A[i,j] == A[j,i] in {0, 1}; there is no mechanism by
    # which an edge could be represented more than once (no multigraph
    # structure, no weights) -- confirmed by checking every value is
    # strictly 0 or 1 and that the matrix equals its own transpose.
    rng = np.random.default_rng(29)
    sequence = rng.normal(size=SEQUENCE_LENGTH)
    result = build_hvg(sequence)
    assert np.array_equal(result, result.T)
    assert set(np.unique(result).tolist()).issubset({0, 1})


def test_known_non_adjacent_visibility_and_non_visibility_case():
    # y = [2, 6, 1, 6, 2, 6, 1]. Hand-derived per x_k < min(x_i, x_j) for
    # all intermediate k, i < k < j:
    #   (0,2): intermediate y1=6; min(y0,y2)=min(2,1)=1; 6<1 false -> not connected
    #   (0,4): intermediates y1=6,y2=1,y3=6; max=6; min(y0,y4)=min(2,2)=2; 6<2 false -> not connected
    #   (2,4): intermediate y3=6; min(y2,y4)=min(1,2)=1; 6<1 false -> not connected
    #   (0,6): intermediates y1..y5 -> max=6; min(y0,y6)=min(2,1)=1; 6<1 false -> not connected
    #   (2,6): intermediates y3=6,y4=2,y5=6 -> max=6; min(y2,y6)=min(1,1)=1; 6<1 false -> not connected
    #   (1,3): intermediate y2=1; min(y1,y3)=min(6,6)=6; 1<6 true -> connected
    #   (3,5): intermediate y4=2; min(y3,y5)=min(6,6)=6; 2<6 true -> connected
    sequence = [2, 6, 1, 6, 2, 6, 1]
    result = visibility_adjacency(sequence)
    for i, j in [(0, 2), (0, 4), (2, 4), (0, 6), (2, 6)]:
        assert result[i, j] == 0, f"expected ({i},{j}) not visible"
        assert result[j, i] == 0
    for i, j in [(1, 3), (3, 5)]:
        assert result[i, j] == 1, f"expected ({i},{j}) visible"
        assert result[j, i] == 1


def test_node_order_follows_temporal_input_order():
    # Node k in the adjacency matrix must correspond to the k-th temporal
    # sample, in input order -- verified by checking that permuting the
    # input sequence changes which node indices carry which connectivity
    # pattern (i.e. the mapping is positional, not sorted/reordered).
    sequence = [5.0, 1.0, 5.0] + [0.0] * (SEQUENCE_LENGTH - 3)
    result = build_hvg(sequence)
    # Node 0 (value 5.0) and node 2 (value 5.0) are not adjacent indices,
    # separated by node 1 (value 1.0 < min(5.0, 5.0)=5.0) -> visible.
    assert result[0, 2] == 1
    # Reversing the same three leading values moves the "low" sample to a
    # different node index; connectivity must follow the new positions.
    reversed_sequence = [0.0] * (SEQUENCE_LENGTH - 3) + [5.0, 1.0, 5.0]
    reversed_result = build_hvg(reversed_sequence)
    assert reversed_result[SEQUENCE_LENGTH - 3, SEQUENCE_LENGTH - 1] == 1
