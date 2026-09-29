"""
Focused unit tests for barycentric pseudo-target construction
(src/fusion/gw/pseudo_targets.py), per Decision 021J.

Covers required items:
  10. barycentric row normalization
  11. correct pseudo-target dimensionality = 62
"""
import numpy as np
import pytest

from src.core.exceptions import FeatureExtractionError
from src.fusion.gw.pseudo_targets import compute_barycentric_pseudo_targets


def test_pseudo_target_dimensionality_is_62():
    n_fundus, n_echo = 5, 7
    rng = np.random.default_rng(0)
    P = rng.dirichlet(np.ones(n_echo), size=n_fundus) / n_fundus  # each row sums to 1/n_fundus
    Y = rng.uniform(size=(n_echo, 62))
    out = compute_barycentric_pseudo_targets(P, Y)
    assert out.shape == (n_fundus, 62)


def test_barycentric_row_normalization_matches_convex_combination():
    # Construct P so row i's mass, divided by mu_i, is a valid probability
    # distribution over the 3 Echo targets; verify the pseudo-target is
    # exactly the corresponding convex combination of Y's rows.
    n_fundus, n_echo = 2, 3
    mu = np.full(n_fundus, 1 / n_fundus)
    weights = np.array([[0.2, 0.3, 0.5], [0.1, 0.1, 0.8]])  # each row sums to 1
    P = weights * mu[:, None]
    Y = np.array([[1.0] * 62, [2.0] * 62, [4.0] * 62])
    out = compute_barycentric_pseudo_targets(P, Y, mu=mu)
    expected = weights @ Y
    assert np.allclose(out, expected, atol=1e-10)


def test_rejects_zero_mass_row():
    P = np.array([[0.0, 0.0, 0.0], [1 / 3, 1 / 3, 1 / 3]])
    Y = np.zeros((3, 62))
    with pytest.raises(FeatureExtractionError, match="zero total mass"):
        compute_barycentric_pseudo_targets(P, Y, mu=np.array([0.5, 0.5]))


def test_rejects_shape_mismatch():
    P = np.full((2, 3), 1 / 6)
    Y = np.zeros((4, 62))  # wrong number of Echo targets (4 != 3)
    with pytest.raises(FeatureExtractionError, match="shape"):
        compute_barycentric_pseudo_targets(P, Y)


def test_rejects_wrong_echo_dimension():
    P = np.full((2, 3), 1 / 6)
    Y = np.zeros((3, 40))  # not 62-D
    with pytest.raises(FeatureExtractionError, match="62"):
        compute_barycentric_pseudo_targets(P, Y)
