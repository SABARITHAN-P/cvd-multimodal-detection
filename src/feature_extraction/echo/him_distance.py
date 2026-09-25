"""
Hamming-Ipsen-Mikhailov (HIM) Distance
========================================
Implements the Hamming distance, the Ipsen-Mikhailov spectral distance, and
their HIM combination exactly as source-audited from:

  - Jurman, Visintainer, Filosi, Riccadonna & Furlanello, "The HIM glocal
    metric and kernel for network comparison and classification"
    (arXiv:1201.2931v3): Hamming (Eq. 1, p.3), Laplacian/spectral density/
    gamma-normalization (Sec. 2.3, p.3-4, Appendix A), HIM combination
    (Eq. 5, p.4), xi=1 default (p.2, p.5).
  - Ipsen & Mikhailov, "Evolutionary reconstruction of networks"
    (arXiv:nlin/0111023v1): the underlying Laplacian/vibrational-spectrum
    dynamical model and spectral-density definition (p.1, Eq.1) that Jurman's
    normalized IM distance builds on. Ipsen & Mikhailov's own paper does NOT
    define the [0,1]-normalized IM or the gamma-normalization condition --
    that refinement is Jurman et al.'s own contribution.
  - Chavan, Ranjan, Shrivastav & Janardhanan, "EMD and Horizontal Visibility
    Graph Based Disease Tagging for Covid-Positive Chest Radiographs"
    (pp. 273-298): confirms the HIM combination formula verbatim (p.282) and
    that the graphs being compared are undirected, unweighted HVGs.

The Horizontal Visibility Graph itself is NOT implemented here -- it comes
from src.feature_extraction.echo.hvg (Chavan's horizontal-visibility
condition, pp. 280-281). This module only compares two already-built graphs.

Two numeric choices below are PROJECT-SPECIFIC, not claims from the source
papers, and are documented as such at their point of use:
  - gamma = 0.4752742: this IS a source value (Jurman Appendix A, p.30
    table, the tabulated normalized-gamma solution of eps_gamma(E_N,F_N)=1
    for N=50), not invented -- but N=50 being our production graph size is
    a project decision (locked in prior design turns), not a paper claim.
  - The numerical integration truncation bound omega_max = max(omegas) +
    10*gamma used to evaluate the IM integral over a finite range: neither
    source paper gives a general-graph truncation rule (only the special
    empty-graph/complete-graph case used to derive gamma has a closed form).
    This truncation choice is a PROJECT-SPECIFIC numerical approximation.
"""

from dataclasses import dataclass
from typing import Tuple

import numpy as np
from scipy.integrate import quad
from scipy.linalg import eigh

from src.core.exceptions import FeatureExtractionError
from src.feature_extraction.echo.hvg import SEQUENCE_LENGTH as GRAPH_SIZE

# Jurman et al., Appendix A, p.30 table: the tabulated normalized gamma
# (undirected case) for N=50 nodes, the unique solution of
# eps_gamma(E_50, F_50) = 1 (Eq. 3, p.4). A source value, not invented.
DEFAULT_GAMMA = 0.4752742

# Jurman et al., p.2 and p.5: "In absence of a gold standard driving the
# search for the optimal weight ratio, we decided for an equal contribution
# from the two components xi=1 as the most natural choice." Kept
# configurable per the project's own decision to allow future sensitivity
# analysis, not hard-coded as the only permitted value.
DEFAULT_XI = 1.0

# Tolerance for treating a Laplacian eigenvalue that is a tiny negative
# floating-point artifact (e.g. -1e-12) as exactly zero before taking its
# square root. A genuinely negative eigenvalue beyond this tolerance would
# mean L=D-A is not positive semidefinite, which cannot happen for a valid
# symmetric 0/1 adjacency matrix with correctly computed degrees -- so this
# is round-off handling only, never a silent repair of invalid input.
_EIGENVALUE_ZERO_TOL = 1e-9

# Tolerance for comparing a cache's stored gamma against a requested gamma.
_GAMMA_MATCH_TOL = 1e-12


@dataclass(frozen=True)
class GraphSpectralCache:
    """
    Caches everything derived from one graph's adjacency matrix that HIM
    computation needs, so that eigendecomposition is performed exactly once
    per graph regardless of how many pairwise comparisons that graph
    participates in (critical for representative selection, which compares
    every candidate against every other candidate).

    Fields:
        adjacency: the original (N, N) binary adjacency matrix.
        laplacian: L = D - A (Jurman p.3; Ipsen & Mikhailov p.1).
        eigenvalues: all N Laplacian eigenvalues, ascending, including the
            zero mode at index 0.
        omegas: the N-1 non-zero vibrational frequencies omega_i = sqrt(lambda_i),
            i=1..N-1 (Jurman p.3; the zero mode is excluded from the
            spectral-density summation, per source).
        gamma: the gamma this cache's K was normalized for. IM computation
            must be requested with this exact gamma -- reusing a cache built
            for one gamma with a different gamma would silently produce an
            incorrect spectral density, so callers must rebuild the cache if
            gamma changes (enforced explicitly by compute_ipsen_mikhailov).
        K: the per-graph normalization constant (Jurman p.3-4) such that
            integral_0^infinity rho(omega, gamma) d(omega) = 1 for this
            graph's spectrum at this cache's gamma. Computed here via the
            exact closed-form antiderivative of a single Lorentzian term,
            arctan((omega-omega_i)/gamma)/gamma, evaluated on [0, infinity)
            -- the same closed-form pattern Jurman's own Appendix A uses to
            derive K for the empty/complete-graph special case (p.26-27),
            generalized here to an arbitrary spectrum. This is an exact
            evaluation of the stated integral, not a numerical approximation.
    """

    adjacency: np.ndarray
    laplacian: np.ndarray
    eigenvalues: np.ndarray
    omegas: np.ndarray
    gamma: float
    K: float


def _validate_adjacency(adjacency: np.ndarray, expected_n: int = None) -> np.ndarray:
    """
    Validates a 0/1, symmetric, zero-diagonal adjacency matrix. Rejects
    (raises FeatureExtractionError) rather than silently repairing invalid
    input. If expected_n is given, also enforces that exact node count.
    """
    arr = np.asarray(adjacency)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        raise FeatureExtractionError(f"Adjacency matrix must be square 2D; got shape {arr.shape}")
    n = arr.shape[0]
    if expected_n is not None and n != expected_n:
        raise FeatureExtractionError(
            f"Adjacency matrix must have exactly {expected_n} nodes; got {n}"
        )
    if n < 2:
        raise FeatureExtractionError(f"Adjacency matrix must have at least 2 nodes; got {n}")
    if not np.isin(arr, [0, 1]).all():
        raise FeatureExtractionError("Adjacency matrix must be binary ({0, 1} entries only)")
    if not np.array_equal(arr, arr.T):
        raise FeatureExtractionError("Adjacency matrix must be symmetric (undirected graph)")
    if not np.all(np.diag(arr) == 0):
        raise FeatureExtractionError("Adjacency matrix must have a zero diagonal (no self-loops)")
    return arr.astype(np.int64)


def compute_hamming(A1: np.ndarray, A2: np.ndarray) -> float:
    """
    Normalized Hamming distance between two graphs on the same N nodes.
    Jurman et al., Eq. 1, p.3:

        H(N1,N2) = 1/[N(N-1)] * sum_{i != j} |A1_ij - A2_ij|

    Symmetric by construction (|A1-A2| = |A2-A1|). Returns a float in [0,1].
    Validated generically (any matching N >= 2), not pinned to N=50, since
    Eq. 1 itself is N-generic -- the N=50 production requirement is enforced
    upstream, in build_spectral_cache.
    """
    a1 = _validate_adjacency(A1)
    a2 = _validate_adjacency(A2)
    if a1.shape != a2.shape:
        raise FeatureExtractionError(
            f"Cannot compute Hamming distance between graphs of different size: "
            f"{a1.shape} vs {a2.shape}"
        )
    n = a1.shape[0]
    numerator = np.abs(a1.astype(np.int64) - a2.astype(np.int64)).sum()
    return float(numerator) / float(n * (n - 1))


def _laplacian_spectrum(adjacency: np.ndarray) -> np.ndarray:
    """
    Computes L = D - A's eigenvalues via a symmetric eigensolver (scipy's
    eigh, appropriate for a real symmetric matrix), ascending order,
    including the zero mode at index 0. Clips tiny negative round-off
    (below _EIGENVALUE_ZERO_TOL in magnitude) to exactly zero; raises if an
    eigenvalue is negative beyond that tolerance, since L is always positive
    semidefinite for a valid symmetric 0/1 adjacency matrix and a
    substantially negative eigenvalue would indicate invalid input rather
    than round-off.
    """
    degrees = adjacency.sum(axis=1)
    laplacian = np.diag(degrees).astype(np.float64) - adjacency.astype(np.float64)
    eigenvalues = eigh(laplacian, eigvals_only=True)

    too_negative = eigenvalues < -_EIGENVALUE_ZERO_TOL
    if too_negative.any():
        raise FeatureExtractionError(
            f"Laplacian has eigenvalue(s) below -{_EIGENVALUE_ZERO_TOL} "
            f"(min={eigenvalues.min()}); this indicates invalid input, not "
            f"floating-point round-off, since L=D-A is positive semidefinite "
            f"for any valid symmetric 0/1 adjacency matrix."
        )
    eigenvalues = np.where(
        np.abs(eigenvalues) < _EIGENVALUE_ZERO_TOL, 0.0, eigenvalues
    )
    return laplacian, eigenvalues


def _spectral_normalization_constant(omegas: np.ndarray, gamma: float) -> float:
    """
    Exact closed-form K such that integral_0^infinity rho(omega,gamma)
    d(omega) = 1, where rho is the sum-of-Lorentzians spectral density
    (Jurman p.3-4). Uses the exact antiderivative of a single Lorentzian
    term on [0, infinity):

        integral_0^inf domega / ((omega-w)^2 + gamma^2)
            = (1/gamma) * (pi/2 + arctan(w/gamma))   for w >= 0

    (the same closed form Jurman's Appendix A derives for the empty- and
    complete-graph special cases, p.26-27, generalized here to an arbitrary
    spectrum). This is an exact evaluation, not a numerical approximation.
    """
    per_mode_integral = (np.pi / 2.0 + np.arctan(omegas / gamma)) / gamma
    denominator = gamma * per_mode_integral.sum()
    return 1.0 / denominator


def _build_spectral_cache_unchecked(adjacency: np.ndarray, gamma: float) -> GraphSpectralCache:
    """
    Builds a GraphSpectralCache with NO node-count enforcement. Internal
    helper: used by build_spectral_cache (which enforces N=GRAPH_SIZE=50 for
    production) and, directly, by tests validating the Hamming/IM/HIM
    sub-formulas against Jurman's own N=8 worked example (p.6-7). This never
    weakens the production N=50 contract -- build_spectral_cache is the only
    production entry point and still enforces it.
    """
    if gamma <= 0:
        raise FeatureExtractionError(f"gamma must be > 0; got {gamma}")
    laplacian, eigenvalues = _laplacian_spectrum(adjacency)
    omegas = np.sqrt(eigenvalues[1:])  # drop the zero mode (index 0), per source
    K = _spectral_normalization_constant(omegas, gamma)
    return GraphSpectralCache(
        adjacency=adjacency.copy(),
        laplacian=laplacian,
        eigenvalues=eigenvalues,
        omegas=omegas,
        gamma=gamma,
        K=K,
    )


def build_spectral_cache(adjacency: np.ndarray, gamma: float = DEFAULT_GAMMA) -> GraphSpectralCache:
    """
    Production entry point: builds a GraphSpectralCache for one Echo HVG.
    Enforces the N=GRAPH_SIZE=50 node-count contract (Task 1 of the
    implementation spec) in addition to the general adjacency validation
    (binary, symmetric, zero-diagonal). Call this once per graph; reuse the
    returned cache across every pairwise comparison that graph participates
    in (do not rebuild it per comparison).
    """
    validated = _validate_adjacency(adjacency, expected_n=GRAPH_SIZE)
    return _build_spectral_cache_unchecked(validated, gamma)


def _spectral_density(omega: float, cache: GraphSpectralCache) -> float:
    """rho(omega, cache.gamma) for one graph's cached spectrum (Jurman p.3-4)."""
    gamma = cache.gamma
    return cache.K * np.sum(gamma / ((omega - cache.omegas) ** 2 + gamma ** 2))


def compute_ipsen_mikhailov(
    cache1: GraphSpectralCache, cache2: GraphSpectralCache, gamma: float
) -> float:
    """
    Normalized Ipsen-Mikhailov distance (Jurman Eq. 4, p.4):

        IM(N1,N2) = sqrt( integral_0^infinity [rho1(omega,gamma) - rho2(omega,gamma)]^2 d(omega) )

    Requires PRE-BUILT caches (never redoes eigendecomposition here).
    Validates that both caches were built with the exact gamma being
    requested -- reusing a cache built for a different gamma would silently
    produce an incorrect spectral density, so this is rejected explicitly
    rather than allowed to happen quietly.

    NUMERICAL INTEGRATION (project-specific, not source-specified): the
    integral's upper limit is infinity; neither Ipsen & Mikhailov nor Jurman
    et al. gives a general-graph finite truncation rule (only the special
    empty-graph/complete-graph case used to derive gamma has a closed form,
    Jurman Appendix A). This implementation truncates at

        omega_max = max(all omega_i from both graphs) + 10 * gamma

    and integrates numerically (scipy.integrate.quad) over [0, omega_max].
    This is a PROJECT-SPECIFIC numerical approximation, not a claim from the
    source papers.
    """
    if gamma <= 0:
        raise FeatureExtractionError(f"gamma must be > 0; got {gamma}")
    if abs(cache1.gamma - gamma) > _GAMMA_MATCH_TOL:
        raise FeatureExtractionError(
            f"cache1 was built with gamma={cache1.gamma}, but gamma={gamma} was "
            f"requested; a spectral cache must not be reused with a different "
            f"gamma (its K normalization constant would be incorrect)."
        )
    if abs(cache2.gamma - gamma) > _GAMMA_MATCH_TOL:
        raise FeatureExtractionError(
            f"cache2 was built with gamma={cache2.gamma}, but gamma={gamma} was "
            f"requested; a spectral cache must not be reused with a different "
            f"gamma (its K normalization constant would be incorrect)."
        )
    if cache1.adjacency.shape != cache2.adjacency.shape:
        raise FeatureExtractionError(
            f"Cannot compute Ipsen-Mikhailov distance between graphs of "
            f"different size: {cache1.adjacency.shape} vs {cache2.adjacency.shape}"
        )

    all_omegas = np.concatenate([cache1.omegas, cache2.omegas])
    omega_max = float(all_omegas.max()) + 10.0 * gamma

    def _squared_density_difference(omega: float) -> float:
        return (_spectral_density(omega, cache1) - _spectral_density(omega, cache2)) ** 2

    integral_value, _abserr = quad(_squared_density_difference, 0.0, omega_max)
    integral_value = max(integral_value, 0.0)  # clip tiny numerical negative noise only
    return float(np.sqrt(integral_value))


def compute_him(H: float, IM: float, xi: float) -> float:
    """
    HIM combination (Jurman Eq. 5, p.4; matches Chavan p.282 verbatim):

        HIM_xi = 1/sqrt(1+xi) * sqrt(H^2 + xi*IM^2)

    xi=0 gives HIM=H exactly; xi -> infinity gives HIM -> IM.
    """
    if xi < 0:
        raise FeatureExtractionError(f"xi must be >= 0; got {xi}")
    return float((1.0 / np.sqrt(1.0 + xi)) * np.sqrt(H ** 2 + xi * IM ** 2))


@dataclass(frozen=True)
class HIMResult:
    """Result of one HIM comparison. H, IM, HIM are all in [0,1] (Jurman p.4-5)."""

    H: float
    IM: float
    HIM: float
    xi_used: float
    gamma_used: float


def compute_him_distance(
    cache1: GraphSpectralCache,
    cache2: GraphSpectralCache,
    xi: float = DEFAULT_XI,
    gamma: float = DEFAULT_GAMMA,
) -> HIMResult:
    """
    Top-level HIM computation. Receives PRE-BUILT spectral caches (from
    build_spectral_cache, called once per graph by the caller) and never
    performs eigendecomposition itself -- callers comparing one graph
    against many others (e.g. representative selection) must build each
    graph's cache exactly once and pass it to every comparison it
    participates in.
    """
    H = compute_hamming(cache1.adjacency, cache2.adjacency)
    IM = compute_ipsen_mikhailov(cache1, cache2, gamma)
    HIM = compute_him(H, IM, xi)
    return HIMResult(H=H, IM=IM, HIM=HIM, xi_used=xi, gamma_used=gamma)
