"""
Direct HVG Graph-Topology Features (new methodology, distance-free)
========================================================================
Every result so far in this experiment (see docs/echo_temporal_signal_experiment_report.md)
used the frozen pipeline's own paradigm: build one HVG per channel per patient, then
reduce it to a SINGLE scalar -- its HIM distance to one "most typical" healthy
training-fold representative graph (healthy_reference.select_healthy_representative).
That collapses an entire 50-node graph's structure into one number, and that one
number's quality depends on how well a single selected representative generalizes to
the rest of its class -- a narrow bottleneck, and the likely reason a 9-way sweep
of different input *signals* into that same distance-based reduction all converged to
the same ~55-65% accuracy band regardless of signal family, classifier, or view.

THIS MODULE: a genuinely different reduction of the same HVGs -- direct, per-patient
graph-topology descriptors, needing NO healthy reference and NO other patient's data
at all (so it is trivially leakage-free; each patient's features depend only on their
own video). This is a separate, well-established paradigm in visibility-graph time-series
classification (distinct from, but in the same network-science family as, Jurman et al.'s
HIM distance -- some features below reuse the identical Laplacian-spectral machinery
already validated in src/feature_extraction/echo/him_distance.py, reused unmodified):

    - Degree statistics (mean, std, Shannon entropy of the degree distribution):
      standard graph descriptors (Newman, "Networks: An Introduction", 2010).
    - Clustering coefficient / transitivity: standard graph descriptor (Newman, 2010;
      Watts & Strogatz, "Collective dynamics of 'small-world' networks", Nature 1998).
    - Degree assortativity coefficient: standard graph descriptor (Newman, "Assortative
      mixing in networks", Phys. Rev. Lett. 2002).
    - Algebraic connectivity (2nd-smallest Laplacian eigenvalue): computed from the SAME
      Laplacian this project's own him_distance.py already builds and validates
      (Jurman et al., arXiv:1201.2931v3, Sec. 2.3) -- reused via build_spectral_cache,
      not recomputed.
    - Graph energy (sum of |adjacency eigenvalues|) and spectral radius (largest
      adjacency eigenvalue): standard spectral graph descriptors (Gutman, "The energy
      of a graph", 1978; standard spectral graph theory).
    - Average shortest path length, diameter, global efficiency: standard graph
      descriptors (Newman, 2010; Latora & Marchiori, "Efficient behavior of small-world
      networks", Phys. Rev. Lett. 2001). An HVG is always connected (hvg.py: adjacent
      nodes i, i+1 are always linked), so these are always well-defined -- no
      disconnected-component handling is needed.

PROJECT-SPECIFIC: applying this feature SET to Echo HVGs, and combining per-channel
topology vectors into one patient record, are this project's own choices -- not a
direct claim from any single cited source.
"""

from typing import Dict

import networkx as nx
import numpy as np
from scipy.linalg import eigh

from src.core.exceptions import FeatureExtractionError
from src.feature_extraction.echo.him_distance import DEFAULT_GAMMA, build_spectral_cache

_ENTROPY_EPS = 1e-12


def compute_graph_topology_features(adjacency: np.ndarray) -> Dict[str, float]:
    """
    Computes ~10 direct topology descriptors for one (50, 50) binary,
    symmetric, zero-diagonal HVG adjacency matrix (the same contract
    hvg.build_hvg produces and him_distance.build_spectral_cache validates).
    No healthy reference, no other graph, and no other patient's data is
    used anywhere in this function.
    """
    cache = build_spectral_cache(adjacency, gamma=DEFAULT_GAMMA)  # validates shape/binary/symmetric/zero-diag
    graph = nx.from_numpy_array(cache.adjacency)
    n = graph.number_of_nodes()

    degrees = np.array([d for _, d in graph.degree()], dtype=np.float64)
    degree_probs = degrees / degrees.sum() if degrees.sum() > 0 else np.zeros_like(degrees)
    nonzero = degree_probs[degree_probs > _ENTROPY_EPS]
    degree_entropy = float(-np.sum(nonzero * np.log2(nonzero))) if nonzero.size > 0 else 0.0

    adjacency_eigenvalues = eigh(cache.adjacency.astype(np.float64), eigvals_only=True)
    graph_energy = float(np.sum(np.abs(adjacency_eigenvalues)))
    spectral_radius = float(np.max(adjacency_eigenvalues))

    laplacian_eigenvalues = np.sort(cache.eigenvalues)
    algebraic_connectivity = float(laplacian_eigenvalues[1])  # 2nd-smallest; 1st is always ~0

    if not nx.is_connected(graph):
        raise FeatureExtractionError("HVG is disconnected; this should be structurally impossible (hvg.py guarantee).")

    try:
        assortativity = nx.degree_assortativity_coefficient(graph)
        assortativity = float(assortativity) if np.isfinite(assortativity) else 0.0
    except Exception:
        assortativity = 0.0  # undefined for a graph with zero degree variance (e.g. a near-regular small graph)

    return {
        "degree_mean": float(degrees.mean()),
        "degree_std": float(degrees.std(ddof=0)),
        "degree_entropy": degree_entropy,
        "clustering_coefficient": float(nx.average_clustering(graph)),
        "assortativity": assortativity,
        "algebraic_connectivity": algebraic_connectivity,
        "graph_energy": graph_energy,
        "spectral_radius": spectral_radius,
        "avg_shortest_path_length": float(nx.average_shortest_path_length(graph)),
        "diameter": float(nx.diameter(graph)),
        "global_efficiency": float(nx.global_efficiency(graph)),
    }
