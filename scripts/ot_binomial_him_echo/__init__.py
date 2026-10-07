"""
OT + Binomial Fusion, Echo-Side Ablation: HIM distance-to-healthy instead of
graph-topology features.
=====================================================================================
NEW, SEPARATE branch (experiment/ot-binomial-him-echo). Does not modify the existing
OT+Binomial experiment (scripts/multimodal_fusion_experiment/) or the main pipeline --
only imports from the former, unmodified.

Answers one question: holding everything else fixed (Fundus FFT+EMD features, the
Optimal Transport bridge, the binomial/Bernoulli decision-level combination, the same
25-fold protocol), what happens if the Echo-side representation goes back to the
original HIM-distance-to-healthy-reference method instead of the direct graph-topology
descriptors the existing best OT+Binomial result (0.787 accuracy) used?

Only new module: echo_him_lookup.py, which builds a FIXED (not Fundus-fold-dependent)
6-D HIM-distance Echo vector (2 views x 3 "intensity_basic" channels -- the same signal
construction already used for the topology comparison, so only the post-HVG step
changes) for the 104-patient Echo OT roster, using the project's FROZEN, unmodified
hvg.build_hvg / healthy_reference.select_healthy_representative / him_distance
.compute_him_distance (all enforce the standard N=50 graph size, since full,
un-segmented sequences are used here -- no new HIM/HVG math, only a different signal
scope than the frozen pipeline's own 31-channel representation, kept narrow so this is
a controlled, single-variable ablation against the existing topology-feature result).

Everything else (GW cost matrices, Ridge mapping, binomial fusion rule, classifier
registry) is reused unmodified from scripts.multimodal_fusion_experiment.
"""
