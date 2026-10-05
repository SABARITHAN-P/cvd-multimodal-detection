"""
HIM-Distance Echo + Fundus OT/Binomial Fusion (SEPARATE from the topology-feature
multimodal_fusion_experiment package -- no imports between the two, by design)
========================================================================================
Same overall architecture as scripts/multimodal_fusion_experiment/ (Gromov-Wasserstein
OT mapping a Fundus patient into Echo's feature space, per class, then a binomial/
product-of-experts combination of two classifiers' probability outputs), but using the
project's FROZEN 62-D HIM-distance-to-healthy-reference Echo representation (Decision
009/019/021) instead of this session's experimental graph-topology features, and the
frozen 12-D Baseline Fundus representation (Decision 008/018) instead of rgb_combined.

Because this representation is exactly what the existing GW infrastructure was built
for, this experiment reuses it COMPLETELY unmodified (no generic workarounds needed):
    - src.fusion.gw.costs.{compute_fundus_cost_matrix, compute_echo_cost_matrix,
      compute_echo_patient_graphs}
    - src.fusion.gw.class_conditional.run_class_conditional_gw (the full frozen
      per-class GW + pseudo-target orchestration)
    - src.fusion.gw.ridge_mapping.fit_class_ridge_mapping (62-D, exact match)
    - src.fusion.gw.pseudo_targets (62-D, exact match)

NEW in this package: the fixed-reference Echo target-vector build (echo_target_build.py
-- the "eventual fold-orchestration driver" class_conditional.py's own docstring notes
was not yet implemented), and the binomial fusion driver (run_him_fusion_experiment.py).
"""
