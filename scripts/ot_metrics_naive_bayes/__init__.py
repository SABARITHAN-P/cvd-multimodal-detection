"""
OT-Metrics-as-Features + Gaussian Naive Bayes (NEW, SEPARATE experiment)
=====================================================================================
Branch: experiment/ot-metrics-naive-bayes. Does not modify, or depend on the output of,
the main pipeline or any other experiment branch.

Per explicit supervisor instruction (relayed through the user, confirmed in three rounds
of clarification):
  1. Do NOT estimate/fabricate a feature vector for a missing modality (the project's
     existing OT+Ridge "estimated Echo vector" mechanism is explicitly NOT used here).
  2. Instead, for a given patient, solve a SINGLE Optimal Transport problem and extract
     scalar DIAGNOSTIC metrics from that solve directly -- these scalar numbers ARE the
     feature(s) handed to a Gaussian Naive Bayes classifier, not a reconstructed vector.
  3. The six candidate metrics (Marginal error, Modality mixing score, Sinkhorn
     divergence, Structure score, Silhouette score, Plan entropy) should each be tried
     empirically; whichever gives the best real, non-degenerate result is kept -- not
     pre-selected by assumption.
  4. The mechanism must work whether a patient has one modality or both: single-modality
     OT compares the patient against a same-modality reference population (mirroring the
     project's existing EMD/HIM-to-healthy-reference pattern); both-modality OT uses a
     single joint solve (not two separate single-modality solves run side by side).

Per-patient "value" construction (this experiment's own design, not a claim from a
specific paper -- flagged explicitly per this project's standing documentation
convention): for a given patient and a chosen metric, the patient's feature vector is
inserted into the Normal reference pool and the Normal-vs-Abnormal pool-level OT metric
is recomputed ("if Normal"), then the same is done inserting into the Abnormal pool
("if Abnormal"). The resulting 2-number [value_if_Normal, value_if_Abnormal] vector is
what Gaussian Naive Bayes classifies -- mirroring this project's existing dual
class-conditional-hypothesis pattern (used elsewhere for the OT+Ridge Echo estimates and
the original ORS-EMD nearest-representative method), applied here to OT diagnostics
instead of a feature vector.

Modules:
    ot_metrics.py        -- the six metric computations, built on the project's existing
                             entropic-OT Sinkhorn solver (src/fusion/gw/solver.py
                             ._sinkhorn_log, reused unmodified).
    fundus_experiment.py -- Fundus-only evaluation (single modality vs. the existing
                             97-patient Fundus reference cohort).
"""
