# 07_feature_fusion.md

STATUS: PARTIALLY RESOLVED. The combination mechanism (Section 2's first open item) was
resolved by explicit supervisor decision (Decision 022, Decision 021L audit) — see Section 1a.
The fused-representation ANOVA feature count was resolved by Decision 022C — see Section 1b.
The remaining items in Section 2 are still unresolved — see `docs/06_optimal_transport.md` for
the (also proposed, not frozen) upstream translation methodology that fusion will consume.

## 1. What fusion receives as input (per Decision 021, `docs/06_optimal_transport.md`)

For a given Fundus patient `x*`:

- The original Fundus feature vector (dimensionality depends on the eventual Fundus variant
  selected for the downstream classifier — not necessarily the same 12-D Baseline vector
  used for the GW/regression translation stage; this has not been decided).
- Two estimated 62-D Echo feature vectors: `ŷ_Normal(x*)` and `ŷ_Abnormal(x*)`, both produced
  without using `x*`'s true label (Section 6 of `docs/06_optimal_transport.md`).

## 1a. RESOLVED — combination mechanism (Decision 022)

Following the Decision 021L audit (comparing concatenation, averaging, and a training-only
learned gate — all found leakage-safe, with trade-offs documented in that audit), the
supervisor selected **concatenation of both class-conditional estimates with the original
Fundus features**:

```
[Fundus 12D, ŷ_Normal(x*) 62D, ŷ_Abnormal(x*) 62D]   = 136D per patient
```

No true (validation/test) label is ever used to choose between `ŷ_Normal` and `ŷ_Abnormal` —
both are always included, exactly as `docs/06_optimal_transport.md` §6 already requires of the
upstream Ridge stage. This is a single vector per patient (136-D if the downstream classifier
uses the same 12-D Baseline Fundus representation as the GW/regression stage — Section 1's own
open item on the classifier's Fundus variant is not resolved by this decision, so the exact
final dimensionality remains conditional on that separate choice). This decision does not by
itself authorize implementation of the fusion code — see Section 4.

## 1b. RESOLVED — ANOVA feature count for the fused representation (Decision 022C)

For the 136D fused representation, ANOVA `SelectKBest` uses **k=68**, corresponding to
one-half of the fused feature dimensionality (136/2=68). This extends the dimensionality-based
convention used for the 62D Echo representation (Decision 013, k=31) to the fused
representation. k=68 is a predefined methodology parameter and is **not** selected using
validation/test performance. This is a new, explicit fusion-stage decision — it does not reuse
Fundus's k=15 (Decision 008), whose rationale (the 16-patient ICU validation cohort) does not
define the fused representation. Recorded in `configs/optimization/anova_fusion.yaml` and
`configs/evaluation/fusion_evaluation.yaml`; implemented via
`src/fusion/evaluation_adapter.py::FUSION_ANOVA_CONFIG_PATH` /
`run_fused_fold_classifier` (Decision 022B's adapter). Per Decision 022C's own instructions,
this value is now frozen and is not to be reopened or compared against alternative k values in
a future experiment.

## 2. What is still explicitly NOT decided
- The downstream multimodal classifier's target label (no Fundus↔Echo label correspondence
  has been established anywhere in this project — see the earlier scientific-role audits).
- The downstream classifier family, hyperparameters, or evaluation protocol (the existing
  four-classifier whitelist — DT/RF/SVM/KNN — and its hyperparameters are reused unchanged by
  the Decision 022B adapter, but no fusion-specific evaluation *run* has been authorized yet).
- The baseline-comparison protocol (Fundus-only vs. fused performance).

## 3. Constraint carried over from the rest of the project

Whatever fusion mechanism is eventually chosen must remain classical / non-deep-learning,
consistent with `CLAUDE.md` §2 ("Constraint Compliance") — the same constraint that ruled
out GENOT-Q for the translation stage applies equally here.

## 4. Next decision

A separate methodology audit is required to resolve Section 2 before any fusion code is
written. This document will be updated once that audit is completed and a fusion decision is
recorded in `CLAUDE.md`'s Supervisor Decisions section.
