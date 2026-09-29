# 06_optimal_transport.md

STATUS: PROPOSED — NOT YET FROZEN. This document records the outcome of an extended
read-only methodology audit (referenced internally as "Decision 021 through Decision 021F").
Nothing described here has been implemented. No supervisor/project sign-off has yet been
recorded. Do not treat any formula, population, or hyperparameter below as adopted until
CLAUDE.md's Decision 021 entry is explicitly marked FROZEN.

## 0. Historical record — do not delete

An earlier candidate methodology, **GENOT-Q** (Generative Entropic Neural Optimal Transport,
Klein et al.), was investigated in substantial depth: its mathematical formulation, its
compatibility with unpaired Fundus (12-D) → Echo (62-D) translation, its outer-CV fitting
boundary, its hyperparameters, and a full a-priori-freeze specification were all worked out
and were, at one point, ready for implementation as Decisions 021–027.

**GENOT-Q was ultimately rejected**, not for any mathematical deficiency, but because its
generator is a trainable neural conditional flow-matching model (a continuous normalizing
flow parameterized by a neural vector field `v_{t,θ}`, fit by gradient descent). This directly
conflicts with the project's own standing constraint (`CLAUDE.md` §2, "Constraint
Compliance"): *"Strictly adhere to classical machine learning and signal processing methods
(no deep learning/CNNs/ViTs in core methodology)."* No exception for an auxiliary
translation/fusion component was found documented anywhere in the repository, so GENOT-Q
was set aside rather than the constraint being silently reinterpreted or weakened.

This history is preserved intentionally, per explicit instruction, so that the reasoning
behind rejecting GENOT-Q remains visible rather than appearing as if a neural approach was
never considered.

## 1. Why unpaired translation is needed at all

Fundus (97 usable patients) and the primary HMC-QU Echo cohort (130 patients) share **zero**
exact patient-ID overlap. There is therefore no patient-level correspondence to learn a
direct supervised Fundus→Echo mapping from. The only paired data (AIIMS, 17 patients) is
reserved exclusively for final held-out evaluation and must never enter fitting or
hyperparameter selection for any component described below.

## 2. Approved replacement methodology (classical, non-neural)

The multimodal translation is a **class-conditional Gromov-Wasserstein (GW) distribution
match**, followed by a **classical linear-regression out-of-sample extension**. These are
two mathematically and conceptually distinct stages and must never be conflated in writing
or in code comments:

1. **GW distribution matching** establishes a distribution-level structural correspondence
   between the Fundus training distribution and the Echo target distribution, separately for
   the Normal and Abnormal classes. GW does **not** itself produce a usable per-patient
   feature vector, and it does **not** directly predict an Echo vector for any patient.
2. **Barycentric pseudo-target construction** converts each GW coupling into one 62-D
   pseudo-target per *training* Fundus patient — this is the only place a "GW-derived Echo
   vector" legitimately exists, and it exists only for patients whose coupling row was part
   of the original GW solve (i.e., training patients, never validation/test patients).
3. **Classical Ridge out-of-sample regression** is the mechanism that generalizes step 2's
   result to a genuinely new (validation/test) Fundus patient. The regression is a separate,
   ordinary classical ML component — it is explicitly **not** an OT operation, and must never
   be described as "GW predicting the Echo vector directly."

```
Fundus distribution (per class)
        ↓
class-conditional entropic Gromov-Wasserstein  (Section 3)
        ↓
GW coupling  P_Normal , P_Abnormal
        ↓
barycentric pseudo-targets (training patients only)  (Section 4)
        ↓
classical multi-output Ridge regression  (Section 5)
        ↓
estimated 62-D Echo vector for ANY Fundus patient, seen or unseen
        ↓
feature-level fusion  (see docs/07_feature_fusion.md — not yet defined)
        ↓
ANOVA feature selection → classical classifier
```

## 3. Class-conditional GW: source and target costs

For each outer Fundus CV fold `f`, and separately for each class `c ∈ {Normal, Abnormal}`:

- **Fundus source cost** (frozen, Decision 018/020):

  ```
  C_X(i, i') = (1/12) * Σ_{v,b} W1(H_{i,v,b}, H_{i',v,b})
  ```

  computed over the 12 frozen Baseline view-band terms (OD, OS, DG, SG × Low, Mid, High),
  reusing the existing, unmodified `ors_emd.py` pairwise Wasserstein-1 machinery. Reference-
  free, symmetric, [0,1]-bounded, deterministic, fold-independent.

- **Echo target cost** (frozen, Decision 019):

  ```
  C_Y(j, j') = (1/62) * Σ_{k=1}^{62} HIM_k(y_j, y_j')
  ```

  the arithmetic mean of all 62 patient-vs-patient channel-level graph HIM distances (31 A4C
  + 31 A2C), computed directly between two patients' own HVGs (no healthy representative
  involved). Reference-free, symmetric, [0,1]-bounded, deterministic, fold-independent.

- **No cross-domain feature cost** `C_XY(x,y)` is defined or required — this is the specific
  mathematical property of the Gromov-Wasserstein (as opposed to linear Wasserstein OT)
  formulation that makes it applicable to the Fundus (ℝ¹²) and Echo (ℝ⁶²) incomparable
  spaces without inventing a shared coordinate system.

- The entropic GW coupling `P_c ∈ ℝ^{n_c × m_c}` is solved using `C_X`, `C_Y` restricted to
  class `c`'s Fundus training patients (`D_train_c^f`) and the fixed Echo target cohort for
  class `c` (see Section 6).

- **Fold-scoping**: GW is refit independently inside every one of the 25 outer Fundus CV
  folds, using only that fold's own `D_train_c^f`. No validation Fundus patient's data
  contributes to any `P_c`. This mirrors the existing project-wide rule already enforced for
  the Fundus scaler/ANOVA/PCA/SMOTE and the Echo/Fundus healthy references.

## 4. Barycentric pseudo-targets

For every Fundus training patient `i` that was part of class `c`'s GW solve:

```
ỹ_i = (Σ_j P_c,ij · y_j) / (Σ_j P_c,ij)
```

where `y_j` ranges over class `c`'s fixed 62-D Echo target vectors (A4C 31-D || A2C 31-D
ordering, unchanged). This produces exactly one 62-D pseudo-target per training Fundus
patient per class. **Pseudo-targets exist only for training patients — a validation/test
Fundus patient never receives a pseudo-target directly; it receives an estimate only via the
regression stage below.**

## 5. Classical out-of-sample extension: Ridge regression

**Regression objective** (standard multi-output Ridge; intercept `b` is not penalized):

```
min_{W,b}  ||Y - XW - b||²_F  +  λ ||W||²_F
```

- **Input**: the same 12-D Baseline Fundus representation used for `C_X` (not Hybrid or
  RGB — using a different representation for the regression than for `C_X` would sever the
  connection between what GW analyzed and what the regression generalizes).
- **Output**: the class's 62-D barycentric pseudo-targets from Section 4.
- **Why Ridge, not OLS**: the Abnormal class has only ≈15 Fundus training patients per fold
  against a 12-D input — this is close to the `n≈d` boundary and produces poorly conditioned
  OLS estimates. **The fact that the output dimension (62) exceeds the sample count (≈15) is
  NOT itself the mathematical cause of instability** — a multi-output regression with shared
  design matrix `X` is equivalent to 62 independent single-output regressions each solving
  the same `X^T X` system; only the `n` vs. `d=12` relationship affects conditioning. Ridge
  regularizes exactly that conditioning problem.
- **Standardization**: a dedicated `StandardScaler` is fit on the 12-D inputs, and a separate
  `StandardScaler` is fit on the 62-D pseudo-targets, both scoped to *this fold × this
  class's* training data only, and both distinct from any downstream classifier's own
  scaler. Ridge is fit and evaluated in standardized space; predictions are inverse-
  transformed back to the original Echo feature scale before leaving this stage.
- **λ selection**: exact leave-one-out cross-validation (not generalized cross-validation —
  the two terms are not used interchangeably in this methodology), performed entirely within
  the fold's own class-specific training data, over the fixed predeclared grid
  `{0, 1e-3, 1e-2, 1e-1, 1e0, 1e1, 1e2, 1e3, 1e4}` (identical grid for both classes; λ itself
  selected independently per class per fold). Selection criterion: mean squared error across
  the 62 standardized target dimensions, averaged over all left-out training samples. Ties
  broken by preferring the smaller λ. Validation-fold performance, T_test, AIIMS, and
  downstream classifier performance must never be used for this selection.
- **No PCA, PLS, or Elastic Net** is introduced at this stage — Ridge alone is the minimal,
  statistically defensible modification to the originally-proposed OLS regression.

## 6. Inference for a new Fundus patient

For any Fundus patient `x*` (validation or test), **both** class-specific mappings are
computed, and the true class label of `x*` is **never** used to choose between them:

```
x* → Normal X-scaler → Normal Ridge → Normal Y inverse-scaler → ŷ_Normal(x*) ∈ ℝ^62
x* → Abnormal X-scaler → Abnormal Ridge → Abnormal Y inverse-scaler → ŷ_Abnormal(x*) ∈ ℝ^62
```

Both 62-D estimates are retained and passed downstream; the class decision is deferred
entirely to the (not yet defined — see `docs/07_feature_fusion.md`) fusion/classification
stage, which is where a label prediction is an appropriate output.

## 7. Decision 016 — Echo OT Roster Construction Methodology

STATUS: APPROVED methodology (the construction *rules* below are frozen; the actual patient
IDs have not yet been generated — see the note at the end of this section).

### 7.1 Primary Echo population

The frozen primary Echo cohort contains 130 patients (50 Normal, 80 Abnormal). The eligible
population excludes, by construction of the existing primary-cohort filter, the 2 A4C-only
patients and the 30 TAU A2C-only extensions. AIIMS is a separate dataset and is completely
outside this roster. No patient is excluded from this 130-patient eligible pool because of
`VIEW_LABEL_DISAGREE`, `A4C_NO_MASK`, or other QC flags, unless a separate future decision
explicitly changes this.

### 7.2 T_test (constructed first)

`T_test` = 26 patients (10 Normal, 16 Abnormal), drawn from the eligible 130-patient pool.
`T_test` is reserved exclusively for independent evaluation of the Fundus→Echo translation
methodology. `T_test` MUST NOT be used for: GW coupling; the `C_X`/`C_Y` inputs feeding GW
fitting; barycentric pseudo-target generation; Ridge fitting; Ridge λ selection; fusion
fitting; ANOVA selection; classifier fitting; or any training-side hyperparameter selection.
`T_test` remains completely unseen during the entire fitting pipeline.

### 7.3 T_GENOT (the remainder)

```
T_GENOT = eligible primary Echo cohort − T_test
```

`T_GENOT` = 104 patients (40 Normal, 64 Abnormal) — the fixed Echo target population for
class-conditional GW: the Normal GW problem matches the Fundus Normal training distribution
against `T_GENOT`'s 40 Normal patients; the Abnormal GW problem matches the Fundus Abnormal
training distribution against `T_GENOT`'s 64 Abnormal patients. `T_GENOT` is fixed once and
reused across all 25 Fundus outer folds — it is never regenerated per Fundus fold.

### 7.4 R (frozen definition)

```
R = T_GENOT Normal
```

`|R| = 40`. **R is not an independently sampled third Echo cohort — it is the Normal portion
of `T_GENOT`.** The two variables name conceptually different *roles* even though they
currently denote the same 40 patients:

- **`T_GENOT`'s role**: the fixed Echo target population for class-conditional GW (Section 3
  of this document).
- **`R`'s role**: the Normal candidate/reference population associated with constructing the
  fixed 62-D Echo coordinate system, via the existing, unmodified healthy-reference selection
  algorithm (`healthy_reference.py`).

`R` (the *candidate pool*, 40 patients) must also not be confused with the much smaller set
of *selected healthy representatives* (up to 62 individual graphs, one per channel) that the
existing healthy-reference algorithm chooses from within `R`. `R` supplies candidates; the
existing algorithm — unmodified by this decision — performs the actual selection.

*(This corrects an earlier, inconsistent draft of this section, which described R as
"unrelated to GW/regression fitting itself." That wording is retracted: R and T_GENOT's
Normal subset are the same 40 patients, per this decision.)*

### 7.5 Duplicate-group constraint

Known cross-patient duplicate groups in the 130-patient primary cohort: `DUP03` =
{ES000072, ES000196} (Normal); `DUP02` = {ES000080, ES000178} (Abnormal). Each is treated as
one atomic sampling unit. For every duplicate group `G`: `G ⊂ T_test` **or** `G ⊂ T_GENOT`,
never split (`G ∩ T_test ≠ ∅ AND G ∩ T_GENOT ≠ ∅` is prohibited). No duplicate patient is
merged, deleted, relabeled, or otherwise modified.

### 7.6 Deterministic sampling order (specification; not yet executed)

Before any seeded operation: (1) partition the eligible 130 patients by class; (2) construct
atomic sampling units (duplicate groups collapse to one unit each); (3) sort atomic units
deterministically by **lexicographic `patient_id` order**, using a duplicate group's
lexicographically smallest member ID as the group's sort key. This ordering is fixed *before*
seeding, since a seeded random operation's output depends on candidate order, not the seed
value alone.

### 7.7 Random seed and sampling algorithm

`seed = 42`, applied to the already deterministically ordered atomic-unit lists. For each
class independently (Normal target 10, Abnormal target 16, for `T_test`): traverse the
seeded atomic-unit order; for each next atomic unit, select the entire unit if doing so does
not exceed the remaining target count, otherwise skip that unit and continue to the next one
in order; continue until the exact class target is reached. A duplicate group is always
selected or skipped as one whole unit, never split to hit a target count. When roster
generation is implemented, the exact sampling function/library used must be recorded
alongside the seed for full reproducibility — `seed=42` alone is not a complete
specification without this algorithm and the ordering in 7.6.

### 7.8 Construction order (frozen)

1. Start from the 130-patient eligible primary cohort.
2. Construct class-specific atomic sampling units (7.5).
3. Deterministically order the units (7.6).
4. Apply `seed=42` (7.7).
5. Construct `T_test` first: 10 Normal, 16 Abnormal.
6. Define `T_GENOT` as the complete remaining eligible cohort (40 Normal, 64 Abnormal).
7. Define `R = T_GENOT` Normal (7.4).

### 7.9 Fixed across the 25 Fundus outer folds

The Echo roster (`T_test`, `T_GENOT`, `R`) is selected **once** and is not regenerated per
Fundus fold. For every outer fold `f`: `D_train^f` (Fundus-side, fold-specific) + the fixed
`T_GENOT` (Echo-side, fold-independent) → class-conditional GW → barycentric pseudo-targets
→ Ridge, while `D_val^f` remains completely excluded until the fold's fitted mappings are
frozen. `T_test` remains outside the entire fitting process, for every fold.

### 7.10 Reproducibility requirement

A roster is not claimed reproducible merely because `seed=42` is quoted. The future
roster-generation implementation must record: eligible patient ordering; duplicate-group
construction; atomic-unit ordering (7.6); the random seed; the exact sampling
function/library; the overshoot-skip rule (7.7); final class counts; and final duplicate-
group validation. Reproducibility is only actually demonstrated once the IDs have been
generated and independently regenerated from the same recorded procedure and found identical.

### 7.11 AIIMS

AIIMS (17 paired patients) is reserved exclusively for final held-out Estimated-vs-Real
evaluation and is entirely outside this roster — not part of the 130-patient eligible pool,
not part of `T_test`, `T_GENOT`, or `R`.

**Note on implementation status:** this section freezes the construction *rules*. The actual
patient-ID rosters have not yet been generated — doing so is a separate, later step that must
follow exactly the procedure specified in 7.6–7.8.

## 8. Leakage boundary — summary

For each outer fold, the following are derived **only** from that fold's Fundus training
patients plus the fixed Echo target cohorts, and are frozen before any validation patient is
touched:

- the class-conditional GW couplings `P_Normal`, `P_Abnormal`;
- the barycentric pseudo-targets;
- the Fundus-input and Echo-target scalers (fit separately per fold × class);
- the selected λ per class;
- the final Ridge coefficients `(W, b)` per class.

Validation Fundus patients are used only *after* all of the above are frozen, and only to
produce `ŷ_Normal(x*)` / `ŷ_Abnormal(x*)`. Validation labels, validation Echo vectors,
`T_test`, and AIIMS never influence any fitted quantity above.

## 9. What is still open (not resolved by this document)

- The exact downstream feature-fusion mechanism combining `ŷ_Normal(x*)`, `ŷ_Abnormal(x*)`,
  and the Fundus features themselves (see `docs/07_feature_fusion.md`).
- The multimodal classifier's target label and training protocol.
- The actual patient rosters for `R` / `T_GENOT` / `T_test` (Decision 016, Section 7 above,
  now fully specifies the construction rules and algorithm; the actual patient IDs
  themselves have not yet been generated).
- Baseline-comparison protocol (Fundus-only vs. fused performance).
- The AIIMS Estimated-vs-Real evaluation metric.

## 10. References

See `docs/12_references.md` for the literature consulted in reaching this decision,
including the GENOT paper (Klein et al.), the GW-LR/FGW-LR classical baseline described
within it, and the additional Gromov-Wasserstein out-of-sample literature checked and found
inapplicable to this project's cost structure (Sebbouh, Cuturi & Peyré, 2024; Perrot,
Courty, Flamary & Habrard, 2016).
