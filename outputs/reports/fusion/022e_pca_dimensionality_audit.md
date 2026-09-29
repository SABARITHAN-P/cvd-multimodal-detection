# Decision 022E — 25-Fold PCA Dimensionality Diagnostic Audit

Observational audit only. No methodology was changed. Raw per-fold data: `022e_pca_dimensionality_audit_raw.json`.

## 1. PCA components per fold

| repeat | fold | n_train | n_val | ANOVA k | PCA components | Cumulative EV at selected k | GW Normal conv. | GW Abnormal conv. | λ_Normal | λ_Abnormal |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 77 | 20 | 68 | 1 | 0.9864 | True | True | 0.0 | 10.0 |
| 0 | 1 | 77 | 20 | 68 | 1 | 0.9728 | True | True | 0.0 | 10.0 |
| 0 | 2 | 78 | 19 | 68 | 1 | 0.9688 | True | True | 0.0 | 10.0 |
| 0 | 3 | 78 | 19 | 68 | 2 | 0.9752 | True | True | 0.0 | 0.001 |
| 0 | 4 | 78 | 19 | 68 | 1 | 0.9560 | True | True | 0.0 | 10.0 |
| 1 | 0 | 77 | 20 | 68 | 1 | 0.9780 | True | True | 0.0 | 10.0 |
| 1 | 1 | 77 | 20 | 68 | 1 | 0.9646 | True | True | 0.0 | 10.0 |
| 1 | 2 | 78 | 19 | 68 | 1 | 0.9699 | True | True | 0.0 | 10.0 |
| 1 | 3 | 78 | 19 | 68 | 1 | 0.9688 | True | True | 0.0 | 10.0 |
| 1 | 4 | 78 | 19 | 68 | 1 | 0.9675 | True | True | 0.0 | 10.0 |
| 2 | 0 | 77 | 20 | 68 | 1 | 0.9772 | True | True | 0.0 | 100.0 |
| 2 | 1 | 77 | 20 | 68 | 1 | 0.9759 | True | True | 0.0 | 10.0 |
| 2 | 2 | 78 | 19 | 68 | 1 | 0.9653 | True | True | 0.0 | 10.0 |
| 2 | 3 | 78 | 19 | 68 | 1 | 0.9617 | True | True | 0.0 | 10.0 |
| 2 | 4 | 78 | 19 | 68 | 1 | 0.9711 | True | True | 0.001 | 10.0 |
| 3 | 0 | 77 | 20 | 68 | 1 | 0.9817 | True | True | 0.0 | 10.0 |
| 3 | 1 | 77 | 20 | 68 | 2 | 0.9745 | True | True | 0.0 | 10.0 |
| 3 | 2 | 78 | 19 | 68 | 1 | 0.9884 | True | True | 0.0 | 10.0 |
| 3 | 3 | 78 | 19 | 68 | 2 | 0.9734 | True | True | 0.0 | 10.0 |
| 3 | 4 | 78 | 19 | 68 | 1 | 0.9704 | True | True | 0.001 | 100.0 |
| 4 | 0 | 77 | 20 | 68 | 1 | 0.9600 | True | True | 0.0 | 1.0 |
| 4 | 1 | 77 | 20 | 68 | 2 | 0.9704 | True | True | 0.0 | 10.0 |
| 4 | 2 | 78 | 19 | 68 | 2 | 0.9924 | True | True | 0.0 | 0.01 |
| 4 | 3 | 78 | 19 | 68 | 1 | 0.9690 | True | True | 0.0 | 100.0 |
| 4 | 4 | 78 | 19 | 68 | 1 | 0.9602 | True | True | 0.0 | 1.0 |

## 2. Frequency distribution of PCA component counts

| Components | Fold count |
|---|---|
| 1 | 20 |
| 2 | 5 |

## 3. Summary statistics (PCA component count)

- Mean: 1.20
- Median: 1
- Min: 1
- Max: 2

## 4. Per-fold cumulative explained variance at the selected component count

Range across all 25 folds: **0.9560 – 0.9924** (all comfortably at or just above the frozen 0.95 threshold; see the per-fold table above for exact values).

## 5. Count of folds where PCA = 1

**20 of 25 folds** (80%).

## 6. Whether any fold has PCA > 1

**Yes** — 5 of 25 folds (20%) retained 2 components (repeat 0/fold 3, repeat 3/fold 1, repeat 3/fold 3, repeat 4/fold 1, repeat 4/fold 2). No fold retained 3 or more components.

## 7. Whether ANOVA always selects exactly 68

**Yes, in all 25 folds** — `anova_selected_count == 68` for every fold, exactly matching the frozen k=68 (Decision 022C).

## 8. GW/Ridge reproducibility checks

- GW convergence (strict, independently-verified check): **True for both Normal and Abnormal in all 25 folds** (25/25 each), with row marginal errors uniformly at machine precision (~1e-17 to ~1e-16, far below the 1e-6 tolerance).
- Selected Ridge λ_Normal: 0.0 in 22/25 folds, 0.001 in 3/25 folds.
- Selected Ridge λ_Abnormal: varied across the frozen grid — 10.0 (18/25 folds), 100.0 (3/25), 1.0 (2/25), 0.01 (1/25), 0.001 (1/25). Distribution reflects the small (~15-16 patient) Abnormal training cohort's sensitivity to the exact fold composition, as expected from the methodology's own stated rationale for needing Ridge regularization at that sample size.

## 9. Leakage failures

**None.** All four leakage checks (`no_val_patient_in_normal_train_ids`, `no_val_patient_in_abnormal_train_ids`, `no_t_test_in_genot`, `both_estimates_generated_for_every_val_patient`) were `True` in all 25 folds.

## Interpretation (descriptive only, no methodology recommendation)

Across 25 outer folds, PCA (applied to the 68 ANOVA-selected features of the 136D fused representation, under the predefined 0.95 explained-variance threshold) retained **1 component in 20 folds and 2 components in 5 folds** — i.e., **1–2 components across all 25 folds**, with the large majority (80%) landing at exactly 1. This is reported as an observed property of this fused representation on this real Fundus/Echo data; the PCA configuration itself was not altered, tuned, or reconsidered in response to this finding, per the task's explicit scope.

**022E STATUS: PASS**
