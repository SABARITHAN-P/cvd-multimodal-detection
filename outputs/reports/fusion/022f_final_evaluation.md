# Decision 022F — Final 25-Fold Multimodal Fusion Evaluation

Evaluation run of the frozen Fundus→Echo class-conditional GW + Ridge + 136D fusion
methodology (Decisions 021J, 021K, 022A, 022B, 022C). No methodology parameter was
changed. This report states numerical results factually; it does not rank classifiers,
claim clinical validity, or claim generalization beyond this dataset.

Raw data: `022f_final_evaluation_raw.json`, `022f_per_fold_metrics.csv`,
`022f_summary_metrics.csv`, `022f_predictions.csv`, `022f_fusion_audit.csv`.

## Configuration / provenance record

| Item | Value |
|---|---|
| Fundus cohort | 97 patients (78 Normal, 19 Abnormal) |
| Outer CV | RepeatedStratifiedKFold, n_splits=5, n_repeats=5, random_state=42 → 25 folds |
| Echo T_GENOT | Normal=40, Abnormal=64 (Decision 016 roster, fixed across all folds) |
| Echo T_test / AIIMS | Never used (see leakage audit) |
| GW | entropic, log-domain Sinkhorn, eps=0.01, sinkhorn_iters=2000, marginal_tol=1e-6 |
| Ridge λ grid | {0, 1e-3, 1e-2, 1e-1, 1, 1e1, 1e2, 1e3, 1e4}, exact LOO, training-only |
| Fusion | [Fundus 12D \| Ŷ_Normal 62D \| Ŷ_Abnormal 62D] = 136D |
| ANOVA | SelectKBest, k=68 (Decision 022C) |
| PCA | variance_threshold=0.95 |
| SMOTE | k_neighbors=5 (clamped to minority_count−1), random_state=42 |
| Classifiers | decision_tree, random_forest, svm (rbf), knn — existing frozen hyperparameters (`configs/evaluation/fusion_evaluation.yaml`) |
| Metrics | accuracy, precision, recall, specificity, f1_score, roc_auc, balanced_accuracy, mcc |

## Final mean ± standard deviation table (25 folds)

| Classifier | Accuracy | Precision | Recall | Specificity | F1 | ROC-AUC | Balanced Acc. | MCC |
|---|---|---|---|---|---|---|---|---|
| decision_tree | 0.631 ± 0.112 | 0.306 ± 0.190 | 0.547 ± 0.315 | 0.653 ± 0.175 | 0.352 ± 0.143 | 0.602 ± 0.138 | 0.600 ± 0.127 | 0.182 ± 0.215 |
| random_forest | 0.656 ± 0.112 | 0.315 ± 0.134 | 0.587 ± 0.299 | 0.673 ± 0.157 | 0.390 ± 0.155 | 0.601 ± 0.148 | 0.630 ± 0.134 | 0.224 ± 0.223 |
| svm | 0.693 ± 0.118 | 0.206 ± 0.176 | 0.263 ± 0.265 | 0.798 ± 0.172 | 0.212 ± 0.178 | 0.516 ± 0.195 | 0.531 ± 0.109 | 0.056 ± 0.195 |
| knn | 0.627 ± 0.088 | 0.256 ± 0.112 | 0.503 ± 0.264 | 0.657 ± 0.126 | 0.331 ± 0.144 | 0.569 ± 0.152 | 0.580 ± 0.116 | 0.132 ± 0.194 |

(mean ± sample standard deviation across the 25 outer folds; no ranking or "best" claim is made. Full per-fold values in `022f_per_fold_metrics.csv`.)

## Additional fusion audit (across 25 folds)

- **ANOVA selected count**: exactly 68 in **25/25 folds**.
- **PCA component distribution**: 1 component in **20/25 folds**, 2 components in **5/25 folds** (consistent with Decision 022E's dedicated audit).
- **GW convergence**: **25/25 folds** — both Normal and Abnormal couplings converged under the strict, independently-verified check.
- **Maximum GW marginal error observed across all 25 folds** (row or column, either class): **1.249e-16** — far below the 1e-6 tolerance.
- **SMOTE resampled training count**: 124 or 126 samples per fold (depending on the fold's exact Normal/Abnormal training split — 62 or 63 Normal training patients, doubled by SMOTE's default balancing).
- **Ridge λ_Normal**: 0.0 in 22/25 folds, 0.001 in 3/25.
- **Ridge λ_Abnormal**: 10.0 in 18/25 folds, 100.0 in 3/25, 1.0 in 2/25, 0.01 in 1/25, 0.001 in 1/25.
- Per-fold training/validation counts and Normal/Abnormal splits: see `022f_fusion_audit.csv`.

## Leakage audit

All of the following were checked in **every one of the 25 folds** and were **True in all 25/25**:

1. Fundus validation patients absent from GW training inputs (Normal and Abnormal) — verified via explicit train/val ID-set intersection = ∅.
2. Fundus validation patients absent from Ridge fitting — same ID sets used for GW and Ridge training.
3–6. ANOVA/PCA/SMOTE/classifier fitting occurs exclusively on `X_train_fused`/`y_train` inside the unmodified `run_fused_fold_classifier` adapter (Decision 022B/C), never on `X_val_fused`.
7. `T_test` never intersects `T_GENOT` (checked directly against the frozen roster in every fold — always ∅).
8. AIIMS is never referenced anywhere in the evaluation script.
9. Validation labels (`y_val`) are read only inside `compute_fold_metrics`, after prediction.
10. Both `ŷ_Normal` and `ŷ_Abnormal` generated for every validation patient in every fold (`X_val_fused.shape == (n_val, 136)` confirmed each fold).
11. No true-label-based selection — `fuse_patient_features` (Decision 022A) has no label parameter.
12. Duplicate-group constraint: covered by the frozen roster's own construction rule and its dedicated unit test (`test_frozen_roster_duplicate_groups_not_split`); the roster itself is unchanged and reused unmodified in every fold.
13. All preprocessing/model fitting (GW, pseudo-targets, Ridge, ANOVA, PCA, SMOTE, classifier) occurs freshly within each outer fold's own training data — no cross-fold caching of any fold-dependent quantity. (Only the fold-*independent* Echo-side quantities — T_GENOT target vectors/graphs/C_Y, fixed by Decision 016 §7.9 — were computed once and reused, which is mathematically identical to recomputing them per fold.)

**Leakage audit: PASS** (0 failures across 25 folds × up to 13 checks each).

## Reproducibility

The complete 25-fold GW/Ridge/ANOVA/PCA pipeline was run independently twice: once as Decision 022E's dedicated PCA audit, and again as this task's own run. Both runs used the identical frozen seed (42) and configuration. Cross-checked quantities — selected Ridge λ (Normal and Abnormal, per fold), ANOVA selected count, and PCA component count — were compared fold-by-fold between the two independent runs and found to match **exactly in all 25 folds** (`022E vs 022F cross-run reproducibility: True`, verified programmatically). GW marginal errors were also verified at machine precision in both runs (max 1.25e-16, consistent between runs).

**Reproducibility: PASS**

## Final status

- **Number of folds completed: 25/25**
- **Leakage audit: PASS**
- **Reproducibility: PASS**
- **Final evaluation status: PASS**

## Output files

- `outputs/reports/fusion/022f_final_evaluation.md` (this report)
- `outputs/reports/fusion/022f_final_evaluation_raw.json` (complete raw per-fold data)
- `outputs/reports/fusion/022f_per_fold_metrics.csv` (25 folds × 4 classifiers × 8 metrics)
- `outputs/reports/fusion/022f_summary_metrics.csv` (mean/std per classifier)
- `outputs/reports/fusion/022f_predictions.csv` (1,940 individual patient-level predictions: 4 classifiers × 485 total validation-slot patients across 5 repeats)
- `outputs/reports/fusion/022f_fusion_audit.csv` (per-fold GW/Ridge/ANOVA/PCA/SMOTE/leakage diagnostics)

Exact classifier list: `decision_tree, random_forest, svm, knn`. Exact metric list:
`accuracy, precision, recall, specificity, f1_score, roc_auc, balanced_accuracy, mcc`.

## Baseline comparison (numbers only, no ranking or winner statement)

Pre-existing frozen baseline results were found and are reported below, unaltered, for
side-by-side reference. **Fundus baseline** (`outputs/evaluation/fundus/summary_metrics.csv`)
uses the same 25-fold protocol (RepeatedStratifiedKFold, n_splits=5, n_repeats=5, seed=42)
and the same metric set as this fusion evaluation. **Echo baseline**
(`outputs/evaluation/echo/summary_metrics.csv`) uses a different protocol (5-fold, seed=42,
no repeats, per Decision 012) and is not fold-aligned with the Fundus/fusion runs — reported
for reference only, not a matched comparison. Neither baseline was regenerated or altered by
this task.

**Fundus-only baseline (25 folds, mean ± std):**

| Classifier | Accuracy | Precision | Recall | Specificity | F1 | ROC-AUC | Balanced Acc. | MCC |
|---|---|---|---|---|---|---|---|---|
| decision_tree | 0.530 ± 0.125 | 0.204 ± 0.100 | 0.490 ± 0.271 | 0.538 ± 0.189 | 0.279 ± 0.129 | 0.526 ± 0.153 | 0.514 ± 0.107 | 0.024 ± 0.182 |
| random_forest | 0.615 ± 0.096 | 0.213 ± 0.126 | 0.377 ± 0.245 | 0.672 ± 0.125 | 0.264 ± 0.153 | 0.532 ± 0.156 | 0.524 ± 0.114 | 0.039 ± 0.202 |
| svm | 0.618 ± 0.126 | 0.129 ± 0.130 | 0.230 ± 0.266 | 0.716 ± 0.173 | 0.157 ± 0.158 | 0.525 ± 0.160 | 0.473 ± 0.121 | −0.057 ± 0.204 |
| knn | 0.609 ± 0.093 | 0.244 ± 0.106 | 0.487 ± 0.240 | 0.639 ± 0.105 | 0.320 ± 0.142 | 0.569 ± 0.147 | 0.563 ± 0.126 | 0.101 ± 0.209 |

**Echo-only baseline (5 folds, mean ± std, different protocol — reference only):**

| Classifier | Accuracy | Precision | Recall | Specificity | F1 | ROC-AUC | Balanced Acc. | MCC |
|---|---|---|---|---|---|---|---|---|
| decision_tree | 0.531 ± 0.092 | 0.646 ± 0.107 | 0.550 ± 0.274 | 0.500 ± 0.255 | 0.558 ± 0.185 | 0.514 ± 0.090 | 0.525 ± 0.061 | 0.059 ± 0.135 |
| random_forest | 0.538 ± 0.112 | 0.628 ± 0.097 | 0.600 ± 0.144 | 0.440 ± 0.152 | 0.610 ± 0.116 | 0.526 ± 0.120 | 0.520 ± 0.111 | 0.040 ± 0.220 |
| svm | 0.492 ± 0.088 | 0.582 ± 0.068 | 0.575 ± 0.184 | 0.360 ± 0.182 | 0.569 ± 0.138 | 0.490 ± 0.115 | 0.468 ± 0.078 | −0.071 ± 0.168 |
| knn | 0.508 ± 0.088 | 0.599 ± 0.064 | 0.588 ± 0.130 | 0.380 ± 0.110 | 0.591 ± 0.094 | 0.511 ± 0.080 | 0.484 ± 0.082 | −0.032 ± 0.167 |

These three tables (fusion, Fundus-only, Echo-only) are reported side by side as raw
numbers only. No statistical test comparing them is pre-specified anywhere in this
repository, so no significance claim, ranking, or "best representation" conclusion is made
here.
