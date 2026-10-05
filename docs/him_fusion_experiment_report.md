# HIM-Distance Echo + Fundus OT/Binomial Fusion — Results Report

**Branch:** `experiment/ot-binomial-fusion`
**Code:** `scripts/him_fusion_experiment/` — kept **completely independent** from `scripts/multimodal_fusion_experiment/` (the topology-feature fusion experiment); no imports between the two packages, per explicit instruction.
**Status:** Experimental study. Reuses the project's frozen GW/Ridge infrastructure (`src/fusion/gw/`) more completely than the topology-feature version did, since this representation is exactly what that infrastructure was originally built for.

---

## 1. Objective

Same architecture as the topology-feature fusion experiment (`docs/ot_binomial_fusion_experiment_report.md`), but swapping the Echo side for the project's **frozen 62-D HIM-distance-to-healthy-reference representation** (Decision 009/019/021) instead of this session's experimental graph-topology features, and the Fundus side for the **frozen 12-D Baseline representation** (Decision 008/018) instead of `rgb_combined`.

## 2. What was reused vs. new

| Component | Status |
|---|---|
| `entropic_gw` solver | Reused unmodified |
| `compute_echo_cost_matrix`, `compute_echo_patient_graphs` (C_Y) | Reused unmodified |
| `compute_barycentric_pseudo_targets` (62-D) | Reused unmodified — no generalization needed this time, exact dimensional match |
| `fit_class_ridge_mapping` (62-D) | Reused unmodified — same, exact match |
| Echo OT roster (R=40 / T_GENOT_target=64 / T_test=26, Decision 016) | Reused unmodified |
| Fixed-reference Echo target-vector build | **New** (`echo_target_build.py`) — this had never been implemented anywhere in the repo; `class_conditional.py`'s own docstring noted the "fold-orchestration driver" that would produce it didn't exist yet |
| C_X (Fundus cost) | **New fast path** (`fast_fundus_cost.py`) — see §3 |
| Binomial fusion rule, classifier registry | Self-contained copies (not imported from the other experiment package) |

## 3. Performance fix: two caching layers were needed

The frozen `compute_fundus_cost_matrix` recomputes every patient's FFT histograms from raw images on **every call** — fine for a one-off, but it made one fold take **19 minutes** (two class-conditional GW solves per fold). Fixed by reading `scripts/fundus_feature_search.py`'s already-cached histograms instead (`fast_fundus_cost.py`), same cost definition, ~instant.

Second, independently: **`compute_echo_cost_matrix` (C_Y) doesn't depend on the Fundus fold at all** — it's the same fixed 40×40 / 64×64 matrix every time (the Echo roster never changes), but the per-fold driver was recomputing it from scratch each call anyway (159 seconds for the 40-patient class alone, measured). Added a process-lifetime cache keyed by patient-id-set. Combined effect: **~19 min/fold → ~9.6 min for fold 1 only (cache-building), then ~2 seconds per fold thereafter.** Full 25-fold × 19-classifier sweep: ~14 minutes total (vs. an estimated 8 hours uncached).

## 4. One-time Echo target build

Building the fixed healthy reference (from the 40 R patients) and each of 104 T_GENOT patients' 62-D vector + raw graphs required decoding ~208 videos through the frozen first-order+GLCM pipeline — a genuine ~20-minute one-time cost, cached to disk (`outputs/cache/him_fusion_experiment/`) and reused on every subsequent run.

## 5. Results — again, several high-accuracy classifiers are degenerate

| Classifier | Accuracy | Recall | Specificity | MCC | Verdict |
|---|---|---|---|---|---|
| ann_medium / ann_small / logistic_regression | 0.804 | **0.000** | 1.000 | 0.000 | **Degenerate** — predicts nobody Abnormal |
| svm_linear_c1 | 0.800 | 0.000 | 0.995 | -0.007 | **Degenerate** |
| adaboost | 0.800 | 0.113 | 0.966 | 0.119 | **Degenerate** |
| random_forest | 0.790 | 0.100 | 0.956 | 0.079 | **Degenerate** |

QDA fails to fit in all 25/25 folds (124 raw features vs. ~62 samples/class — same structural issue as the topology-feature experiment, expected and logged, not a bug). RUSBoost failed in 4/25 folds with a legitimate, self-reported sklearn/imblearn error (`"BaseClassifier in AdaBoostClassifier ensemble is worse than random"` — an occasional consequence of boosting on raw, unscaled, randomly-undersampled folds under this experiment's no-preprocessing constraint), logged and skipped per fold, not hidden.

## 6. Honest best result (non-degenerate)

**Gaussian Naive Bayes** — the same classifier that won the topology-feature fusion experiment too:

| Metric | Mean ± SD | 95% CI |
|---|---|---|
| **Accuracy** | **0.744 ± 0.101** | [0.702, 0.785] |
| Balanced Accuracy | 0.619 ± 0.146 | [0.559, 0.679] |
| ROC-AUC | 0.648 ± 0.184 | [0.572, 0.724] |
| Precision | 0.373 ± 0.269 | [0.263, 0.484] |
| Recall (Sensitivity) | 0.413 ± 0.281 | [0.297, 0.529] |
| Specificity | 0.825 ± 0.112 | [0.779, 0.871] |
| F1-Score | 0.372 ± 0.234 | [0.275, 0.468] |
| **MCC** | **0.234 ± 0.286** | [0.116, 0.352] |

Non-degenerate runners-up: Decision Tree depth-5 (0.746 acc — marginally higher accuracy than GNB, but weaker MCC 0.205 and ROC-AUC 0.540), Balanced Random Forest (0.668 acc, MCC 0.066), RUSBoost (0.661 acc, MCC 0.035), EasyEnsemble (0.532 acc, near-random MCC 0.009).

## 7. Comparison across both fusion experiments and the standalone baselines

| Method | Accuracy | MCC |
|---|---|---|
| Fundus-only (12-D Baseline + ANOVA + Random Forest, frozen) | ~0.81* | — |
| Echo-only (frozen 62-D HIM + Random Forest) | 0.538 | 0.040 |
| **This fusion (HIM Echo + 12-D Fundus, Gaussian NB)** | **0.744** | **0.234** |
| Topology-feature fusion (Gaussian NB, `docs/ot_binomial_fusion_experiment_report.md`) | 0.787 | 0.374 |

*The frozen Fundus-only baseline's exact accuracy under the ANOVA/PCA/SMOTE pipeline wasn't re-verified in this report; the `rgb_combined` search result (0.779) is the better-documented comparison point. Both fusion variants clear the frozen Echo-only baseline (0.538 acc, MCC 0.040) by a wide margin on MCC.

**The topology-feature fusion experiment's result is stronger on every metric than this HIM-based one.** This is a meaningful, honestly-reported finding: using richer, better-performing single-modality features (topology: 0.669 Echo-only accuracy) as fusion inputs produced a better fusion result than using the frozen HIM representation (0.538 Echo-only accuracy) — the fusion result did not "rescue" the weaker representation up to the stronger one's level, it tracked it.

## 8. Reproducibility

- Seed 42 throughout.
- Echo target cache: `outputs/cache/him_fusion_experiment/` (vectors + graphs, built once).
- Full per-fold metrics: `outputs/evaluation/him_fusion_experiment/per_fold_metrics.csv`.
- Summary: `outputs/evaluation/him_fusion_experiment/summary_metrics.csv`.
- Re-run: `python -m scripts.him_fusion_experiment.run_him_fusion_experiment`
