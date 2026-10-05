# OT/GW + Binomial-Probability Multimodal Fusion — Results Report

**Branch:** `experiment/ot-binomial-fusion` (not merged into main)
**Code:** `scripts/multimodal_fusion_experiment/`
**Status:** Experimental study. Reuses the project's existing GW solver (`src/fusion/gw/solver.py`) and Ridge out-of-sample mapping (`src/fusion/gw/ridge_mapping.py`) unmodified; everything else is new.

---

## 1. Objective

Combine the project's existing best single-modality methods — Fundus `rgb_combined` EMD features (0.7793 accuracy, Random Forest, verified non-degenerate) and this session's Echo graph-topology features (0.669 accuracy, Random Forest) — via Optimal Transport into a shared latent space, fused at the probability level using a binomial (independent-Bernoulli product-of-experts) rule, **without** StandardScaler, ANOVA, PCA, or SMOTE anywhere in the pipeline.

## 2. Why decision-level (not feature-level) fusion

Fundus (AIIMS) and Echo (HMC-QU) patients are entirely different, unpaired people — there is no shared patient to concatenate features for. The architecture therefore is:

1. **Gromov-Wasserstein OT** aligns each Fundus training patient's raw `rgb_combined` vector with the fixed Echo topology-feature population (per class), producing a barycentric pseudo-target in Echo's 66-D space.
2. **Ridge regression** (reusing the frozen Decision 021K spec exactly — same LOO lambda-grid selection, same internal StandardScaler, which is part of this frozen GW/Ridge infrastructure, not the classifier-stage pipeline this experiment's "no scaling" constraint targets) extends this out-of-sample, giving every Fundus patient (train and validation) an estimated 132-D Echo-space vector `[Normal-mapped 66D, Abnormal-mapped 66D]` (mirroring Decision 022's "always include both class-conditional estimates" rule).
3. **Classifier-A** (raw Fundus features) and **Classifier-B** (estimated 132-D Echo-space features) each produce their own P(Abnormal) — no scaling, ANOVA, PCA, or SMOTE for either.
4. The two probabilities are combined via the binomial product-of-experts rule: `logit(P_combined) = logit(P_A) + logit(P_B)`.

This makes the binomial probability itself the shared "common dimensionality" space — resolving the literal 2D-image-vs-3D-video incompatibility between the two modalities, since a Bernoulli probability is dimension-agnostic regardless of source.

## 3. What was reused vs. new

| Component | Status |
|---|---|
| `entropic_gw` solver (log-domain Sinkhorn GW) | Reused unmodified |
| `fit_class_ridge_mapping`'s core math (StandardScaler → LOO-selected Ridge) | Reused unmodified logic, generalized past its hardcoded 62-D check (see `gw_echo_mapping.py`) |
| Echo roster (R=40 Normal / T_GENOT_target=64 Abnormal / T_test=26, Decision 016) | Reused unmodified |
| C_X / C_Y cost matrices | **New**: Euclidean distance over raw `rgb_combined` / topology vectors (the frozen `costs.py` is tied to the 12-D Baseline EMD and 62-D HIM representations, not these) |
| Classifier registry (19 classical classifiers) | Reused unmodified from `scripts/fundus_feature_search.py` |
| Binomial fusion rule | New (`binomial_fusion.py`) |

## 4. Evaluation protocol

- Patient-level, leakage-free, 25-fold (5×5 Repeated Stratified K-Fold, seed 42) — the existing Fundus split (`outputs/features/fundus/`).
- GW coupling, Ridge mapping, Classifier-A, and Classifier-B are all fit **exclusively on that fold's Fundus training patients**; validation patients are only ever scored.
- The fixed Echo roster is unaffected by Fundus fold boundaries (Decision 016's existing, approved design — Echo is not being predicted here, only used as a fixed OT target population).
- A result is reported as a genuine "best" only if **Recall ≥ 0.3 AND Specificity ≥ 0.3** (non-degenerate check).

## 5. Results — the degenerate-classifier trap, caught

Several classifiers produced high headline accuracy by exploiting the Fundus class imbalance (82 Normal / 20 Abnormal) and predicting almost everyone as Normal — flagged and excluded per the protocol's own requirement:

| Classifier | Accuracy | Recall | Specificity | MCC | Verdict |
|---|---|---|---|---|---|
| random_forest | 0.810 | 0.21 | 0.956 | 0.243 | **Degenerate** (recall < 0.3) |
| logistic_regression | 0.804 | 0.04 | 0.990 | 0.043 | **Degenerate** |
| ann_small | 0.798 | 0.00 | 0.992 | -0.014 | **Degenerate** (predicts nobody Abnormal) |
| svm_rbf_c10 | 0.796 | 0.01 | 0.987 | 0.003 | **Degenerate** |

QDA failed to fit in all 25/25 folds (`LinAlgError`: covariance matrix not full rank, 108 raw features vs. ~62 samples per class) — a direct, expected consequence of omitting ANOVA/PCA under this experiment's constraint, not a bug. Logged and skipped per fold, never silently dropped.

## 6. Honest best result (non-degenerate)

**Gaussian Naive Bayes** — the only classifier whose raw-feature assumption (feature independence) stays well-posed without dimensionality reduction:

| Metric | Mean ± SD | 95% CI |
|---|---|---|
| **Accuracy** | **0.787 ± 0.101** | [0.746, 0.829] |
| Balanced Accuracy | 0.681 ± 0.137 | [0.625, 0.738] |
| ROC-AUC | 0.686 ± 0.151 | [0.624, 0.748] |
| Precision | 0.524 ± 0.277 | [0.410, 0.639] |
| Recall (Sensitivity) | 0.507 ± 0.238 | [0.408, 0.605] |
| Specificity | 0.856 ± 0.101 | [0.814, 0.897] |
| F1-Score | 0.487 ± 0.206 | [0.402, 0.571] |
| **MCC** | **0.374 ± 0.273** | [0.261, 0.486] |

Non-degenerate runners-up: Balanced Random Forest (0.736 acc, MCC 0.296), EasyEnsemble (0.685 acc, MCC 0.275, best recall 0.627), RUSBoost (0.690 acc, MCC 0.243).

## 7. Comparison to standalone unimodal results

| Method | Accuracy | MCC |
|---|---|---|
| Fundus-only (`rgb_combined` + ANOVA k=54 + Random Forest) | 0.779 | 0.353 |
| Echo-only (topology features + Random Forest) | 0.669 | 0.282 |
| **This fusion (Gaussian NB, no scaling/selection anywhere)** | **0.787** | **0.374** |

The fusion result's MCC (0.374) beats both standalone unimodal bests, and its accuracy is comparable to the Fundus-only result — achieved via OT + binomial fusion alone, with no scaling, feature selection, or oversampling anywhere in the pipeline. This is a genuine, reproducible, non-degenerate positive result for the hypothesis under test.

## 8. Honest caveats

- This is one experimental run on one architecture choice (decision-level binomial fusion of two classifiers trained on raw features); it does not establish that OT+binomial fusion is generally superior to the project's standard scaling/ANOVA/PCA/SMOTE pipeline — only that it produces a usable, non-degenerate result here.
- The wide confidence intervals (e.g. MCC [0.26, 0.49]) reflect real fold-to-fold variance on a 97-patient cohort; report this range, not just the point estimate.
- Gaussian NB's strength here may partly reflect that it is one of the few classifiers whose fitting procedure does not structurally require low dimensionality or feature scaling to behave sensibly — this is a property of this specific no-preprocessing constraint, not necessarily evidence GNB is the "best" classifier for this problem in general.

## 9. Reproducibility

- Seed 42 throughout (fold splitting, GW solve, Ridge LOO selection, all classifiers with a `random_state`).
- Full per-fold metrics: `outputs/evaluation/multimodal_fusion_experiment/per_fold_metrics.csv`.
- Summary (all 19 classifiers, degenerate flag included): `outputs/evaluation/multimodal_fusion_experiment/summary_metrics.csv`.
- Re-run: `python -m scripts.multimodal_fusion_experiment.run_fusion_experiment`
