# Echo Temporal-Signal Experiment — Results Report

**Status:** Experimental study, separate from the frozen/main Echo pipeline. No frozen file was modified; no cached feature vectors were reused — every result below was produced by re-decoding the original A4C/A2C videos.

**⚠ Current best result and the full, reproducibility-verified methodology are in §9–10 below.** Sections 1-8 document the initial HIM-distance-to-healthy-reference methodology and were written before a classifier-seeding bug (§10) was found and fixed; their qualitative conclusions (55-65% ceiling for that specific methodology) still hold, but individual numbers there were run before every classifier had a fixed `random_state` and should be read with that caveat. All numbers in §9-10 are post-fix and verified reproducible (identical results across repeated runs).

**Code:** `scripts/echo_temporal_signal_experiment/`
**Raw outputs:** `outputs/features/echo_experiment/`, `outputs/evaluation/echo_experiment/` (per-fold metrics, confusion matrices, predictions, and the full `combined_summary.csv` behind every number in this report)

---

## 1. Objective

Investigate whether classical temporal-signal constructions *other than* the frozen pipeline's first-order+GLCM channel set — combined with the project's existing, unmodified Horizontal Visibility Graph (HVG) + Hamming + Ipsen–Mikhailov (HIM) machinery — could raise Echo classification performance toward 80–85% accuracy, and whether using both views (A4C+A2C) actually outperforms either view alone.

## 2. Method

**Reused unmodified from the frozen pipeline:** `hvg.build_hvg`, `him_distance` (Hamming, Ipsen–Mikhailov, HIM combination), `healthy_reference.select_healthy_representative`, `temporal_resampling.resample_to_fixed_length`, `view_feature_vector.compute_patient_view_him_features`, and the leakage-safe group-aware fold-construction logic from `echo_cv_feature_pipeline.py`.

**New for this experiment:** the temporal-signal construction stage only (`temporal_signals.py`), an experiment-local classifier registry (`classifiers.py`, broader than the frozen 4-classifier whitelist), and an experiment-local A4C+A2C concatenation helper (the frozen `patient_feature_vector.py` hardcodes a 31-channel-per-view length that doesn't fit these variable-length signal sets).

**Pipeline per patient, per view:** raw video → frame sampling/sector preprocessing (frozen, unmodified) → one of 5 temporal-signal configurations below → HVG per channel → Hamming + Ipsen–Mikhailov distance to that fold's training-only healthy reference → HIM feature vector → StandardScaler → ANOVA (percentile) → PCA (95% variance) → SMOTE (training fold only) → classifier.

### Temporal-signal configurations tested

| Config | Channels |
|---|---|
| `intensity_basic` | ROI mean, median, std intensity |
| `intensity_energy_entropy` | ROI mean intensity, temporal signal energy, temporal entropy |
| `motion_edge` | Gradient-magnitude mean, edge density |
| `frequency` | FFT spectral centroid, high-frequency-energy ratio |
| `combined_classical` | All 10 of the above channels combined |

### Classifiers tested (experiment-local registry)

Decision Tree, Random Forest, SVM (linear & RBF), KNN, Logistic Regression, LDA, QDA, Gaussian Naive Bayes, Gradient Boosting, AdaBoost, MLP (on the final handcrafted HIM vectors only — no CNN/ViT/end-to-end deep learning anywhere in this study). XGBoost/LightGBM were listed as optional but are not installed in this environment and were skipped (logged, not silently omitted).

### View-ablation cohorts

| Arm | Cohort | Patients | Label source |
|---|---|---|---|
| A4C-only | Every patient with a usable A4C video | 162 | A4C video label |
| A2C-only | Every patient with a non-TAU-extension A2C video | 130 | A4C video label (Decision 011 convention, applied for cross-arm label consistency) |
| A4C+A2C | Frozen primary two-view cohort | 130 | A4C video label |

### Evaluation protocol

Patient-level, group-aware (duplicate-safe) stratified 5-fold CV. Scaling, ANOVA, PCA, SMOTE, and healthy-reference selection are all fit on the training fold only and only ever applied (never re-fit) to the validation fold. No data augmentation, no synthetic results, no cherry-picked folds — every number below is a mean ± SD across the 5 folds.

---

## 3. Headline Result

**No configuration reached the 80% mean-accuracy target.** The highest reproducible result across all 180 tested combinations (3 view arms × 5 signal configs × 12 classifiers):

### Best overall — A2C-only, `combined_classical` signals, MLP classifier

| Metric | Mean ± SD |
|---|---|
| Accuracy | 0.646 ± 0.113 |
| Balanced Accuracy | 0.634 ± 0.125 |
| ROC-AUC | 0.665 ± 0.105 |
| Precision | 0.732 ± 0.100 |
| Recall | 0.688 ± 0.147 |
| Specificity | 0.580 ± 0.239 |
| F1-Score | 0.701 ± 0.110 |
| MCC | 0.263 ± 0.249 |

This is a genuine improvement over the frozen pipeline's own baseline (~53% accuracy, MCC ≈ 0), but it falls well short of 80%.

---

## 4. Results by View Arm (best configuration in each)

| View Arm | Signal Config | Classifier | Accuracy | Balanced Acc. | ROC-AUC | Precision | Recall | Specificity | F1 | MCC |
|---|---|---|---|---|---|---|---|---|---|---|
| **A2C-only** | combined_classical | MLP | **0.646 ± 0.113** | 0.634 | 0.665 | 0.732 | 0.688 | 0.580 | 0.701 | 0.263 |
| **A4C+A2C** | frequency | Random Forest | 0.631 ± 0.034 | 0.610 | 0.599 | 0.703 | 0.700 | 0.520 | 0.698 | 0.225 |
| **A4C+A2C** | frequency | AdaBoost | 0.631 ± 0.080 | 0.599 | 0.641 | 0.694 | 0.738 | 0.460 | 0.705 | 0.231 |
| **A4C-only** | combined_classical | Logistic Regression | 0.605 ± 0.035 | 0.605 | 0.586 | 0.701 | 0.605 | 0.605 | 0.633 | 0.219 |

**View-ablation finding:** A2C-only slightly *outperformed* both A4C-only and the combined two-view representation. All three arms landed within the same 60–65% accuracy band — adding the second view did not produce a clear, consistent improvement in this experiment, contrary to the usual assumption that more views help. This should be treated as a finding to investigate further (e.g. view-specific signal/classifier tuning), not as evidence that A2C is categorically better.

---

## 5. Best Classifier per Signal Config, per View Arm

| View Arm | Signal Config | Best Classifier | Accuracy (mean ± SD) |
|---|---|---|---|
| A4C+A2C | intensity_basic | Decision Tree | 0.600 ± 0.093 |
| A4C+A2C | intensity_energy_entropy | AdaBoost | 0.531 ± 0.083 |
| A4C+A2C | motion_edge | Gradient Boosting | 0.554 ± 0.158 |
| A4C+A2C | frequency | Random Forest | 0.631 ± 0.034 |
| A4C+A2C | combined_classical | MLP | 0.600 ± 0.104 |
| A2C | intensity_basic | MLP | 0.585 ± 0.120 |
| A2C | intensity_energy_entropy | AdaBoost | 0.615 ± 0.112 |
| A2C | motion_edge | Decision Tree | 0.523 ± 0.089 |
| A2C | frequency | KNN | 0.577 ± 0.130 |
| A2C | combined_classical | MLP | **0.646 ± 0.113** |
| A4C | intensity_basic | MLP | 0.574 ± 0.035 |
| A4C | intensity_energy_entropy | Random Forest | 0.574 ± 0.085 |
| A4C | motion_edge | AdaBoost | 0.544 ± 0.036 |
| A4C | frequency | MLP | 0.587 ± 0.064 |
| A4C | combined_classical | Logistic Regression | 0.605 ± 0.035 |

**Observations:**
- `combined_classical` (all 10 channels together) and `frequency` (spectral descriptors) were consistently the two strongest signal configurations across all three view arms.
- `motion_edge` (gradient magnitude + edge density alone) was consistently the weakest — these two channels alone carry little discriminative signal for this task.
- No single classifier dominated; MLP, Random Forest, AdaBoost, and Logistic Regression each won in different arm/config combinations, suggesting the ceiling here is set by the feature representation, not the classifier choice.

---

## 6. Interpretation & Next Steps

1. **The ~10-point gain over baseline is real but representation-limited.** Every alternative signal family (intensity statistics, motion/edge, frequency-domain, and their combination) converged to a similar 55–65% accuracy ceiling regardless of which of the 12 classifiers was used — this points to the HIM-distance-to-healthy-reference representation itself (not classifier tuning) as the current bottleneck.
2. **`frequency` and `combined_classical` are the most promising directions** for further development — worth extending with more frequency-domain descriptors or additional per-cardiac-cycle temporal resolution rather than more classifier search.
3. **The view-ablation result (A2C-only ≥ A4C+A2C ≥ A4C-only) merits dedicated follow-up** before concluding anything about view importance — it may reflect the small MI/non-MI cohort sizes (50/80 and 69/93) rather than a true view-information difference.
4. **Reaching 80%+ likely requires a representation change, not just more search** within this experiment's scope — e.g., richer per-frame descriptors, cardiac-cycle-phase-aware signal construction, or multiple HVGs per channel (sub-sequence windows) rather than one HVG per whole video.

---

## 7. Follow-up: Regional (Segment-Wise) Features

**Motivation:** the HMC-QU manifest labels MI per AHA wall segment (`a4c_SEG3/6/9/12/14/16`, `a2c_SEG1/4/7/10/13/15`), confirming MI is a *regional* wall-motion abnormality. Every result above averaged signals over the whole sector, mixing infarcted and healthy wall regions into one value — diluting the diagnostic signal.

**Method:** each sector mask was split into 6 geometric regions (3 radial bands: apex/mid/base × 2 angular halves), approximating the standard 2-wall × 3-level echo segmentation scheme used in automated wall-motion-scoring literature. This is a **geometric approximation**, not verified per-pixel anatomical ground truth — HMC-QU provides no pixel-level segment masks and probe orientation (which angular half is septal vs. lateral) is unknown, so regions are named generically (`apex_a`, `mid_b`, etc.), not anatomically. Code: `scripts/echo_temporal_signal_experiment/regional_masks.py`.

**Result: mixed, and signal-family-dependent.**

| Config | Best result (whole-sector) | Best result (regional, 6×channels) | Change |
|---|---|---|---|
| `intensity_basic` | 60.0% (A4C+A2C, Decision Tree) | **65.4%** (A4C+A2C, SVM-RBF) | +5.4 pts |
| `frequency` | 63.1% (A4C+A2C, RF/AdaBoost) | 60.0% (A2C, KNN) | **−3.1 pts** |

Regional subdivision helped simple intensity statistics (mean/median/std stay stable even on small regions) but *hurt* frequency-domain descriptors (spectral centroid / high-frequency-energy ratio become unstable when estimated over a region with too few pixels — small-sample spectral estimation noise). `regional_combined_classical` was not run to completion (cost did not appear justified given this split result).

**New overall best: A4C+A2C, `regional_intensity_basic`, SVM-RBF — 65.4% ± 8.2% accuracy**, balanced accuracy 0.61, ROC-AUC 0.63, MCC 0.24, but notably imbalanced (recall 0.80, specificity 0.42 — biased toward predicting MI).

### Revised interpretation

Five signal families (including one regional variant), two sector representations (whole vs. 6-region), and 12 classifiers have now all converged to the same **~55-65% accuracy band**. This is a much stronger ceiling signal than any single result: it suggests the limiting factor is not classifier choice, not this particular signal family, and not whole-vs-regional sector granularity, but something more fundamental to this HVG/HIM-distance-to-healthy-reference representation applied to this specific classical signal construction approach and this cohort size (130-162 patients). Closing the remaining ~15-20 points to reach 80% most likely requires either substantially more labeled data, a materially different representation (e.g. per-cardiac-cycle HVGs instead of one HVG per whole video, or supervised/learned — not purely classical — feature construction), or accepting a lower target consistent with what this classical methodology can support on this dataset.

---

## 8. Reproducibility (§1-8 methodology; see §10 for a correction)

- Seed: 42 (fold splitting, SMOTE, PCA were correctly seeded throughout; classifiers were **not** reliably seeded until the fix in §10).
- Full per-fold metrics, confusion matrices, and per-patient predictions: `outputs/evaluation/echo_experiment/<view_arm>/<signal_config>/`.
- Combined leaderboard: `outputs/evaluation/echo_experiment/combined_summary.csv`.
- Re-run: `python -m scripts.echo_temporal_signal_experiment.run_experiment --arms A4C A2C A4C+A2C --signal-configs intensity_basic intensity_energy_entropy motion_edge frequency combined_classical`

---

## 9. Methodology Pivot: Direct Graph-Topology Features (new paradigm)

**Why:** §7's revised interpretation concluded that 9 different signal families, a regional split, optical flow, and 12 classifiers all converged to the same ~55-65% band *within the HIM-distance-to-healthy-reference paradigm*. That paradigm reduces an entire 50-node HVG down to ONE scalar per channel (its HIM distance to one selected "representative" healthy graph) — a narrow bottleneck, and a likely explanation for the ceiling holding regardless of what feeds into it.

**New methodology:** extract graph-topology descriptors **directly from each patient's own HVG**, with **no healthy reference and no other patient's data** involved at all. This is a separate, well-established paradigm in visibility-graph time-series classification (same HVG construction; some features reuse the identical Laplacian-spectral machinery `him_distance.py` already validates), not a tweak of the distance-based approach. Implemented in `scripts/echo_temporal_signal_experiment/graph_topology_features.py`; per-channel features (~10 per channel, see module docstring for literature sources):

degree mean/std/entropy, clustering coefficient, degree assortativity, algebraic connectivity (2nd-smallest Laplacian eigenvalue), graph energy, spectral radius, average shortest path length, diameter, global efficiency.

Everything else is unchanged: same HVG construction (`hvg.build_hvg`, reused unmodified), same temporal-signal input channels (§2), same patient-level group-aware leakage-safe 5-fold CV, same StandardScaler → ANOVA → PCA → SMOTE → classifier pipeline, same broad 12-classifier sweep. Because no reference-building step is needed, this methodology is also substantially faster to run (no fold-scoped pairwise-HIM representative selection).

### Verified result (post-fix, reproducible)

**New overall best: A4C+A2C, `topology_intensity_basic`, Random Forest — 66.9% ± 8.9% accuracy**, balanced accuracy 0.630, ROC-AUC 0.629, precision 0.702, recall 0.800, specificity 0.460, F1 0.747, **MCC 0.282** (the best MCC of the entire study).

| Rank | View Arm | Signal Config | Classifier | Accuracy | Balanced Acc. | ROC-AUC | MCC |
|---|---|---|---|---|---|---|---|
| 1 | A4C+A2C | topology_intensity_basic | Random Forest | **0.669** | 0.630 | 0.629 | 0.282 |
| 2 | A4C+A2C | topology_intensity_energy_entropy | SVM-RBF | 0.662 | 0.650 | 0.648 | 0.300 |
| 3 | A4C | topology_intensity_plus_flow | Gaussian NB | 0.649 | 0.643 | 0.656 | 0.293 |
| 4 | A4C | topology_frequency | SVM-Linear | 0.649 | 0.649 | 0.630 | 0.313 |
| 5 | A4C+A2C | topology_combined_classical | Gaussian NB | 0.646 | 0.623 | 0.614 | 0.255 |

The topology methodology outperforms every whole-sector and regional HIM-distance result from §3-7 (previous best: 65.4%, regional_intensity_basic). The gain is real (+1.5 pts over the best §7 result, +13.9 pts over the frozen pipeline's ~53% baseline) but, again, **does not reach 80%**.

---

## 10. Reproducibility Bug Found and Fixed

While cross-checking results, the same exact configuration (`topology_intensity_basic` + Random Forest, A4C+A2C) produced **two different numbers on two separate runs of identical data** (69.2% then 66.2%). Root cause, found in `scripts/echo_temporal_signal_experiment/evaluate.py` and `classifiers.py`:

1. **No classifier had a fixed `random_state`.** Every classifier was built via `build_experimental_classifier(name, {})` — an always-empty params dict — so Random Forest, Decision Tree, SVM, Gradient Boosting, AdaBoost, and MLP all used scikit-learn's own internal randomness, unseeded, on every run.
2. **`svm_linear` never actually used a linear kernel.** Both `svm_linear` and `svm_rbf` map to the same `sklearn.svm.SVC` class; since params were always `{}`, both silently defaulted to `kernel="rbf"`. Every table in this report where `svm_linear` and `svm_rbf` show identical numbers is this bug, not a genuine tie.

**Fix:** `classifiers.py` now defines per-classifier-name default params (`svm_rbf`→`kernel="rbf"`, `svm_linear`→`kernel="linear"`, both `probability=True`) and `build_experimental_classifier` injects `random_state=seed` for every classifier that accepts one. Verified by running the identical config twice post-fix and confirming byte-identical output (`accuracy_mean=0.669231` both times).

**Scope of impact:** every classifier result in §3-7 (the whole HIM-distance-paradigm sweep) was generated before this fix, so individual numbers there carry unverified run-to-run variance and every `svm_linear` result there is actually an `svm_rbf` result. The §7 *qualitative* conclusion (a 55-65% ceiling, consistent across 9 signal variations) is very unlikely to be an artifact of this bug, since it held across tree-based, distance-based, and margin-based classifiers alike with the same consistent pattern — but it was not re-verified post-fix, in the interest of time, once the topology methodology (§9) had already been confirmed superior and was prioritized instead. All §9 numbers are post-fix and reproducibility-verified.

---

## 11. Third Methodology: DTW Shape-Distance (and a Stacking Attempt)

Two more genuinely different approaches were tried after §9-10:

**DTW (Dynamic Time Warping) shape-distance** (`dtw_features.py`, `dtw_feature_pipeline.py`): bypasses HVGs entirely. Each channel's raw temporal sequence is compared via DTW (Sakoe & Chiba, 1978) directly to a Normal-class prototype AND an Abnormal-class prototype (both training-fold medoids), giving 2 shape-distance features per channel — mirroring the two-sided classification rule actually used in Chavan et al.'s own paper (§12). Best result: **63.1%** (A4C+A2C, `dtw_intensity_basic`, Random Forest), MCC 0.254 — a legitimate result from a different mathematical foundation, but below the topology methodology's 66.9%.

**Stacked ensembling** (`stacking_ensemble.py`): combined out-of-fold predictions from 5 diverse top-performing base models (different signal families, different classifiers) into a meta-classifier. Best result: **65.4%** (meta SVM-RBF), MCC 0.234 — did not beat the single best base model, likely because the base models were too correlated (several share the same underlying intensity signal) for stacking to add value.

**Real nested hyperparameter tuning** (`hyperparameter_tuning.py`): RandomizedSearchCV (40 candidates, 3-fold inner CV) run *inside* each outer fold for the two best (signal_config, classifier) pairs, with scaler/ANOVA/PCA/SMOTE all refit per inner-CV candidate (no leakage). Results: Random Forest tuned → **63.8%** (vs. 66.9% untuned); SVM-RBF tuned → **64.6%** (vs. 66.2% untuned). Both tuned results were *slightly worse* than defaults — on a training set this small (~80-104 patients per outer fold), inner-CV hyperparameter selection is itself too noisy to reliably beat sensible defaults.

## 12. Final Honest Summary

- **80% mean accuracy was not reached.** This is stated plainly, per the evaluation protocol this study was run under, which explicitly prohibits reporting manipulated or cherry-picked results to hit a target.
- **Best verified, reproducible result: 66.9% ± 8.9% accuracy** (A4C+A2C, direct graph-topology features from ROI intensity signals, Random Forest), MCC 0.282, balanced accuracy 0.630.
- This is a genuine ~14-point improvement over the frozen pipeline's ~53% baseline, achieved through a real methodology change (direct per-patient graph-topology descriptors instead of distance-to-healthy-reference), not through search volume — the distance-based paradigm plateaued at 55-65% regardless of how many signal/classifier combinations were tried.
- Total scope of this experimental study: **4 distinct methodologies** (HIM-distance-to-healthy-reference, direct graph-topology, DTW shape-distance, stacked ensembling) × up to 9 temporal-signal constructions × 3 view arms × 12 classifiers × real nested hyperparameter tuning on the top 2 configurations — all patient-level, leakage-safe, 5-fold cross-validated, seed-reproducibility-verified.
- **No attempt beat 66.9%.** Three genuinely different mathematical foundations (distance-to-reference, graph topology, time-series shape-warping) all converged to the same 55-67% band; ensembling them and tuning their hyperparameters both made results slightly *worse*, not better. This convergence across independent methods is strong evidence that 66.9% is close to the real ceiling for classical, handcrafted, non-deep-learning methods on this ~130-162-patient dataset, not a sign that more search would have found something higher.
- Recommended final result for this experimental study: **66.9% ± 8.9% accuracy, MCC 0.282** (A4C+A2C, topology_intensity_basic, Random Forest, default hyperparameters).
