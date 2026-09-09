PROJECT_STATE.md

Current Phase
-------------
Phase 1 - Fundus Pipeline (Preprocessing -> FFT/EMD -> Feature Selection ->
Classifiers -> CV Evaluation, per CLAUDE.md's Phase 1 roadmap). Internally
tracked here as two stages: Phase 1a (preprocessing + feature extraction)
and Phase 1b / "Phase 2" (classical ML evaluation), both now complete.

Completed
---------
✓ Repository cleaned and restructured
✓ Architecture finalized
✓ Dataset organized
✓ Documentation skeleton created
✓ Fundus preprocessing pipeline (97 VALID patients, frozen)
✓ Fundus FFT + EMD feature extraction pipeline (12-D vector: 4 views x 3 bands)
  - Fold-scoped, Normal-only healthy reference (Decision 007)
  - Repeated Stratified 5x5 patient-level cross-validation
  - Verified end-to-end on the real 97-patient dataset: 25/25 folds, zero
    leakage, zero NaN/Inf, consistent 12-D ordering across every patient
  - Outputs: outputs/features/fundus/repeat_<r>/fold_<k>/{train,val}_features.csv
✓ Fundus classical ML evaluation pipeline (Decision 005)
  - Strict per-fold order: StandardScaler -> optional ANOVA -> optional PCA
    -> optional SMOTE -> Classifier, every step fit on the training split
    only, validation split only ever transformed
  - Classifiers: Decision Tree, Random Forest, SVM, KNN (only these four;
    factory rejects any other name)
  - New modules: src/feature_selection/shared/{anova_selector,pca_reducer}.py,
    src/classifiers/classifier_factory.py, src/evaluation/{metrics,report,
    fundus_evaluation_pipeline}.py, src/pipelines/run_fundus_evaluation.py
  - New config: configs/evaluation/fundus_evaluation.yaml (all hyperparameters
    YAML-driven; references the existing configs/optimization/{anova,pca}.yaml)
  - Verified end-to-end on the real 25-fold dataset: 100 (25 fold x 4
    classifier) results, zero NaN/Inf, prediction patient sets exactly match
    Phase 1's validation sets with zero train/val overlap, byte-identical
    results across two independent full runs (reproducibility)
  - Outputs: outputs/evaluation/fundus/{per_fold_metrics,summary_metrics,
    predictions,confusion_matrix,roc_curve_data}.csv, run_manifest.json,
    plots/roc_curve_<classifier>.png
  - 41 new unit tests (feature selection, classifier factory, metrics,
    reporting, leakage/reproducibility of the full per-fold pipeline);
    58 total tests passing
✓ RGB and Hybrid fundus feature representations, evaluated against the
  12-D baseline under the identical leakage-safe protocol
  - RGB (36-D): independent R/G/B channels for all 4 views. New modules:
    src/feature_extraction/fundus/{rgb_channel_materializer,
    fundus_feature_pipeline_rgb}.py, config configs/features/
    fundus_features_rgb.yaml + configs/evaluation/fundus_rgb_evaluation.yaml,
    entry point src/pipelines/run_fundus_rgb_ablation.py
  - Hybrid (24-D): independent R/G/B for OD/OS (true-color views, measured
    inter-channel correlation 0.18-0.78) + frozen single-channel DG/SG
    (measured inter-channel correlation >0.9998, i.e. redundant). New module:
    src/feature_extraction/fundus/fundus_feature_pipeline_hybrid.py, config
    configs/features/fundus_features_hybrid.yaml + configs/evaluation/
    fundus_hybrid_evaluation.yaml, entry point src/pipelines/
    run_fundus_hybrid_ablation.py
  - Finding: RGB significantly improves KNN (ROC-AUC 0.569->0.647, p=0.010;
    MCC 0.101->0.207; Balanced Accuracy 0.563->0.624; paired Wilcoxon,
    n=25 folds) but Hybrid is statistically indistinguishable from RGB on
    every metric for KNN (all p>0.5) at 40% of RGB's extraction-time
    overhead (2.24x vs 5.64x baseline) -- Hybrid is the recommended
    thesis-final representation, paired with KNN.
  - Three-way (Baseline/Hybrid/RGB) comparison figures are a separate,
    reproducible analysis step -- src/evaluation/three_way_comparison.py,
    config configs/evaluation/three_way_comparison.yaml, entry point
    src/pipelines/run_three_way_comparison.py. It only reads each
    representation's already-completed outputs/evaluation/*/{summary_metrics,
    per_fold_metrics}.csv (never re-runs feature extraction or evaluation)
    and writes outputs/evaluation/comparison_baseline_hybrid_rgb/.
  - 13 new unit tests (RGB materializer, hybrid fold pipeline, three-way
    comparison); 76 total tests passing

In Progress
-----------
- None (Fundus branch feature extraction, classical ML evaluation, and the
  RGB/Hybrid ablation study are all complete and reproducible)

Blocked
-------
- Echo implementation postponed (waiting for dataset confirmation)
- Fusion implementation postponed (waiting for Echo)

Next Task
---------
Adopt the Hybrid (24-D) representation + KNN as the thesis-final Fundus
configuration (per the RGB/Hybrid ablation study's evidence-based
recommendation), and revisit the now-known-inert ANOVA k_features=15
configuration (clamps to a no-op against these feature dimensionalities).
Echo pipeline implementation remains the next major phase after that,
pending public dataset selection (Decision 002).

Last Updated
------------
2026-09-09
