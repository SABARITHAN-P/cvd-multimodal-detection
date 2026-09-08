PROJECT_STATE.md

Current Phase
-------------
Phase 1 - Fundus Pipeline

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

In Progress
-----------
- None (Fundus feature extraction stage complete)

Blocked
-------
- Echo implementation postponed (waiting for dataset confirmation)
- Fusion implementation postponed (waiting for Echo)

Next Task
---------
Implement Fundus feature selection (PCA/ANOVA, fit inside CV training folds
only) and classical classifiers (Decision 005), consuming
src/evaluation/cross_validation.py's fold feature loader.

Last Updated
------------
2026-09-08
