# cvd-multimodal-detection

## 1. Project Overview
cvd-multimodal-detection is a non-invasive AI-driven cardiovascular disease (CVD) detection framework developed as a Bachelor's Final Year Project. The framework integrates retinal fundus photography (microvascular indicators) and echocardiography videos (macrovascular structural and wall motion indicators) using classical machine learning, spectral analysis (FFT + EMD), visibility graphs (HVG + HIM), and Optimal Transport (OT) feature estimation.

CVD Detection Using Multimodal Fundus and Echocardiogram is a non-invasive AI-driven cardiovascular disease (CVD) detection framework developed as a Bachelor's Final Year Project. The framework integrates retinal fundus photography (microvascular indicators) and echocardiography videos (macrovascular structural and wall motion indicators) using classical machine learning, spectral analysis (FFT + EMD), visibility graphs (HVG + HIM), and Optimal Transport (OT) feature estimation.

## 2. Research Objectives

- Primary Objective: Build an interpretable, non-invasive multimodal diagnostic model combining retinal fundus images and echocardiograms.
- Novelty Contribution: Perform multimodal fusion without requiring paired clinical training datasets by leveraging Optimal Transport to map fundus feature distributions to estimated echo feature distributions.
- Constraint Compliance: Strictly adhere to classical machine learning and signal processing methods (no deep learning/CNNs/ViTs in core methodology).

## 3. Current Project Status
## 3. Research Principles
- Reproducibility is prioritized over performance.
- Interpretability is preferred over model complexity.
- Every implementation must be supported by peer-reviewed literature.
- Patient-level data leakage is strictly prohibited.
- Algorithms should follow the thesis methodology exactly.
- Experimental code should not replace production modules until validated.

## 4. Current Project Status
- Active Phase: **Phase 1 — Fundus Pipeline**.
- Execution Scope: Development is currently focused exclusively on the Fundus pipeline using 102 usable AIIMS fundus patient samples.
- Postponed Scope: Echo pipeline implementation is postponed until public dataset (HMC-QU/CAMUS) selection. Fusion pipeline implementation is postponed until the Echo pipeline is complete.
- Postponed Scope: Echo pipeline implementation is postponed until public dataset selection. Fusion pipeline implementation is postponed until the Echo pipeline is complete.

## 4. Research Problem

## 5. Research Problem
- Clinical Challenge: CVD is a leading cause of mortality worldwide. Early detection is critical. Retinal fundus images reveal microvascular arteriolar/venular alterations, while echocardiography assesses cardiac anatomical chamber dimensions and ejection mechanics.
- Paired Data Shortage: Clinical datasets with paired fundus images and echocardiograms from the same patient are extremely scarce (local AIIMS dataset contains only 17 paired samples).
- Solution: Train independent single-modality pipelines and bridge them via Optimal Transport distribution alignment.

## 5. Methodology Overview

- Fundus Branch: Preprocessing (ROI Crop, Green Channel, CLAHE) -> 2D FFT Magnitude Spectrum -> Log-radial & Angular Partitioning -> Earth Mover's Distance (EMD) against Healthy Reference Population -> Feature Engineering -> PCA & ANOVA inside CV -> Classifier -> Evaluation.
## 6. Methodology Overview
- Fundus Branch: Preprocessing (ROI Crop, Green Channel, CLAHE) -> 2D FFT Magnitude Spectrum -> Low-, Mid-, High-Frequency Partitioning -> EMD per Frequency Region per View against Training-Fold Healthy Reference -> 12-Dimensional Patient Feature Vector -> Feature Engineering -> PCA & ANOVA inside CV -> Classifier -> Evaluation.
- Echo Branch (Future): Frame Preprocessing & LV Sector Masking -> Handcrafted Spatial Features (First-order & GLCM) -> Temporal Feature Sequences -> Horizontal Visibility Graph (HVG) -> HIM Distance against Healthy Reference Graph -> Classifier.
- Fusion Branch (Future): Fundus Features + Estimated Echo Features (mapped via Optimal Transport) -> Feature-Level Fusion -> Multimodal Classifier.

## 6. Dataset Description

## 7. Dataset Description
- Fundus AIIMS: 119 total, 102 usable patients (20 abnormal, 82 normal). Used for Phase 1 model development.
- Echo AIIMS: 17 paired patients (16 ICU abnormal, 1 normal SRM001). Excluded from model training due to severe class imbalance. Reserved exclusively as a held-out test set for validating Optimal Transport feature estimation ($Estimated \approx Real$).
- Echo Public: Target public dataset (HMC-QU preferred, CAMUS backup) to be integrated in Phase 2 for training the Echo pipeline.
- Echo Public: Public echocardiography dataset (to be finalized during Phase 2) for training the Echo pipeline.

## 7. Repository Architecture

The repository follows a clean, decoupled modular layout:

## 8. Repository Architecture
The repository architecture is considered frozen. Future work should extend existing modules rather than creating new top-level directories unless explicitly approved.
- `src/`: Production source code containing decoupled packages.
- `configs/`: Declarative YAML configuration files (`project.yaml`, `fundus.yaml`, `echo.yaml`, `fusion.yaml`).
- `datasets/`: Storage for raw datasets (`fundus_aiims`, `echo_aiims`, `echo_public`) and processed directory (`processed/`).
- `docs/`: Thesis documentation section placeholders (`01_project_overview.md` through `12_references.md`, plus `architecture_decisions.md`).
- `outputs/`: Artifact outputs (`cache/`, `features/`, `models/`, `metrics/`, `figures/`, `logs/`) tracked via `.gitkeep`.
- `notebooks/`: Exploratory research notebooks.
- `tests/`: Pytest suite subdivided into `unit/`, `integration/`, and `fixtures/`.

## 8. Module Responsibilities

## 9. Module Responsibilities
- `src/core/`: Base abstract classes (`BaseFeatureExtractor`, `BasePreprocessor`), exceptions, registry.
- `src/data_ingestion/`: DICOM/PDF patient resolvers, name cleaners, metadata parsers.
- `src/preprocessing/`: Image crop, green channel, CLAHE (`fundus/`) and sector masking stubs (`echo/`).
- `src/feature_extraction/`: FFT, frequency partitioning, EMD (`fundus/`) and HVG/HIM stubs (`echo/`).
- `src/feature_engineering/`: Feature vector expansion subpackages (`fundus/`, `echo/`, `shared/`).
- `src/feature_selection/`: Feature selection algorithms like ANOVA (`fundus/`, `echo/`, `shared/`).
- `src/classifiers/`: Machine learning model wrappers (Random Forest, SVM, XGBoost).
- `src/classifiers/`: Classical machine learning classifiers (Random Forest, SVM, XGBoost and other suitable models).
- `src/evaluation/`: Metrics calculation (`metrics.py`), cross-validation execution (`cross_validation.py`), reporting (`report.py`).
- `src/fusion/`: Optimal Transport mapping and feature fusion stubs (`README.md`, `TODO.md`, `__init__.py`).
- `src/pipelines/`: Orchestration pipelines (`fundus_pipeline.py`, `echo_pipeline.py`, `fusion_pipeline.py`) and entry points (`run_fundus.py`, `run_echo.py`, `run_fusion.py`).
- `src/utils/`: Logger, YAML config parser, seed manager, I/O handling.

## 9. Folder Responsibilities

## 10. Folder Responsibilities
- `configs/`: Declarative YAML files containing all non-code parameters.
- `docs/`: Permanent academic thesis documentation files.
- `datasets/`: Immutable raw inputs and serialized dataset splits.
- `outputs/cache/`: Intermediate spectral, spatial, and preprocessed image caches.
- `tests/`: Automated pytest unit and integration test scripts.

## 10. Data Flow
## 11. Data Flow
Raw Image/Video -> Data Ingestion -> Preprocessing -> Cross-Validation Fold Split -> (Inside Train Fold: Build Normal Healthy Reference -> FFT + EMD Feature Extraction -> Feature Engineering -> ANOVA / PCA / SMOTE) -> Classifier Training -> Validation Fold Evaluation -> Aggregated Metrics & Artifact Serializations.

Raw Image/Video -> Data Ingestion -> Preprocessing -> Feature Extraction -> Feature Engineering -> Cross-Validation Fold Split -> (Inside Train Fold: Feature Selection / PCA / SMOTE) -> Classifier Training -> Fold Evaluation -> Aggregated Metrics & Artifact Serializations.
## 12. Fundus Pipeline
- Required Views: Four mandatory fundus views per patient: `OD` (Right Eye), `OS` (Left Eye), `DG` (Disc Green), `SG` (Sub-macula Green).
- Dataset Handling Policy:
  - `SRM001`: Permanently excluded (`EXCLUDED_MANUAL_RULE`).
  - `Included ICU patients` (`SRM102`–`SRM117`): Reserved for final validation (`RESERVED_FOR_VAL`).
  - `SRM039`: Recorded in manifest as `MISSING_FOLDER`, logged, and excluded without terminating the pipeline.
  - Patients missing required views (e.g. `SRM003`, `SRM053`): Recorded in manifest with missing view(s) as `MISSING_REQUIRED_VIEW` and excluded from training.
  - Fault-Tolerant: Preprocessing continues across all remaining valid patients (97 valid patients).
- Preprocessing: Circular ROI cropping, green channel isolation, CLAHE contrast enhancement, Z-score intensity standardization ($512 \times 512$).
- Feature Extraction:
  - 2D FFT is computed independently for each of the 4 required views (`OD`, `OS`, `DG`, `SG`).
  - Each FFT spectrum is partitioned into Low-, Mid-, and High-frequency regions.
  - Earth Mover's Distance (EMD) features are computed separately for each frequency region of each view against the corresponding healthy reference.
  - Yields 3 EMD features per view $\times$ 4 views = **12-dimensional patient feature vector**.
- Classification: Repeated Stratified 5-Fold Cross-Validation with internal healthy reference building, PCA, ANOVA, and SMOTE.

## 11. Fundus Pipeline

- Input: Retinal fundus images (`.png`, `.jpg`).
- Preprocessing: Circular ROI cropping, green channel isolation, CLAHE contrast enhancement.
- Feature Extraction: 2D FFT magnitude spectrum, log-radial and angular spatial frequency partitioning, EMD calculation against healthy reference population.
- Feature Engineering: Additional statistical, spectral, and texture descriptors.
- Classification: Repeated Stratified 5-Fold Cross-Validation with internal PCA/ANOVA/SMOTE.

## 12. Echo Pipeline

## 13. Echo Pipeline
- Postponed to Phase 2.
- Planned Input: Ultrasound video cine loops / stills.
- Planned Processing: LV sector cone masking, first-order statistics, GLCM texture, Horizontal Visibility Graphs (HVG), and HIM distance calculation.
- Patient-Level Representation (methodology decision, see `docs/echo_feature_extraction_design.md`): each view (A4C, A2C) independently yields a 31-dimensional HIM feature vector (7 first-order + 24 GLCM channels); patients with both views are represented by direct concatenation into a **62-dimensional patient-level vector** (dims 1-31 = A4C, dims 32-62 = A2C, no averaging/pooling across views). Patients without a main A2C (2 A4C-only + 30 TAU-extension patients) are retained in the Echo manifest but excluded from this two-view matrix (primary cohort: 130 patients) (mirrors the Fundus `MISSING_REQUIRED_VIEW` policy, §12), never zero-filled, duplicated, fabricated, or imputed.

## 13. Fusion Pipeline

## 14. Fusion Pipeline
- Postponed to Phase 3.
- Planned Input: Unpaired Fundus features.
- Planned Processing: Optimal Transport transformation mapping fundus feature distribution to estimated echo space, followed by feature concatenation and classification.

## 14. Coding Standards

## 15. Coding Standards
- Modularity: Complete decoupling between preprocessing, feature extraction, and classification modules.
- Explicit Signatures: Type annotations on all functions and methods.
- Logging: Use `src/utils/logger.py` for structured console/file logging.
- Error Handling: Raise custom exceptions defined in `src/core/exceptions.py`.

## 15. Naming Conventions

## 16. Naming Conventions
- Python files & modules: `snake_case.py` (e.g., `frequency_partition.py`).
- Classes: `PascalCase` (e.g., `FundusPreprocessor`).
- Functions & Variables: `snake_case` (e.g., `compute_emd_distance`).
- Constants: `UPPER_SNAKE_CASE` (e.g., `DEFAULT_SAMPLING_RATE`).
- Config files: `snake_case.yaml` (e.g., `fundus.yaml`).

## 16. Implementation Rules

## 17. Implementation Rules
- No Hardcoded Paths: All paths must be dynamically constructed via `pathlib.Path` or loaded from `configs/`.
- No Silent Fallbacks: Never wrap broken code in empty `try...except: pass` blocks.
- Immutable Raw Data: Raw datasets inside `datasets/` must never be modified or overwritten.

## 17. Preprocessing Rules

## 18. Preprocessing Rules
- Fundus images must be cropped to circular ROI to eliminate black background borders.
- Green channel must be isolated due to highest signal-to-noise ratio for retinal vessels.
- CLAHE clip limit and tile grid size must be configurable via YAML.

## 18. Feature Extraction Methodology

## 19. Feature Extraction Methodology
- FFT magnitude spectrum must be normalized.
- Frequency partitioning uses log-radial concentric rings and angular sector wedges.
- EMD distance is computed against the entire healthy reference population and averaged.
- 2D FFT computed independently for `OD`, `OS`, `DG`, and `SG`.
- Frequency partitioning divides each spectrum into Low-, Mid-, and High-frequency regions.
- Healthy Reference Population: Constructed **exclusively from Normal patients in the training fold** during cross-validation. Never constructed from the entire dataset or validation fold.
- EMD features computed for each frequency region per view against the training-fold Normal reference, yielding a **12-dimensional patient feature vector** (4 views $\times$ 3 frequency bands).

## 19. Feature Engineering

## 20. Feature Engineering
- Subpackages `src/feature_engineering/fundus/`, `echo/`, `shared/` encapsulate descriptor expansion.
- Engineered features must be concatenated deterministically into standard numpy arrays.

## 20. Feature Selection

## 21. Feature Selection
- Feature selection (ANOVA F-test, Variance Thresholding) must strictly be fit ONLY on CV training folds.
- Transformed feature indices must be logged to track stability across folds.

## 21. Cross-Validation Protocol
## 22. Cross-Validation Protocol
To guarantee strict prevention of data leakage:
1. Split patient data into training and validation folds (Patient-level splitting).
2. Build the Healthy Reference Population using **only Normal patients in the training fold**.
3. Compute FFT and EMD features for both training and validation patients using this training-fold Healthy Reference (12D feature vector).
4. Perform PCA and ANOVA feature selection inside the training fold only.
5. Apply the learned transformations (training-fold Healthy Reference parameters, PCA, ANOVA) to the validation fold.
6. Apply SMOTE to the training fold only (if applicable) and train/evaluate the classifier.

- Method: Repeated Stratified 5-Fold Cross-Validation.
- Unit of Splitting: Strictly at the patient level (`patient_id`). Never at image/frame level.
- Fold Boundaries: PCA, ANOVA, and SMOTE MUST be fitted solely within the training fold. Test folds must only be transformed using training fold parameters.
Zero information from the validation fold is used to construct the Healthy Reference or perform feature selection.

## 22. Evaluation Metrics

## 23. Evaluation Metrics
Classifiers must evaluate and report:

- Area Under ROC Curve (AUC-ROC)
- Balanced Accuracy
- Matthews Correlation Coefficient (MCC)
- Sensitivity (Recall)
- Specificity
- F1-Score

## 23. Configuration Management

## 24. Configuration Management
- All hyperparameters reside in `configs/`:
  - `project.yaml`: Global seeds, paths, cross-validation parameters.
  - `fundus.yaml`: Crop thresholds, CLAHE clip limits, FFT partitions, reference paths.
  - `echo.yaml`: Future echo configurations.
  - `fusion.yaml`: Future Optimal Transport parameters.

## 24. Testing Strategy

## 25. Testing Strategy
- Framework: Pytest.
- Structure:
  - `tests/unit/`: Test individual functions, preprocessors, and extractors in isolation.
  - `tests/integration/`: Test pipeline orchestrators (`FundusPipeline`).
  - `tests/fixtures/`: Synthetic images, mock data, and temporary directories.

## 25. Supervisor Decisions

## 26. Supervisor Decisions
- Decision 001: AIIMS Echo dataset (17 patients) is excluded from model training due to extreme imbalance (16 abnormal, 1 normal).
- Decision 002: Public echocardiography dataset (HMC-QU/CAMUS) will be used for training the Echo pipeline in Phase 2.
- Decision 002: Public echocardiography dataset (to be finalized during Phase 2) will be used for training the Echo pipeline.
- Decision 003: Fundus pipeline is the exclusive focus of Phase 1 implementation.
- Decision 004: Fusion pipeline implementation begins only after the Echo pipeline is complete.
- Decision 005: PCA, ANOVA, and SMOTE must always be performed inside CV training folds.
- Decision 006: Patient-level splitting only (never image or frame level).
- Decision 007: Healthy Reference Population constructed exclusively from Normal patients in the training fold during cross-validation.
- Decision 008: Fundus feature representation consists of a 12-dimensional vector (4 required views $\times$ 3 frequency regions).
- Decision 009: Echo patient-level feature representation is a 62-dimensional vector formed by direct concatenation of the A4C 31-dimensional HIM vector and the A2C 31-dimensional HIM vector (dims 1-31 = A4C, dims 32-62 = A2C). The primary two-view cohort is the HMC-QU patients with BOTH a main A4C and a main A2C (`HMC-QU/A2C`) video: 130 patients, a 130 x 62 matrix. Two patients have A4C only (`ES000026`, `ES000130`), and 30 patients have A2C only as a `HMC-QU-TAU/2CH_Extension` clip (no main A2C); TAU stays separate from the primary cohort and is never treated as a main A2C (D5). All 32 are retained in the Echo dataset manifest but excluded from this two-view 62-D feature matrix, since no genuine main A2C representation exists for them; a missing A2C is never zero-filled, duplicated from A4C, fabricated, or imputed.
- Decision 010: Echo cross-validation fold construction is patient-group-aware: the CV `groups` array is `dup_group_id` where present (within the primary 130-patient cohort: `DUP02` = {`ES000080`, `ES000178`}, `DUP03` = {`ES000072`, `ES000196`}; `DUP01`'s only in-cohort member and `DUP04` reduce to singleton groups since their duplicate partners are not in the primary cohort or are the same patient) and `patient_id` otherwise, so duplicate groups are never split between training and validation folds. A stratified, group-aware splitter (`StratifiedGroupKFold`) is used in place of plain `RepeatedStratifiedKFold`/`StratifiedKFold` for the Echo branch, with a fixed random seed for reproducibility. Healthy reference construction remains strictly fold-scoped per Decision 007: built only from training-fold patients with `label == 0` (Normal); validation/test patients, and any patient sharing a duplicate group with a training patient, never contribute to the reference. Rationale: independent MD5/decoded-frame verification (`docs/echo_patient_manifest_report.md` SS4) confirms 3 of 4 duplicate groups involve byte-identical decoded video content under different patient IDs; DUP02 and DUP03 have both members inside the primary cohort, so splitting either pair across train/validation would place identical visual content on both sides of a fold -- a patient-level leakage failure distinct from and in addition to Decision 007's healthy-reference leakage prevention. The ES000089/ES000174 (DUP01) conflicting-label question (`docs/echo_label_rule_analysis.md` D1/D2) remains separately unresolved but does not affect this decision, since ES000174 is outside the primary cohort (TAU-only A2C).
- Decision 011: The Echo patient-level label (used for CV stratification and for selecting the Normal/`label == 0` training-fold population feeding the healthy reference, per Decision 007) is Rule A from `docs/echo_label_rule_analysis.md` SS2: the patient's label equals its A4C view's own video label only (`non-MI` -> 0/Normal, `MI` -> 1/Abnormal); the A2C view's own label is never used for patient-level labelling, even though A4C and A2C video labels disagree for 21.9% of dual-view patients. This resolves the previously-open D1 question. Rationale: no patient-level label exists in the source dataset; Rule A is the only option that both labels all 162 patients (including the 2 A4C-only patients) and matches the HMC-QU README's own published 93 MI / 69 non-MI statistic. Consequence: the same resolved patient-level label is used for both the A4C and A2C per-view HIM feature records of a given patient (never each view's own raw label), so `patient_feature_vector.combine_patient_view_features`'s conflicting-label check never fires on the known A4C/A2C disagreement.
- Decision 012: The Echo cross-validation protocol is FROZEN as **5-fold patient-level StratifiedGroupKFold, single repeat, seed 42** (`configs/features/echo_cv.yaml`: `n_splits: 5`, `n_repeats: 1`, `seed: 42`). Every one of the 130 primary-cohort patients appears in the validation set of exactly one of the 5 folds; the splitter's `groups` array is `group_id` per Decision 010 (duplicate groups never split across train/validation) and stratification/labelling follows Decision 011. Repeated CV (n_repeats > 1, analogous to the Fundus branch's own repeated-5-fold protocol) was reviewed as a candidate (see the CV-protocol-review turn preceding this decision) and explicitly NOT adopted for Echo at this stage -- Fundus's repeat count must never be silently assumed to apply to Echo; this decision is the one that settles it for Echo specifically. Rationale: this closes the previously-open repeat-count question (flagged when `n_repeats: 1` was first introduced as an unapproved implementation default) without introducing the 5x compute cost of repeated CV until a variance-estimation need is explicitly identified. Leakage implication: unchanged from Decisions 007/010 -- every fold (there being exactly 5, with no repeats) independently builds its healthy reference from only that fold's training-fold Normal patients, never from validation patients or the full 130-patient cohort. Reproducibility implication: with `seed=42` and `n_repeats=1`, fold assignment, group assignment, and healthy-reference representative selection are all deterministic and reproducible (verified via two independent real-HMC-QU-data smoke-test runs producing bit-identical results, max absolute difference 0.0).
- Decision 013: For the first Echo classifier baseline evaluation, ANOVA F-test feature selection uses **k_features = 31** (`configs/optimization/anova_echo.yaml`), a new Echo-specific config -- NOT the Fundus branch's `configs/optimization/anova.yaml` (`k_features: 15`). Rationale: Fundus's `k_features=15` was sized around the Fundus branch's 16-patient reserved ICU validation cohort, not around Fundus's own 12-D feature space -- for Fundus's 12 features it clamps to k=12 and is effectively a no-op selection. Applying k=15 unchanged to Echo's 62-D feature space would instead perform a real, consequential 62->15 reduction with no methodological basis for Echo's cohort or feature space, which would have silently imported a Fundus-specific assumption into the Echo branch. k=31 (half of the 62-D space) is an explicit, human-approved Echo baseline value, not tuned or optimized in this run and not derived from any accuracy/performance observation. PCA (`configs/optimization/pca.yaml`, `variance_threshold: 0.95`), SMOTE settings, the four-classifier whitelist and their hyperparameters, and the metrics list are all reused UNCHANGED from the Fundus branch's evaluation config, since those are dimension-independent (PCA's variance-threshold selection is a ratio, not an absolute feature count) or generic defaults, not encodings of the 12-D Fundus representation. ANOVA is still fit exclusively inside each training fold only, per Decision 005/007's existing fold-boundary rule -- unchanged by this decision.

## 26. Known Limitations

## 27. Known Limitations
- AIIMS Fundus dataset contains class imbalance (20 abnormal vs. 82 normal).
- Paired clinical data is insufficient for direct paired multimodal training.
- Synthetic oversampling (SMOTE) is required to balance training folds.

## 27. Future Roadmap

- Phase 1: Complete Fundus Pipeline (Preprocessing -> FFT/EMD -> Feature Selection -> Classifiers -> CV Evaluation).
## 28. Future Roadmap
- Phase 1: Complete Fundus Pipeline (Preprocessing -> FFT/EMD 12D extraction -> Feature Selection -> Classifiers -> CV Evaluation).
- Phase 2: Implement Echo Pipeline (Public dataset ingestion -> LV Sector Masking -> Spatial/Temporal HVG -> HIM Distance).
- Phase 3: Implement Fusion Pipeline (Optimal Transport mapping -> Estimated Echo Features -> Feature Fusion -> Final Evaluation).

## 28. Files That Should Not Be Modified Without Approval
## 29. Documentation Rules
- `PROJECT_STATE.md` tracks current progress only.
- `CLAUDE.md` stores long-term project knowledge.
- `docs/` contains thesis-related documentation.
- `docs/architecture_decisions.md` stores permanent supervisor decisions.

## 30. AI Assistant Rules
Before implementing any major feature:
1. Explain the implementation plan.
2. Wait for approval.
3. Implement incrementally.
4. Run tests after each major step.
5. Never silently change methodology.
6. Never invent algorithms not supported by the literature.
7. Prefer modular code over large monolithic implementations.
8. If requirements are ambiguous, ask rather than assume.

## 31. Files That Should Not Be Modified Without Approval
- `docs/architecture_decisions.md`
- `src/core/base_extractor.py`
- `src/core/base_preprocessor.py`
- `src/core/exceptions.py`
- `PROJECT_DECISIONS.md` (Archived in `docs/architecture_decisions.md`)
