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
- Decision 016 (**APPROVED methodology; actual patient IDs not yet generated -- see docs/06_optimal_transport.md SS7**): Echo OT Roster Construction Methodology. The 130-patient primary Echo cohort (50 Normal, 80 Abnormal; excludes the 2 A4C-only patients and 30 TAU A2C-only extensions by construction; AIIMS entirely separate) is partitioned, once and fixed across all 25 Fundus outer CV folds, into `T_test` (constructed FIRST: 26 patients -- 10 Normal, 16 Abnormal -- reserved exclusively for independent translation evaluation, excluded from all GW/pseudo-target/Ridge/fusion/ANOVA/classifier fitting and hyperparameter selection) and `T_GENOT` (the remaining 104 patients -- 40 Normal, 64 Abnormal -- the fixed class-conditional GW target population). `R := T_GENOT Normal` (the same 40 patients, NOT an independently sampled third cohort): `T_GENOT` is the Echo target population for GW; `R` is the Normal candidate/reference population for the existing healthy-reference algorithm that builds the fixed 62-D Echo coordinate system -- two distinct roles over the same 40 patients, and `R` is separately still distinct from the small set of actual selected healthy representatives that algorithm chooses from within it. Cross-patient duplicate groups (`DUP02` = {`ES000080`,`ES000178`}, Abnormal; `DUP03` = {`ES000072`,`ES000196`}, Normal) are treated as atomic sampling units and never split between `T_test` and `T_GENOT`. Construction is deterministic: atomic units are sorted lexicographically by `patient_id` (a duplicate group's lowest member ID as its sort key) before seed=42 is applied; the seeded traversal selects each atomic unit in order if it does not exceed the remaining per-class target, otherwise skips it (never splitting a duplicate group) until `T_test`'s exact class targets (10 Normal, 16 Abnormal) are reached; `T_GENOT` is then simply the remainder. No patient is excluded from the eligible pool for QC flags (`VIEW_LABEL_DISAGREE`, `A4C_NO_MASK`) absent a separate future decision. Full specification, including the algorithm and reproducibility requirements, is recorded in `docs/06_optimal_transport.md` SS7 -- this CLAUDE.md entry is a summary, not a duplicate source of truth. This decision freezes the construction RULES only; no patient ID has been generated yet.
- Decision 020 (**PROPOSED -- NOT YET FROZEN, requires project/supervisor approval**): Fundus Source Representation for OT/GW. C_X (the Fundus intra-domain cost used by the multimodal OT/GW translation methodology; see docs/06_optimal_transport.md) is proposed to use the frozen **Baseline** Fundus representation -- OD, OS, DG, SG x Low/Mid/High frequency bands = 12 Wasserstein terms, each contributing equal weight (1/12) to the arithmetic-mean cost, preserving the original acquisition-level view balance (OD=25%, OS=25%, DG=25%, SG=25%). Hybrid (24 terms) was considered and not selected: although Hybrid's OD/OS RGB decomposition preserves documented non-redundant chromatic information (measured inter-channel correlation ~0.18-0.78, per `fundus_feature_pipeline_hybrid.py`), using it inside this equal-term mean mechanically produces an implicit view weighting of OD=37.5%, OS=37.5%, DG=12.5%, SG=12.5% -- a 3:1 shift with no existing project justification for this specific consequence in an OT pairwise cost (the Hybrid rationale was developed for classifier feature representation, where downstream ANOVA/PCA can absorb such an imbalance, not for a mean-aggregated cost with no such correction step). This is NOT a claim that Hybrid's additional information is redundant, useless, or harmful to OT, and NOT a claim that higher dimensionality inherently harms OT -- Baseline explicitly sacrifices documented non-redundant OD/OS chromatic information, and this tradeoff is acknowledged rather than hidden. Standalone Fundus classification evidence does not establish a general Hybrid advantage (ROC-AUC, Baseline->Hybrid: decision_tree 0.5256->0.5429, knn 0.5695->0.6353, random_forest 0.5323->0.5359, svm 0.5249->0.5027 -- only KNN shows a substantial improvement, and no statistical-significance claim is made since the repository's only significance artifacts are image-only and were not read as text). This decision concerns only the OT/GW source-cost construction; it does not modify or invalidate the existing standalone Fundus classification experiments (Baseline/Hybrid/RGB), and no new preprocessing is introduced. **This decision remains PROPOSED and must not be treated as adopted methodology until explicit project/supervisor sign-off.** *(Note: the GENOT-Q framing under which this decision was originally drafted has been superseded -- see Decision 021's status note below. The 12-D Baseline representation choice itself carries forward unchanged into the classical GW methodology.)*
- Decision 018 (**PROPOSED -- NOT YET FROZEN**): Fundus intra-domain cost C_X. C_X(i,i') = (1/12) * sum over the 12 frozen Baseline view-band terms of W1(H_i,v,b, H_i',v,b) -- the existing, unmodified pairwise Fundus EMD (`ors_emd.py`), reused as-is. Verified properties: symmetric, [0,1]-bounded, reference-free (no healthy-reference dependence), fold-independent, deterministic. No aggregation, normalization, views, or bands are altered from the existing implementation.
- Decision 019 (**PROPOSED -- NOT YET FROZEN**): Echo intra-domain cost C_Y. C_Y(j,j') = (1/62) * sum_{k=1}^{62} HIM_k(y_j,y_j') -- the arithmetic mean of all 62 patient-vs-patient channel-level graph HIM distances (31 A4C + 31 A2C), computed via the existing `compute_him_distance` primitive applied directly between two patients' own HVGs per channel (no healthy representative involved). All 62 channels receive equal weight; because A4C and A2C each contribute exactly 31 channels, this is algebraically identical to an equal-weight combination of the two views' own means, so A4C and A2C carry equal aggregate weight. C_Y is in [0,1], reference-free, fold-independent, deterministic, and requires no additional normalization to be numerically comparable with C_X.
- Decision 021 (**PROPOSED -- NOT YET FROZEN, supersedes the GENOT-Q direction explored under the original Decision 021**): Multimodal Fundus-to-Echo Translation Methodology. **GENOT-Q (a neural conditional flow-matching generator) was investigated in depth (see the GENOT decision chain, Decisions 021-027, preserved below for historical record) and was ultimately NOT ADOPTED, because it requires a trainable neural network, which conflicts with this project's global "no deep learning anywhere in the methodology" constraint (Section 2, "Constraint Compliance").** The approved replacement is a fully classical (non-neural), class-conditional Gromov-Wasserstein translation with a classical linear-regression out-of-sample extension, detailed in full in `docs/06_optimal_transport.md`. Summary: (1) separate entropic Gromov-Wasserstein couplings are computed for the Normal and Abnormal Fundus/Echo subpopulations, using the frozen C_X and C_Y as intra-domain costs, with no cross-domain feature cost; (2) each GW coupling is converted into per-training-patient 62-D barycentric pseudo-targets; (3) a class-specific multi-output Ridge regression (with standardized 12-D inputs and standardized 62-D targets, regularization strength selected by exact leave-one-out cross-validation within the training fold only) provides the classical out-of-sample extension from a Fundus vector to an estimated 62-D Echo vector; (4) both the Normal-mapping and Abnormal-mapping estimates are generated for every Fundus patient without ever using that patient's true class label, deferring the class decision entirely to downstream fusion/classification. GW is fitted independently inside every one of the 25 outer Fundus CV folds, using only that fold's Fundus training patients; the fixed Echo-side populations (R=40, T_GENOT=104 split into Normal=40/Abnormal=64 target cohorts, T_test=26) and AIIMS remain governed by the pre-existing population decisions and are never used for GW, pseudo-target construction, regression fitting, or hyperparameter (lambda) selection. **This entire methodology remains PROPOSED, pending explicit project/supervisor sign-off, before any implementation begins.**
- Decision 022 (**RESOLVED by explicit supervisor choice, Decision 021L audit**): Class-Conditional Estimated Echo Feature Fusion Representation. Following a read-only audit (`docs/06_optimal_transport.md` SS9 / `docs/07_feature_fusion.md` SS2, both of which confirmed the combination mechanism was previously undecided) comparing three leakage-safe candidates -- (A) concatenate both class-conditional estimates `[Fundus 12D, ŷ_Normal 62D, ŷ_Abnormal 62D]` = 136D; (B) average the two estimates `[Fundus 12D, 0.5·(ŷ_Normal+ŷ_Abnormal) 62D]` = 74D; (C) a training-only learned gate selecting/blending between the two estimates, fit only on outer-training Fundus features and outer-training true labels -- the supervisor selected **Option A: concatenate both class-conditional estimates with the original Fundus features, producing a 136-D fused representation per patient**, with no true (validation/test) label ever used to choose between `ŷ_Normal` and `ŷ_Abnormal`; both are always included. This decision resolves `docs/07_feature_fusion.md` SS2's first open item. It does not itself authorize implementation -- see `docs/07_feature_fusion.md` for status.
- Decision 022C: ANOVA Feature Count for the 136D Fused Representation. For the 136D fused representation (`[Fundus Baseline 12D | Estimated Normal Echo 62D | Estimated Abnormal Echo 62D]`, Decision 022A), ANOVA `SelectKBest` uses **k=68**, corresponding to one-half of the fused feature dimensionality (136/2=68). This extends the same dimensionality-based convention already used for the 62D Echo representation (Decision 013, k=31=half of 62) to the fused representation. This is a NEW, explicit fusion-stage decision -- the repository did not previously specify k=68, and it is not implied by, and does not reuse, Fundus's k=15 (Decision 008), whose rationale is specific to the 16-patient ICU validation cohort and does not define the 136D multimodal representation. **k=68 is a predefined methodology parameter and is not selected using validation/test performance.** Recorded in `configs/optimization/anova_fusion.yaml` and `configs/evaluation/fusion_evaluation.yaml`; full rationale in `docs/07_feature_fusion.md`.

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
