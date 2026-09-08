PROJECT_DECISIONS.md
# Architecture Decisions

Decision 001
-------------
Echo AIIMS dataset will not be used for training.
## Decision 001
**Echo AIIMS Dataset Training Exclusion**  
Echo AIIMS dataset (17 patients: 16 ICU abnormal, 1 normal) will not be used for model training due to extreme class imbalance and insufficient sample size.

Reason
------
Only 17 paired patients exist.
16 ICU abnormal.
1 normal.
## Decision 002
**Public Echo Dataset Integration**  
Public echocardiography dataset (to be finalized during Phase 2) will be integrated for training the Echo pipeline.

Decision 002
-------------
Public echo dataset will be integrated later.
## Decision 003
**Phase 1 Focus**  
Fundus pipeline is the exclusive focus of Phase 1 implementation.

Preferred
---------
HMC-QU
## Decision 004
**Fusion Sequential Trigger**  
Fusion implementation begins only after the Echo pipeline is completed.

Backup
------
CAMUS
## Decision 005
**Cross-Validation Isolation**  
PCA, ANOVA, and SMOTE must always be performed strictly inside CV training folds.

Decision 003
-------------
Fundus pipeline is Phase 1 implementation.
## Decision 006
**Patient-Level Splitting**  
Patient-level splitting only. Never frame-level or image-level splitting.

Decision 004
-------------
Fusion implementation begins only after Echo pipeline is completed.
## Decision 007
**Training-Fold Healthy Reference Construction**  
The Healthy Reference Population for EMD feature extraction must be constructed **exclusively from Normal patients in the training fold** during cross-validation to prevent data leakage.

Decision 005
-------------
PCA and ANOVA must always be performed inside CV folds.
## Decision 008
**12-Dimensional Fundus Patient Vector**  
Fundus feature extraction requires 4 mandatory views (`OD`, `OS`, `DG`, `SG`), each partitioned into Low, Mid, and High frequency regions, yielding a 12-dimensional patient feature vector (4 views $\times$ 3 frequency regions = 12 EMD features).

Decision 006
-------------
Patient-level splitting only.
Never frame-level splitting.
## Decision 009
**Fault-Tolerant Dataset Handling Policy**  
`SRM001` is manually skipped; `SRM102`–`SRM117` (`Included ICU patients`) are reserved for validation; missing folders (`SRM039`) and missing required views (`SRM003`, `SRM053`) are recorded in the manifest and excluded without causing pipeline termination.
