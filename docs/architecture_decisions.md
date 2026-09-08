PROJECT_DECISIONS.md

Decision 001
-------------
Echo AIIMS dataset will not be used for training.

Reason
------
Only 17 paired patients exist.
16 ICU abnormal.
1 normal.

Decision 002
-------------
Public echo dataset will be integrated later.

Preferred
---------
HMC-QU

Backup
------
CAMUS

Decision 003
-------------
Fundus pipeline is Phase 1 implementation.

Decision 004
-------------
Fusion implementation begins only after Echo pipeline is completed.

Decision 005
-------------
PCA and ANOVA must always be performed inside CV folds.

Decision 006
-------------
Patient-level splitting only.
Never frame-level splitting.
