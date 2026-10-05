"""
OT/GW + Binomial-Probability Multimodal Fusion (new, separate experimental pipeline)
==========================================================================================
Combines the project's existing best single-modality methods --
Fundus "rgb_combined" EMD features (scripts/fundus_feature_search.py, 0.7793 accuracy,
Random Forest) and the Echo graph-topology features from this session's
scripts/echo_temporal_signal_experiment/ study (0.669 accuracy, Random Forest) -- via
Gromov-Wasserstein optimal transport and a late, binomial-probability fusion rule,
on a dedicated branch (experiment/ot-binomial-fusion), not merged into main.

ARCHITECTURE (decision-level / late fusion, not feature concatenation):
    1. For each of the 25 outer Fundus folds (5x5 Repeated Stratified K-Fold, seed 42,
       reusing the existing outputs/features/fundus/ splits), and separately per class
       (Normal, Abnormal): build a Euclidean cost matrix over the RAW Fundus
       rgb_combined training vectors (C_X) and over the FIXED Echo topology-feature
       roster vectors for that class (C_Y: Normal -> the 40-patient R roster subset,
       Abnormal -> the 64-patient T_GENOT_target subset, per Decision 016's existing
       roster, outputs/reports/echo_hmcqu/echo_ot_roster.csv), and solve entropic GW
       with the EXISTING, UNMODIFIED solver (src/fusion/gw/solver.py::entropic_gw).
    2. Convert the GW coupling into 66-D barycentric pseudo-targets (same math as
       src/fusion/gw/pseudo_targets.py, generalized inline since that module hardcodes
       62-D) and fit a class-specific Ridge out-of-sample mapping (reusing
       src/fusion/gw/ridge_mapping.py::fit_class_ridge_mapping UNMODIFIED -- its
       internal StandardScaler is part of the frozen Decision 021K GW/Ridge spec, not
       the classifier-stage pipeline this experiment's "no scaling" constraint targets).
    3. Every Fundus patient (train and validation) gets a 132-D "estimated Echo-space"
       vector: [Normal-mapped 66D, Abnormal-mapped 66D] concatenated (mirroring Decision
       022's "always include both class-conditional estimates" rule), using ONLY that
       fold's training-fitted Ridge mappings -- never the true label to pick one.
    4. Classifier-A is fit on the RAW Fundus rgb_combined features; Classifier-B is fit
       on the 132-D estimated-Echo-space features. NEITHER uses StandardScaler, ANOVA,
       PCA, or SMOTE anywhere -- a deliberate constraint of this experiment, to test
       whether OT alignment + binomial fusion alone can produce a strong classifier
       without the project's usual scaling/selection/balancing pipeline.
    5. The two classifiers' P(Abnormal) outputs are combined via a binomial
       (independent-Bernoulli product-of-experts / log-odds-sum) rule -- not feature
       concatenation -- giving the final fused prediction, evaluated against each
       Fundus validation patient's own true label.

Every stage touching training-fold-only data (GW coupling, Ridge mapping, Classifier-A,
Classifier-B) is fit exclusively on that fold's Fundus training patients; validation
patients are only ever scored. The fixed Echo roster population is unaffected by Fundus
fold boundaries by design (Decision 016), exactly as the existing, approved GW
methodology already specifies.
"""
