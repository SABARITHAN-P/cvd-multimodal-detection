# 08_evaluation_protocol.md
# Evaluation Protocol & Cross-Validation Rules

## 1. Cross-Validation Framework
* **Method**: Repeated Stratified 5-Fold Cross-Validation.
* **Unit of Splitting**: Patient-level (`patient_id`). Frame-level or image-level splitting is strictly prohibited to avoid data leakage across multiple views of the same patient.

---

## 2. Zero-Data-Leakage Cross-Validation Workflow

To strictly guarantee that no validation information leaks into model fitting or feature construction:

```text
Full Patient Dataset (97 Valid Patients)
                 │
                 ▼
 1. Patient-Level Stratified 5-Fold Split
                 │
   ┌─────────────┴─────────────┐
   ▼                           ▼
Training Fold (80%)       Validation Fold (20%)
   │                           │
   ├─► 2. Build Healthy Ref    │
   │    (Normal Patients Only) │
   │                           │
   ├─► 3. Compute 12D FFT+EMD ─┼──► Compute 12D FFT+EMD using
   │    Features               │    Training-Fold Healthy Ref
   │                           │
   ├─► 4. Fit PCA & ANOVA     ─┼──► Apply Training-Fold PCA &
   │                           │    ANOVA Transformations
   │                           │
   ├─► 5. Apply SMOTE          │
   │                           │
   └─► 6. Train Classifier    ─┼──► Evaluate Classifier Metrics
```

### Detailed 6-Step Workflow
1. **Patient-Level Split**: Partition data into training and validation folds.
2. **Healthy Reference Construction**: Construct the Healthy Reference Population using **only Normal patients in the training fold**.
3. **Feature Extraction**: Compute FFT spectra and 12D EMD feature vectors (4 views $\times$ 3 frequency regions = 12 EMD features) for both training and validation patients using the training-fold Healthy Reference.
4. **Feature Selection & Reduction**: Fit PCA and ANOVA feature selection strictly inside the training fold.
5. **Validation Fold Transformation**: Apply learned training-fold transformations (Healthy Reference, PCA, ANOVA) to validation fold feature vectors.
6. **Classifier Training & Evaluation**: Apply SMOTE to the training fold only, train classical ML models, and evaluate validation performance.

---

## 3. Evaluation Metrics
Classifiers must evaluate and report the following metrics across all folds:
* **Area Under ROC Curve (AUC-ROC)**
* **Balanced Accuracy**
* **Matthews Correlation Coefficient (MCC)**
* **Sensitivity (Recall)**
* **Specificity**
* **F1-Score**
