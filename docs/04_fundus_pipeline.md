# 04_fundus_pipeline.md
# Fundus Pipeline Methodology & Architecture

## 1. Overview & Dataset Handling Policy
The Fundus Pipeline forms **Phase 1** of the CVD Detection Using Multimodal Fundus and Echocardiogram framework. It processes retinal fundus images from the AIIMS dataset to extract spectral and frequency-domain biomarkers indicative of microvascular cardiovascular disease alterations.

### Dataset Handling Policy
* **Excluded Baseline (`SRM001`)**: Permanently excluded per project protocol (`EXCLUDED_MANUAL_RULE`).
* **Reserved Validation Cohort (`Included ICU patients/` - `SRM102`–`SRM117`)**: Reserved for final validation (`RESERVED_FOR_VAL`).
* **Missing Folder Handling (`SRM039`)**: Recorded in dataset manifest as `MISSING_FOLDER`, logged, and excluded without terminating the pipeline.
* **Required Fundus Views**: Every candidate patient must contain all four mandatory fundus views:
  1. `OD`: Oculus Dexter (Right Eye color image)
  2. `OS`: Oculus Sinister (Left Eye color image)
  3. `DG`: Disc Green (Optic disc green-filtered image)
  4. `SG`: Sub-macula Green (Macular region green-filtered image)
* **Missing Required View Policy**: Patients missing any of `OD`, `OS`, `DG`, or `SG` (e.g. `SRM003`, `SRM053`) are logged as `MISSING_REQUIRED_VIEW` in the master manifest and excluded from feature extraction and model training.
* **Fault Tolerance**: Preprocessing continues across all valid cases (97 valid patients).

---

## 2. 7-Stage Image Preprocessing Workflow

Each valid fundus image undergoes a deterministic preprocessing pipeline:
1. **Quality Inspection**: Laplacian variance blur detection ($\text{Var}(\Delta I) > \theta_{\text{blur}}$).
2. **Circular FOV Cropping**: Otsu thresholding to find the Retinal Field of View (FOV) and crop tight to the circular border.
3. **Resizing**: Resizing cropped FOV to $512 \times 512$ pixels using `cv2.INTER_AREA`.
4. **Green Channel Isolation**: Green channel ($G$) extracted for `OD` and `OS` color images; grayscale standardization for `DG`/`SG`.
5. **Noise Reduction**: $3 \times 3$ Median Filter.
6. **Contrast Enhancement**: CLAHE (Contrast Limited Adaptive Histogram Equalization, clip limit = 2.0, tile grid = $8 \times 8$).
7. **Intensity Standardization**: $Z$-score intensity normalization.

---

## 3. Spectral Feature Extraction & 12-Dimensional Feature Representation

### 2D Fast Fourier Transform (FFT)
For each of the 4 required views ($v \in \{\text{OD}, \text{OS}, \text{DG}, \text{SG}\}$), the 2D Fast Fourier Transform magnitude spectrum is computed:
$$S_v(u, v) = \log(1 + |\mathcal{F}\{I_v(x, y)\}|)$$

### Frequency Region Partitioning
Each FFT spectrum $S_v$ is partitioned into three concentric log-radial frequency regions:
1. **Low-Frequency Region ($S_{v,\text{Low}}$)**: Captures global illumination, background background structures, and macro-vessel contours.
2. **Mid-Frequency Region ($S_{v,\text{Mid}}$)**: Captures main retinal vascular trees, primary arteriolar/venular branches.
3. **High-Frequency Region ($S_{v,\text{High}}$)**: Captures fine capillary beds, micro-aneurysms, hemorrhages, and fine vessel bifurcations.

### Healthy Reference Construction & Earth Mover's Distance (EMD)
* **Training-Fold Healthy Reference**: The healthy reference population is constructed **exclusively from Normal patients in the training fold** during cross-validation.
* **EMD Calculation**: For each frequency region $r \in \{\text{Low}, \text{Mid}, \text{High}\}$ of view $v$, the Earth Mover's Distance ($d_{\text{EMD}}$) is computed against the corresponding Healthy Reference pool constructed from the training fold:
  $$E_{v, r} = \frac{1}{K_{\text{train}}} \sum_{k=1}^{K_{\text{train}}} d_{\text{EMD}}(S_{v, r}, H_{k, v, r})$$

### 12-Dimensional Patient Vector Assembly
Each view yields 3 EMD features (Low, Mid, High). Concatenating across the 4 required views produces a **12-dimensional patient feature vector**:
$$\mathbf{x}_{\text{patient}} = \left[ E_{\text{OD,Low}}, E_{\text{OD,Mid}}, E_{\text{OD,High}}, \, E_{\text{OS,Low}}, E_{\text{OS,Mid}}, E_{\text{OS,High}}, \, E_{\text{DG,Low}}, E_{\text{DG,Mid}}, E_{\text{DG,High}}, \, E_{\text{SG,Low}}, E_{\text{SG,Mid}}, E_{\text{SG,High}} \right]$$

---

## 4. Zero-Leakage Cross-Validation Protocol

To strictly prevent data leakage between training and validation sets:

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

### 6-Step CV Workflow
1. **Patient-Level Split**: Split data into training and validation folds.
2. **Healthy Reference Construction**: Build the Healthy Reference Population using **only Normal patients in the training fold**.
3. **Feature Extraction**: Compute FFT spectra and 12D EMD feature vectors for both training and validation patients using the training-fold Healthy Reference.
4. **Feature Selection & Dimensionality Reduction**: Fit PCA and ANOVA feature selection strictly inside the training fold.
5. **Transform Validation Fold**: Apply learned training-fold transformations (Healthy Reference, PCA, ANOVA) to validation fold feature vectors.
6. **Train & Evaluate**: Apply SMOTE to training fold only, train the classifier, and evaluate validation metrics (AUC, Balanced Accuracy, MCC, Sensitivity, Specificity, F1).
