# 02_research_methodology.md
# Research Methodology

## 1. Overview
The CVD Detection Using Multimodal Fundus and Echocardiogram framework implements non-invasive cardiovascular disease (CVD) detection through a decoupled multi-phase architecture:
* **Phase 1 (Active)**: Fundus Pipeline using 2D FFT magnitude spectrum decomposition, frequency region partitioning, and Earth Mover's Distance (EMD) against a training-fold Healthy Reference Population.
* **Phase 2 (Planned)**: Echocardiography Pipeline using handcrafted spatial features and Horizontal Visibility Graph (HVG) HIM distances on a public echo dataset.
* **Phase 3 (Planned)**: Optimal Transport (OT) feature distribution mapping to estimate Echo features for Fundus patients, enabling multimodal fusion without paired training data.

---

## 2. Fundus Pipeline Methodology

### A. Preprocessing & Required Views
Each patient requires four fundus views: `OD` (Right Eye), `OS` (Left Eye), `DG` (Disc Green), and `SG` (Sub-macula Green). Missing any required view flags the patient as `MISSING_REQUIRED_VIEW` and excludes them from training.
Images are preprocessed via circular ROI cropping, green channel extraction (for `OD`/`OS`), 3x3 Median noise reduction, CLAHE contrast enhancement, and Z-score standardization ($512 \times 512$).

### B. 2D FFT & Frequency Region Partitioning
Each view's normalized image $I_v$ undergoes 2D Fast Fourier Transformation:
$$S_v(u, v) = \log(1 + |\mathcal{F}\{I_v(x, y)\}|)$$

The 2D magnitude spectrum $S_v$ is partitioned into 3 concentric frequency regions:
1. **Low-Frequency Region**: Global background illumination and large vessel contours.
2. **Mid-Frequency Region**: Primary retinal vascular trees.
3. **High-Frequency Region**: Micro-capillary networks, micro-aneurysms, and hemorrhages.

### C. Training-Fold Healthy Reference & EMD Feature Extraction
* **Healthy Reference Isolation**: The Healthy Reference Population is constructed **exclusively from Normal patients within the training fold** during cross-validation.
* **12-Dimensional Patient Feature Vector**: EMD distance is calculated for each frequency region ($r \in \{\text{Low}, \text{Mid}, \text{High}\}$) across all 4 views ($v \in \{\text{OD}, \text{OS}, \text{DG}, \text{SG}\}$) against the training-fold Normal reference pool:
  $$\mathbf{x}_{\text{patient}} = \left[ E_{\text{OD,Low}}, E_{\text{OD,Mid}}, E_{\text{OD,High}}, \, E_{\text{OS,Low}}, E_{\text{OS,Mid}}, E_{\text{OS,High}}, \, E_{\text{DG,Low}}, E_{\text{DG,Mid}}, E_{\text{DG,High}}, \, E_{\text{SG,Low}}, E_{\text{SG,Mid}}, E_{\text{SG,High}} \right]$$

### D. Zero-Leakage Cross-Validation Workflow
1. Patient-level split into training and validation folds.
2. Build Healthy Reference using **only Normal patients in the training fold**.
3. Compute 12D FFT+EMD features for training and validation patients using this training-fold Healthy Reference.
4. Fit PCA and ANOVA feature selection strictly inside the training fold.
5. Apply training-fold transformations (Healthy Reference, PCA, ANOVA) to validation fold feature vectors.
6. Apply SMOTE to training fold only, train classical ML classifier, and evaluate validation metrics.
