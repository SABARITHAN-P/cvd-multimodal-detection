# Echo HVG/HIM Methodology — Questions for Supervisor Decision

Based on `docs/echo_feature_extraction_design.md` (Revision 2) and the primary reference paper,
Chavan, Ranjan, Shrivastav & Janardhanan, *"EMD and Horizontal Visibility Graph Based Disease
Tagging for Covid-Positive Chest Radiographs."*

**Source note**: no PDF or text copy of the paper was found anywhere in this repository or
accessible to the tools used to prepare this document. The verification below is checked against
`docs/echo_feature_extraction_design.md` Revision 2 (which itself was built from a user-provided
extraction of the paper), not against an independently parsed source file. If a copy of the paper
can be added to the repository, the claims below should be re-checked directly against it.

Nothing below decides any methodology. No code was written or modified, the Echo pipeline was not
run, and no Fundus or preprocessing file was touched. Nothing was committed or pushed.

## Verification against Revision 2 and the paper

The following are consistent between Revision 2 and the stated paper summary, and are treated as
the shared factual basis for the questions that follow:

1. Chavan et al.'s procedure: static image → numerical matrix → 1-D vector → HVG → HIM distance →
   class representative → nearest-representative classification. Confirmed in Revision 2 §1.
2. The paper's HVG uses a horizontal-visibility condition to connect two points in a 1-D sequence.
   Confirmed in Revision 2 §1 point 4 (exact inequality not available to us — see Revision 2 §6).
3. The paper's HIM formula: $d_{HIM} = \frac{1}{\sqrt{1+\xi}}\sqrt{\xi\, IM^2 + H^2}$, where $H$ is
   the Hamming (local) component and $IM$ is the Ipsen-Mikhailov (global/spectral) component.
   Confirmed in Revision 2 §1 point 6, §7.
4. Representative selection: within a class, pairwise HIM distances are computed among training
   samples, and the sample with the minimum total distance to its same-class peers becomes that
   class's representative. Confirmed in Revision 2 §1 point 7, §10.
5. Classification: a test sample's HIM distance to each class representative is compared; the
   smaller distance decides the label. Confirmed in Revision 2 §1 point 8.
6. The paper's subject is static chest radiographs. It contains no video, frame, or temporal concept,
   and does not establish how (or whether) its procedure should be adapted to Echo video. Confirmed
   in Revision 2 §1 ("Explicitly not claimed here") and §2.

Nothing in this verification step resolves any Echo-specific question. All nine below remain open.

---

## QUESTION 1 — Echo → HVG input

For an Echo video, what exactly should become the 1-D sequence given to HVG?

Chavan et al. only establishes the static-image case (a single image's matrix flattened to one
vector). It does not establish how to adapt this to a video (a sequence of many images per patient
per view). Possible interpretations, presented neutrally (`echo_feature_extraction_design.md` §4
compares these in full, without a recommendation):

- **A.** Each preprocessed frame → 1-D vector → HVG per frame → aggregate across frames.
- **B.** Video → one temporal 1-D signal → one HVG per video.
- **C.** Frame-level handcrafted features (first-order/GLCM) → temporal feature sequences → HVG.
- **D.** Another supervisor-specified method.

## QUESTION 2 — Role of first-order and GLCM features

`CLAUDE.md`'s stated Echo methodology places a first-order + GLCM handcrafted-feature stage before
HVG. This stage is **not** part of the Chavan et al. paper's own procedure. Should this
project-intended stage remain before HVG (Option C above), or should the Echo HVG be constructed
directly from another Echo representation (e.g. Option A, B, or D)? Not decided here.

## QUESTION 3 — Role of HIM

Should Echo follow Chavan et al. directly — i.e.

```
Echo sample → HVG → HIM distance to Normal representative / Abnormal representative
            → smaller distance → class
```

— as a complete, self-contained decision rule with no separate classifier stage? Or should HIM
distance value(s) instead become **feature(s)** passed into the project's existing classifier
pipeline (`src/classifiers/classifier_factory.py`: Decision Tree / Random Forest / SVM / KNN),
matching the architecture used by the Fundus branch?

Both could be evaluated experimentally later, if approved — the Fundus branch already has a
precedent for this (`src/evaluation/ors_emd.py`, a different paper's method, run as two parallel
experiments: a direct distance-decision rule and a distance-as-feature-vector approach). This is
noted only as a precedent, not assumed as the answer here.

## QUESTION 4 — Representative selection

Should Echo use Chavan's exact representative procedure — pairwise HIM matrix within each class →
total distance per candidate → minimum total distance → one real training sample as the
representative per class — unchanged?

This should **not** be replaced with an averaged/synthetic "mean healthy graph" (as the current
`reference_graph: "mean_healthy"` config key name might suggest) unless explicitly approved, since
that would depart from what the paper actually does (Revision 2 §11).

## QUESTION 5 — HIM parameterization

`configs/features/echo_temporal_him.yaml` currently defines:

- `alpha_hamming`
- `beta_ipsen_mikhailov`
- `gamma_lorentzian`

The Chavan paper's HIM formula uses a single parameter, $\xi$, with no separate gamma term in the
combination step. Should the project:

- follow the paper's $\xi$ formulation as given, replacing the current config parameterization, or
- keep the current two-weight-plus-gamma parameterization because it is intended to come from
  another, not-yet-identified source?

Not chosen here.

## QUESTION 6 — A4C and A2C

How should the two Echo views contribute to the patient-level representation/classification?

Current dataset composition: 162 A4C patients, 160 patients with A2C, 2 A4C-only patients
(`ES000026`, `ES000130`). Per the already-approved D4, A2C data must not be discarded or fabricated
for the 2 A4C-only patients — but the exact combination rule (e.g. one HIM value per view
concatenated, two independent representative-comparisons, or another scheme) is not decided.

**RESOLVED (later turn):** direct concatenation of each view's 31-D HIM vector into one 62-D
patient-level vector (`CLAUDE.md` Decision 009; `docs/echo_feature_extraction_design.md` §18). The 2
A4C-only patients are retained in the manifest but excluded from this specific two-view matrix,
mirroring the Fundus `MISSING_REQUIRED_VIEW` precedent — never zero-filled, duplicated, fabricated,
or imputed. Cohort correction: the primary two-view cohort is the 130 patients with a MAIN A2C; the "160 patients with A2C" above includes the 30 TAU-extension clips, which stay separate (D5), so the 30 TAU patients are also excluded from the primary matrix.

## QUESTION 7 — Cardiac-cycle handling

Should the HVG input represent:

- the complete sampled video (whole clip, regardless of how many heartbeats it contains),
- one cardiac cycle,
- multiple cycles, or
- another temporal unit?

This must be decided before implementation, and is separate from the already-approved D7 (which
currently blocks using the dataset's cycle-bound metadata at all).

## QUESTION 8 — LV masks / ROI

`CLAUDE.md`'s Echo methodology mentions "LV Sector Masking" as a preprocessing step, but the
already-approved D7 currently prevents using the dataset's `.mat` LV masks for preprocessing. Should:

- the `.mat` masks be approved for feature-extraction ROI use specifically (distinct from the
  cycle-bounds question D7 also covers),
- a non-mask-based ROI (e.g. the sector/display-region crop proposed in
  `docs/echo_preprocessing_design.md`) be used instead, or
- another ROI be defined?

## QUESTION 9 — Frame sampling

How many frames should represent each Echo video? Should the existing placeholder
`interpolation_length: 50` (in `configs/features/echo_temporal_him.yaml`) be retained, replaced, or
removed, and how does it relate to the still-unresolved frame-sampling count `N` proposed in
`docs/echo_preprocessing_design.md`?

---

## Decisions required before implementation

The minimum set of supervisor decisions, in the order they would block implementation:

1. **Echo → HVG input method** (Q1): A, B, C, or another method.
2. **Role of first-order/GLCM** (Q2): kept before HVG, or removed from this branch.
3. **Role of HIM in classification** (Q3): paper's own representative-distance rule, feature-into-
   classifier-factory, or both as parallel experiments.
4. **Representative construction** (Q4): Chavan's single-real-sample procedure, or an approved
   departure (e.g. averaged reference).
5. **HIM parameterization** (Q5): the paper's $\xi$ formulation, or the current config's
   $\alpha/\beta/\gamma$ scheme (and its source, if not this paper).
6. ~~**A4C/A2C combination rule** (Q6): how the two views' HIM value(s) form one patient-level result.~~
   **RESOLVED (later turn):** direct 62-D concatenation; see Q6 above.
7. **Cardiac-cycle unit** (Q7): whole video, one cycle, multiple cycles, or another unit.
8. **ROI for feature extraction** (Q8): approve masks for this specific use, use a non-mask ROI, or
   another definition.
9. **Frame-sampling count** (Q9): the value of `N` / `interpolation_length`, and whether they are the
   same parameter.

No implementation should begin until at least items 1, 3, 4, and 7 are resolved, since they
determine the shape of the HVG/HIM computation itself; items 2, 5, 6, 8, and 9 determine specific
parameters within whichever shape is chosen.
