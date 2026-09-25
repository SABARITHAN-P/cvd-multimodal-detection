# Echo Feature-Extraction Design (HVG / HIM Branch)

**Revision 2** — updated after the primary HVG/HIM reference paper was identified: Chavan, Ranjan,
Shrivastav & Janardhanan, *"EMD and Horizontal Visibility Graph Based Disease Tagging for
Covid-Positive Chest Radiographs."* This revision supersedes Revision 1's treatment of HVG/HIM
mathematics and, critically, **retracts Revision 1's implicit treatment of "frame → first-order/GLCM
→ temporal sequence → HVG" as if it followed from an established source.** That pathway is project
intent (`CLAUDE.md`), not something the paper demonstrates — see §5.

Design only. No code was written or modified, the Echo pipeline was not run, no video was decoded,
no feature was computed, and no Fundus or preprocessing file was touched. This document extends,
and must be read together with, `docs/echo_preprocessing_design.md` (preprocessing) and the approved
decisions D1–D9 from that phase, which this document does not re-open.

**Source-availability note**: no PDF or text copy of the Chavan et al. paper was found anywhere in
this repository (`docs/`, `datasets/`, or elsewhere) — a repository-wide search for `Chavan`, `Covid`,
and `*.pdf` under `docs/` found nothing. Everything attributed to the paper in this document is taken
from the **user-provided extraction** in the task that requested this revision (its eight numbered
points, reproduced and worked from below), not from an independently read source file. Where the
user's extraction gives an exact formula, that formula is reproduced verbatim and marked CONFIRMED
(FROM USER-PROVIDED EXTRACTION). Where it does not give a formula (e.g. the internal definitions of
the Hamming and Ipsen-Mikhailov terms themselves), this document does not invent one, per the task's
explicit instruction, and marks it NOT ESTABLISHED.

---

## 1. What the Chavan et al. paper establishes (per the user-provided extraction)

**CONFIRMED (from user-provided extraction), reproduced as given, for chest radiographs (static 2-D
images), not video:**

1. A 2-D image is represented as a numerical matrix.
2. The matrix is converted/stacked into a 1-D vector.
3. That 1-D vector is treated as the sequence for Horizontal Visibility Graph (HVG) construction.
4. HVG connects two points in the sequence when the intermediate values satisfy the
   horizontal-visibility condition. (The paper's own precise inequality/notation was not reproduced
   to us; only this verbal description is available. The general concept named — one point sees
   another if nothing between them, in sequence order, is at least as large as both — is stated here
   only because it is exactly how the user's extraction describes point 4, not as an independently
   sourced formula.)
5. HIM compares two HVGs using a Hamming distance as the **local** component and an
   Ipsen-Mikhailov distance as the **global/spectral** component.
6. The paper gives the combination formula:
   $$d_{HIM} = \frac{1}{\sqrt{1+\xi}} \sqrt{\xi \cdot IM^2 + H^2}$$
   **CONFIRMED (FROM USER-PROVIDED EXTRACTION).** This is now the one place in the whole HVG/HIM
   design where an actual equation exists in this project's working documents. Note what it does
   *not* give: the closed-form definitions of $H$ (Hamming term) and $IM$ (Ipsen-Mikhailov term)
   themselves, or the value/role of $\xi$ beyond "a" relative-weighting parameter — those remain
   **NOT ESTABLISHED** (§6, §7).
7. For representative selection: within a class, the paper (a) constructs an HVG for every training
   sample in that class, (b) computes all pairwise HIM distances among those same-class HVGs,
   (c) sums the distances for each candidate (i.e. each candidate's total/column-sum distance to
   every other same-class sample), and (d) selects the candidate with the **minimum** total/column-
   sum distance as that class's representative. **CONFIRMED (FROM USER-PROVIDED EXTRACTION).** This
   is a full, self-contained procedure — not a feature-extraction step alone.
8. A test sample's HVG is compared, by HIM distance, to each class's representative; the class with
   the smaller distance is the predicted label. **CONFIRMED (FROM USER-PROVIDED EXTRACTION).** This
   *is* the paper's classifier — a nearest-representative (1-nearest-centroid-style) decision rule
   computed directly from HIM distances, not a hand-off to a separate, generic ML classifier.

**Explicitly not claimed here**: the paper's subject matter is static chest X-ray images. Nothing in
points 1–8 mentions video, frames, temporal sampling, or cardiac motion. **Its image→matrix→vector
procedure is not automatically valid for Echo video, and this document does not claim that it is.**
Every video-specific step proposed below is explicitly marked as an Echo-specific adaptation, not as
something the paper itself established.

## 2. Correction from Revision 1

Revision 1 of this document presented the pipeline order

> Frame Preprocessing & LV Sector Masking → Handcrafted Spatial Features (First-order & GLCM) →
> Temporal Feature Sequences → HVG → HIM Distance against Healthy Reference Graph → Classifier

as the input basis for HVG (its §1–§3, §6), reasoning from `CLAUDE.md`'s own wording. That wording is
still accurate as a description of **project intent** (§5 below) — but Revision 1 did not have, and
therefore could not check that reading against, the project's actual primary methodological
reference. Now that the Chavan et al. extraction is available, it is clear that **paper does not
establish, demonstrate, or validate a "frame → handcrafted feature → temporal sequence → HVG"
pathway.** The paper's own procedure (§1, points 1–3) goes directly from a single 2-D image to a 1-D
vector by flattening/stacking — no intermediate handcrafted-feature reduction step appears anywhere
in the extraction. Revision 1's Q1/Q2/Q3/Q6 answers, insofar as they treated the handcrafted-feature
pathway as at all validated by a methodological source beyond `CLAUDE.md` itself, are retracted here
and replaced by the explicit option comparison in §4.

## 3. The central open question

**HOW SHOULD AN ECHO VIDEO BE CONVERTED INTO THE 1-D NUMERICAL SEQUENCE THAT WILL BE GIVEN TO HVG?**

The paper answers this question only for a single static image (flatten the matrix). An Echo video
is a 3-D array (frames × height × width), not a single 2-D matrix, so *some* Echo-specific adaptation
is unavoidable — the question is which one, and how far it departs from what the paper actually
demonstrates. §4 compares four candidate answers without selecting one.

## 4. Video → 1-D sequence: option comparison (A–D)

### Option A — Per-frame flatten → HVG per frame → aggregate across frames

| Aspect | Answer |
|---|---|
| Directly supported by Chavan et al.? | **Yes, at the single-frame level.** Flattening a 2-D matrix into a 1-D vector and building one HVG from it is exactly steps 1–3 of §1, applied unchanged to each frame treated as if it were the paper's one chest radiograph. |
| Adaptation required for video | The *aggregation across frames* has no counterpart in the paper at all — the paper never discusses combining multiple HVGs from multiple images of the same subject. This is a pure Echo-specific invention that would need its own justification (e.g. average per-frame HIM-to-reference distance, or apply the paper's own representative-selection machinery *across a patient's own frames* — neither is stated in the paper). |
| Information preserved / lost | Preserves full spatial detail per frame (no reduction before HVG). **Loses temporal/motion information between frames**, since each per-frame HVG is built from a spatial (row/column-flattened) ordering, not a time ordering — a per-frame HVG says nothing about how that frame's structure relates to the next frame's. Wall-motion, the primary clinical signal in echocardiography, is not captured by this option's HVG construction itself; only the subsequent aggregation step could reintroduce a temporal signal, and no such step is specified by the paper. |
| How many HVGs? | One per sampled frame per (patient, view) — i.e. up to `N` (the still-unresolved frame-sampling count) HVGs per view per patient. |
| How HIM is computed | Per-frame HIM distance to a healthy-reference HVG (or representative, §1 point 7–8), then an aggregation (e.g. mean) across the patient's frames — the per-frame HIM computation is paper-supported; the aggregation is not. |
| A4C / A2C handling | Same procedure applied independently per view; two (possibly aggregated) HIM values per patient (one per view), or per-frame values retained and pooled later — not specified by the paper either way. |
| Patient-level vector | An aggregated (e.g. mean or min) HIM distance per view, concatenated across views — analogous in *shape* to Revision 1's illustrative vector, but now built from spatially-flattened frames rather than handcrafted-feature sequences. |
| Computational implications | Flattening a 636×422 (or larger) frame produces a sequence of ~270,000 points; building an HVG (and especially computing IM's spectral term) on a sequence that long, once per frame, `N` times per (patient, view), for up to 322 videos, is a substantial computational cost — much larger per-graph than the paper's presumed radiograph-resolution vectors (not stated in the extraction, but chest-radiograph flattening in the literature is typically done at reduced resolution, which is itself unconfirmed here). |
| Leakage implications | No different in kind from the general rules (§9): frames from one patient must never be split across folds; the reference HVG(s)/representative(s) must be built from training-fold Normal patients only. No frame-specific leakage risk beyond what §9 already covers. |

### Option B — Echo video → one temporal signal → one HVG per video

| Aspect | Answer |
|---|---|
| Directly supported by Chavan et al.? | **No** — the paper never constructs a signal by reducing a sequence of images to one scalar-per-time-step series; it operates on one static image's own matrix. This option has no counterpart in the extraction at all beyond the general idea that "a 1-D sequence feeds HVG" (point 3). |
| Adaptation required for video | Entirely Echo-specific: some rule is needed to turn `N` frames into **one number per frame** (e.g. a single global per-frame statistic — mean intensity, or some other single scalar), producing an `N`-length series, which is exactly the shape of series the paper's own HVG construction (point 3–4) expects, but the reduction-to-one-number-per-frame step itself is invented for this project, not sourced from the paper. |
| Information preserved / lost | Preserves temporal ordering explicitly (unlike Option A) — the series is genuinely a time series, so HVG's temporal-adjacency structure is meaningful here in a way it is not in Option A. **Loses almost all spatial detail**: collapsing an entire frame to one scalar discards the wall-motion *pattern* (which chamber, which wall segment) and keeps only a coarse, single-number-per-instant summary — the amount of information loss depends entirely on which scalar is chosen, and no scalar choice is specified anywhere in this project's documents. |
| How many HVGs? | Exactly **one per (patient, view)** — the smallest possible count among the four options. |
| How HIM is computed | One HIM distance per (patient, view) directly, comparing the patient's single video-level HVG to a healthy-reference HVG/representative — the simplest possible mapping onto the paper's classification procedure (§1 points 7–8), since the paper also operates on one HVG per sample. |
| A4C / A2C handling | One HIM value per view; two values per patient (when both views exist). |
| Patient-level vector | `[HIM(A4C), HIM(A2C)]` (2-D) when both views exist — the smallest and simplest possible Echo feature vector among all four options, and the one that maps onto the paper's own one-HVG-per-sample structure with no aggregation step needed at all. |
| Computational implications | By far the cheapest option: `N`-length sequences (tens of points, matching the frame-sampling count) rather than hundreds of thousands, so HVG/HIM computation cost is trivial compared to Option A or C. |
| Leakage implications | Same as §9's general rules; no frame-specific leakage risk since only one HVG per video is ever built. |

### Option C — Frame-level handcrafted features → each feature's temporal sequence → separate HVGs (Revision 1's original reading)

| Aspect | Answer |
|---|---|
| Directly supported by Chavan et al.? | **No.** As established in §2, this pathway is not in the paper's own extraction at all — it comes only from `CLAUDE.md`'s independent, project-authored methodology text ("Handcrafted Spatial Features (First-order & GLCM) → Temporal Feature Sequences → HVG"), which predates knowledge of this specific paper. It should now be read as **project intent**, not paper-supported adaptation — see §5. |
| Adaptation required for video | The handcrafted-feature computation itself (first-order stats, GLCM) is a separate, unrelated methodology to HVG/HIM — it is a Fundus-adjacent, classical-texture-analysis technique, not something the Chavan paper discusses at all. Using it to *produce* the per-frame scalar(s) that then form the HVG's input series is entirely an Echo-project design choice. |
| Information preserved / lost | A middle ground between A and B: preserves a temporal series (like B) but built from a *chosen, interpretable* spatial summary per frame (texture/intensity statistics) rather than the single arbitrary scalar of Option B or the full raw flatten of Option A. Loses whatever information the chosen first-order/GLCM metrics do not capture (e.g. shape, chamber boundary position) — the same general texture-vs-shape trade-off any handcrafted-feature method carries, independent of HVG/HIM specifically. |
| How many HVGs? | Up to one per feature channel per (patient, view) — as in Revision 1, unresolved whether that is 1, 7 (first-order only), or as many as 31 (first-order + all GLCM distance/angle/property combinations). |
| How HIM is computed | One HIM distance per channel per view, exactly as Revision 1 described. |
| A4C / A2C handling | Same as Revision 1 — independent per view, concatenated. |
| Patient-level vector | `C` channels × 2 views, `C` still undetermined — largest and least-determined vector among the four options. |
| Computational implications | Requires computing GLCM/first-order statistics per frame (a real computational cost of its own, separate from HVG/HIM) in addition to building up to `C` separate HVGs per view — more expensive than B, likely comparable to or cheaper than A depending on `C` and `N`. |
| Leakage implications | Same as §9's general rules; no new leakage risk beyond what already applies. |

**Update (locked in a later turn):** the "up to 1, 7, or 31" question in the "How many HVGs?" row
above is resolved -- the project implemented Option C with `C = 31` (7 first-order + 24 GLCM
channels, per `configs/features/echo_frame_features.yaml` and `frame_features.py`), confirmed by
`src/feature_extraction/echo/view_feature_vector.py`. The "`C` still undetermined" note in the
"Patient-level vector" row is likewise resolved: `C = 31` per view. See §18 for the now-decided
A4C/A2C combination of two such 31-D vectors.

### Option D — Whole-video flatten: concatenate all sampled frames' raster-order vectors into one long 1-D sequence, one HVG per video (most literal extension of the paper's own steps 1–3 to a 3-D array)

| Aspect | Answer |
|---|---|
| Directly supported by Chavan et al.? | **Partially — the *mechanism* is the paper's own (flatten a matrix to a vector, feed the vector to HVG), applied to the video's full 3-D array instead of one image's 2-D matrix; the *decision to apply it to video at all* is not in the paper.** This is offered as the most literal, least-invented generalization of the paper's own stated procedure: a video is, mechanically, a stack of matrices, and stacking those matrices' flattened vectors end-to-end (in frame order, then within-frame raster order, or vice versa) produces one 1-D sequence, exactly matching the *shape* of input the paper's HVG construction expects (point 3), without introducing any new hand-engineered feature or arbitrary per-frame scalar. |
| Adaptation required for video | The concatenation order itself (frame-major vs. pixel-major) is an unavoidable, unstated design choice with no basis in the paper (which never had more than one matrix to flatten). The resulting sequence mixes spatial and temporal adjacency into a single 1-D ordering, which changes what "horizontal visibility" between two points in the sequence *means* compared to either a purely spatial (Option A) or purely temporal (Option B/C) series — a point late in one frame and a point early in the next frame become "adjacent" in the sequence despite having no real spatial or physiological adjacency. This consequence is not discussed anywhere in the paper (which only ever flattens one image, where the same boundary-adjacency artefact already exists row-to-row, but is presumably a known, accepted property of the method for images; whether it remains acceptable once a *temporal* boundary is introduced between frames is untested by the paper). |
| Information preserved / lost | Preserves *all* pixel data (like A) and *all* frames in one connected structure (like B, one graph per video) — but at the cost of conflating spatial and temporal adjacency (above), which is a real structural risk this document does not resolve. |
| How many HVGs? | Exactly **one per (patient, view)**, same count as Option B, but built from a much longer, spatio-temporally mixed sequence rather than a short, purely temporal one. |
| How HIM is computed | One HIM distance per (patient, view), same structure as Option B. |
| A4C / A2C handling | Same as Option B — one value per view, two per patient. |
| Patient-level vector | `[HIM(A4C), HIM(A2C)]`, same shape as Option B. |
| Computational implications | The most expensive option of all four: a sequence of length `N × H × W` (potentially tens of millions of points for `N` in the tens and frame dimensions in the hundreds), making both HVG construction and especially the Ipsen-Mikhailov spectral term extremely costly, likely prohibitively so without a substantial resolution/frame-count reduction first. |
| Leakage implications | Same as §9's general rules. |

### Summary of the comparison

No option is chosen here. Options B and D both produce the fewest, simplest HVGs (one per view) and
map most directly onto the paper's own one-HVG-per-sample classification procedure (§1, points 7–8)
without inventing an aggregation-across-many-HVGs step — but B requires inventing a per-frame
reduction scalar with no support in the paper, while D requires no such invented reduction but
produces an enormous, spatio-temporally mixed sequence with an adjacency-semantics question the paper
never had to answer. Option A stays closest to the paper's own per-image mechanism but has no basis
for its cross-frame aggregation, and discards temporal information at the graph-construction stage.
Option C is the most elaborate and the most clearly **not** paper-supported, being instead a reading
of the project's own separately authored methodology text (`CLAUDE.md`) that predates the Chavan
reference. None of A–D is preferred here on grounds of ease or expected accuracy, per the task's
explicit instruction; the comparison above is offered strictly on what each option is and is not
supported by, and what each would cost/preserve/lose.

## 5. Project intent vs. paper demonstration vs. conflict

**1. What the project explicitly intended** (`CLAUDE.md` §12/§19, `docs/02_research_methodology.md` §1, unchanged text, re-quoted for this revision):

> Frame Preprocessing & LV Sector Masking → Handcrafted Spatial Features (First-order & GLCM) →
> Temporal Feature Sequences → Horizontal Visibility Graph (HVG) → HIM Distance against Healthy
> Reference Graph → Classifier.

This remains CONFIRMED as the project's own committed statement of intent — it was written into
`CLAUDE.md` independently of, and (as far as this document can establish) prior to, the specific
identification of the Chavan et al. paper as the primary reference. It corresponds to Option C above.

**2. What the Chavan paper actually demonstrates** (§1 of this revision): image → flatten → HVG →
HIM (Hamming + Ipsen-Mikhailov, combined by the $d_{HIM}$ formula) → representative selection by
minimum pairwise-HIM sum within a class → nearest-representative classification by HIM distance. It
says nothing about handcrafted spatial features, nothing about temporal sequences of any kind (its
subject is a single static image), and nothing about combining multiple images per subject.

**3. Where they conflict:**

- **Pathway conflict**: the project's stated intent (Option C) inserts a handcrafted-feature
  reduction step between the image/frame and the HVG that the paper's own procedure does not use at
  all — the paper goes directly from image matrix to flattened vector (closer to Option A or D). If
  the Chavan paper is adopted as the *primary* methodological source (as this task instructs), then
  Option C's extra step is a project-specific elaboration beyond that source, not a continuation of
  it, and should be labelled as such rather than presented as paper-derived.
- **Classifier-role conflict**: the project's stated intent ends the HVG/HIM stage at "HIM Distance
  against Healthy Reference Graph → **Classifier**," implying (and Revision 1 proposed, by analogy to
  the Fundus branch) that the HIM distance is a **feature** that then feeds a separate, generic
  classifier (Decision Tree / Random Forest / SVM / KNN, per `src/classifiers/classifier_factory.py`,
  matching the Fundus branch's `StandardScaler → ANOVA → PCA → SMOTE → Classifier` pattern). The
  paper's own procedure (§1 points 7–8) is **not** that: it is a *complete, self-contained*
  nearest-representative decision rule computed directly from HIM distances, with no separate
  generic classifier stage at all. Whether the Echo branch is meant to (a) use HIM-distance(s) as
  feature(s) feeding the existing classifier-factory stage (matching Fundus/fusion architecture,
  Revision 1's proposed reading), or (b) reproduce the paper's own representative-based decision rule
  directly (matching the paper exactly, but architecturally different from every other branch of this
  project), is **NOT ESTABLISHED and is a genuine, high-priority conflict**, not merely a missing
  parameter.
- **A relevant, non-decisive precedent exists on the Fundus side**: `src/evaluation/ors_emd.py`
  ("Optimal Representative Selection via pairwise EMD," a supervisor-requested experiment reusing a
  *different* paper's pairwise-EMD/representative-selection idea, not Chavan et al., and using its
  own `D_intra`/`D_inter`/`D_composite = α·D_intra + (1-α)·(1-D_inter)` formula — not the same
  formula as Chavan et al.'s pairwise-sum-within-class rule) already implements **both** of the two
  resolutions above as separate, parallel experiments: "Experiment A" uses the representative-based
  distance directly as the decision rule (mirroring option (b) above), and "Experiment B" feeds the
  two distances-to-representatives as a 2-D feature vector into the frozen, unmodified classifier
  pipeline (mirroring option (a) above). This shows the project has already, once, resolved an
  analogous ambiguity for a *different* distance-based method by trying both rather than assuming
  one — it is offered here as evidence of a plausible resolution pattern for Echo, **not** as
  confirmation that the same dual-experiment approach is already decided for HVG/HIM.

## 6. Exact HVG construction — status after this revision

**CONFIRMED (conceptual, from the user-provided extraction, §1 point 4)**: an HVG connects two
points in a 1-D sequence when every value strictly between them (in sequence order) satisfies the
horizontal-visibility condition relative to both endpoints. **NOT ESTABLISHED**: the paper's own
exact inequality/notation for this condition was not reproduced to us, so no formula is stated here.
**NOT ESTABLISHED (Echo-specific)**: which of the four sequences in §4 (A–D) this construction rule
is meant to be applied to.

## 7. HIM equation — status after this revision

**CONFIRMED (FROM USER-PROVIDED EXTRACTION)**: $d_{HIM} = \frac{1}{\sqrt{1+\xi}}\sqrt{\xi \cdot
IM^2 + H^2}$. This is a genuine update from Revision 1, which had this combination step as entirely
NOT ESTABLISHED. **NOT ESTABLISHED**: the value or role of $\xi$ beyond "a relative-weighting
parameter" (whether it is fixed, tuned, or fold-dependent is not stated in the extraction); whether
$H$ and $IM$ are normalized before combination (their scales must be compatible for the formula to
behave sensibly, but no normalization step is given).

**Reconciliation flag (new in this revision)**: `configs/features/echo_temporal_him.yaml` (the
existing, uncommitted-to-code placeholder inspected in Revision 1) parameterizes the combination with
**two** weights, `alpha_hamming` and `beta_ipsen_mikhailov`, plus a separate `gamma_lorentzian`. The
now-confirmed paper formula uses **one** weighting parameter, $\xi$, and no separate gamma term in
the combination step itself (a Lorentzian kernel width could plausibly belong *inside* the IM term's
own spectral-density computation, consistent with `gamma_lorentzian`, but this is speculative and
not confirmed by anything in the extraction). **The config file's two-weight parameterization does
not match the paper's one-parameter formula, and this mismatch is unresolved** — either the config
predates knowledge of this paper and needs to be rewritten to match $\xi$ exactly, or the project
intends a generalization of the paper's formula that has not yet been written down anywhere. This is
a concrete item for §11.

## 8. Hamming component — status after this revision

**CONFIRMED**: it is the *local* component of $d_{HIM}$ (§1 point 5, §7's formula). **NOT
ESTABLISHED**: its closed-form definition — what structure of the two graphs it compares (adjacency
matrices, edge sets, degree sequences — nothing in the extraction specifies this), and how a scalar
$H$ is produced from that comparison.

## 9. Ipsen-Mikhailov component — status after this revision

**CONFIRMED**: it is the *global/spectral* component of $d_{HIM}$ (§1 point 5, §7's formula). **NOT
ESTABLISHED**: its closed-form definition (which spectral representation of each graph is used, and
how the two spectra are compared into a scalar $IM$) — nothing in the extraction specifies this, and
Revision 1's structural note that `gamma_lorentzian` is *consistent with* a Lorentzian
spectral-density kernel (a naming observation from the config file, not from the paper) remains only
a naming observation, not a confirmed formula.

## 10. Representative selection — status after this revision

**CONFIRMED (FROM USER-PROVIDED EXTRACTION, §1 points 7–8)**, reproduced in full in §1 above. This
was entirely unaddressed in Revision 1 (which only speculated, via the ORS-EMD precedent, that some
representative-selection role *might* be relevant). It is now a confirmed part of the paper's own
methodology, and — per §5 — its relationship to this project's separately stated "→ Classifier" intent
is the single most important unresolved architectural question in this document.

## 11. Healthy/reference graph — status after this revision

**Refines, does not resolve, Revision 1's §16(j) ambiguity.** The paper's representative-selection
procedure (§1 point 7) is explicit: the representative is **one specific training sample's own HVG**
(the one with minimum total pairwise HIM distance to its same-class peers) — **not** an averaged,
synthetic, "graph of graphs" prototype. This is new, useful information: it weighs *against* one of
Revision 1's two candidate readings of `reference_graph: "mean_healthy"` (the "single averaged
prototype graph" reading) and *toward* something closer to Fundus's own pattern of comparing against
a real population of individual reference samples — except that the paper's own procedure does not
average over that population's *distances* the way Fundus's EMD step does (CLAUDE.md §19: "computed
against the entire healthy reference population and averaged"); instead it picks a **single winning
sample** as the representative and compares every test case only to that one graph (and, in a
multi-class or multi-representative setting, to each class's own single representative). **Still NOT
ESTABLISHED**: whether the Echo branch should adopt the paper's single-representative-per-class
procedure exactly (a departure from the Fundus branch's own "compare to the whole pool, then average"
pattern), or adapt it toward the Fundus-style pooled-average pattern instead (a departure from the
paper). This is now a precise, answerable question rather than a vague naming ambiguity, and is
listed as a required decision in §14.

**IMPLEMENTATION STATUS (locked in a later turn):** the paper's single-representative-per-class
procedure (not the Fundus-style pooled-average pattern) has been adopted, implemented as
`src.feature_extraction.echo.healthy_reference.select_healthy_representative`. For each feature
channel, a healthy representative is selected from the Normal training graphs within each CV
training fold by minimizing the average pairwise HIM distance to the other Normal training graphs.
The selected representative is an actual training sample; no synthetic mean/averaged graph is
constructed. This resolves this section's "still not established" question for the per-channel
architecture this project ultimately adopted (§16/§4 Option C), in favor of the paper's own rule
applied once per feature channel rather than once per subject -- an explicit project adaptation
(see that module's own docstring), not a claim that Chavan et al. themselves perform per-channel,
multi-feature representative selection.

## 12. Number of HVGs — status after this revision

Directly determined by which of Options A–D (§4) is chosen: **1 per (patient, view)** under B or D,
**up to `N`** (the sampled-frame count) under A, or **up to `C`** (an undetermined channel count)
under C. Not reducible further without that choice.

## 13. First-order/GLCM role — status after this revision

**Downgraded from Revision 1.** First-order and GLCM features are **not** part of the Chavan et al.
paper's methodology at all (§1, §2). Their role in the Echo branch, if any, is now understood as
**project intent only** (`CLAUDE.md`, corresponding to Option C, §4), not as something the primary
HVG/HIM reference supports. If Option C is ultimately chosen, the dimensionality/aggregation
questions from Revision 1 (up to 7 first-order + up to 24 GLCM combinations per frame) remain exactly
as they were, still NOT ESTABLISHED. If Option A, B, or D is chosen instead, first-order/GLCM
features play **no role** in the HVG/HIM branch at all (they could still exist as a separate,
independent Echo feature block outside HVG/HIM, but that would be a different design question, not
addressed here).

## 14. Frame sampling — status after this revision

Unchanged from Revision 1/the preprocessing design as a preprocessing question (still REQUIRES
VALIDATION for the exact count `N`), but now additionally **option-dependent**: Option B needs `N`
values (one scalar per sampled frame); Option A needs `N` full frames; Option D needs `N` full frames
concatenated; Option C needs `N` values per feature channel. The *reconciliation* flagged in
Revision 1 between the preprocessing design's `N` and `configs/features/echo_temporal_him.yaml`'s
`interpolation_length: 50` remains open under every option.

## 15. Cardiac-cycle handling — status after this revision

Unchanged: still blocked by D7 (masks/cycle bounds not approved for preprocessing use), and still
carries the separate, previously flagged question of how many cardiac cycles a chosen window should
span, independent of D7's trustworthiness concern. Nothing in the Chavan paper bears on this, since
the paper has no temporal/cyclical subject matter at all.

## 16. A4C/A2C combination — status after this revision

Unchanged in its constraints (D1 label source, D4 both views used, the 2 A4C-only patients never
discarded or fabricated — `echo_preprocessing_design.md` §9, Revision 1 §11), but now the *shape* of
each view's contribution depends on the Option A–D choice (§4's per-option "A4C/A2C handling" and
"patient-level vector" rows). Options B and D each contribute exactly one scalar per view (simplest,
2-D total patient vector before any other Echo features); Options A and C contribute more values per
view, with counts still undetermined.

**DECISION (locked in a later turn):** for the implemented Option C pathway (`C = 31` per view, see
the Option C table's update note above), the A4C/A2C combination is now settled as **direct
concatenation** of the two views' 31-D vectors into one 62-D patient-level vector. This is a newly
approved project methodology decision, not something any source in this document previously
established -- see §18 for the full specification, cohort accounting, and the explicit distinction
between this new decision and the previously-confirmed repository facts it builds on.

## 17. Leakage safety — unchanged, restated briefly

All of Revision 1 §13's points stand unchanged: patient is the unit; A4C+A2C of one patient never
split across folds; duplicate groups never split; the healthy-reference (or representative, per §11
above) must be built/selected from training-fold Normal (A4C-labelled, D1) patients only, mirroring
`FundusHealthyReferenceManager`'s fold-scoped, Normal-only, no-synthetic-fallback construction; the
filename flag and masks/cycle bounds stay excluded from this computation per D6/D7. The only addition
from this revision: whichever Option A–D is chosen, and whichever of §5's two classifier-role
readings is chosen, the *representative-selection* step (§1 point 7, §10) is itself a
leakage-sensitive fitting step (it selects a specific training sample) and must therefore be
performed **strictly inside each fold's training set**, exactly like `FundusHealthyReferenceManager`
and the Fundus branch's PCA/ANOVA/SMOTE steps — this is a natural extension of the existing rule, not
a new principle, but is stated explicitly here because §1 point 7 introduces a *fitting* step
(picking one specific sample) that Revision 1's document did not yet have concrete grounds to name.

## 18. Patient-Level A4C+A2C Feature Representation (DECISION, locked in a later turn)

This section records the approved Echo patient-level representation methodology. Per §16's
distinction, the items below split into **previously established repository facts** (already
confirmed elsewhere in this document or in `echo_preprocessing_design.md`) and the **newly approved
decision** that this section adds on top of them. No source in this repository previously specified
"62-D concatenation" as the Echo representation -- that is stated explicitly so this section is not
mistaken for a pre-existing specification.

**Previously established facts this decision builds on:**
- Patient is the statistical/evaluation unit; view is not an independent sampling unit
  (`echo_preprocessing_design.md` §3).
- Each available view independently produces a 31-dimensional HIM feature vector via the existing,
  unmodified `src.feature_extraction.echo.view_feature_vector.compute_patient_view_him_features`
  (7 first-order + 24 GLCM channels, in `frame_features.py`'s own channel order).
- D4: both A4C and A2C are required; the 2 A4C-only patients (`ES000026`, `ES000130`) must never be
  discarded, zero-filled, duplicated, or fabricated (`echo_preprocessing_design.md` §9, D4).
- The Fundus branch's `MISSING_REQUIRED_VIEW` precedent: a patient missing a structurally required
  input is retained in the manifest with an explicit typed status, and excluded only from the
  specific downstream representation/training run that requires the missing input (`CLAUDE.md` §12).

**Newly approved decision (not previously specified anywhere in this repository):**
- For patients with **both** A4C and A2C: the A4C 31-D vector and the A2C 31-D vector are combined
  by **direct concatenation** into one 62-dimensional patient-level Echo feature vector.
  - Dimensions 1-31: A4C HIM features, in the existing per-view feature ordering (unchanged from
    `view_feature_vector.py`'s own `feature_names` order).
  - Dimensions 32-62: A2C HIM features, in the same per-view feature ordering.
  - No averaging, pooling, summation, cross-view normalization, or other combination is applied --
    the two 31-D vectors are placed side by side, unmodified.
- Only patients with a genuine representation for **both** views enter this 62-D two-view matrix.
- `ES000026` and `ES000130` (A4C-only) are **retained in the Echo dataset/patient manifest and audit
  records** exactly as before, but are **excluded from the two-view 62-D feature matrix**, because a
  genuine A2C representation does not exist for them -- not because they are removed from the
  dataset. No zero-fill, no A4C-into-A2C duplication, no fabricated A2C vector, and no imputation of
  any kind is used for these 2 patients. This mirrors the Fundus `MISSING_REQUIRED_VIEW` precedent
  cited above, applied here to the Echo two-view representation specifically.
- Precise terminology: these 2 patients are described as **"excluded from the two-view 62-D feature
  matrix while retained in the Echo dataset manifest,"** never as "removed from the dataset."
- The 30 TAU-extension patients (main A4C present; A2C only as a TAU clip) are likewise excluded from
  the primary two-view matrix and retained in the manifest. TAU A2C clips are never used as a main
  A2C view and are never mixed into the primary cohort (D5).

**Resulting cohort accounting:**

| Quantity | Count |
|---|---|
| Total HMC-QU Echo patients (manifest) | 162 |
| Patients with a main A4C video | 162 |
| Patients with a main A2C video (`HMC-QU/A2C`) | 130 |
| Patients with BOTH main A4C and main A2C | 130 |
| A4C-only patients, no A2C of any kind (`ES000026`, `ES000130`) | 2 |
| TAU-extension patients (A2C exists only as a `HMC-QU-TAU/2CH_Extension` clip; no main A2C) | 30 |
| Primary two-view 62-D classifier cohort | **130** (130 x 62 matrix) |

**Correction (later turn, supersedes the 160 figure previously stated in this table):** the manifest's
`a2c_available` flag is true for 160 patients because it counts the 30 TAU-extension A2C clips
(`a2c_tau_extension = True`) in addition to the 130 main A2C clips. The 30 TAU patients have no main
A2C, and by D5 TAU stays separate from the primary cohort and is never treated as a main A2C, so
160 = 130 + 30 is **not** the primary two-view cohort. The primary two-view cohort is defined as:
patients where a main A4C video exists AND a main A2C video exists (main A2C =
`a2c_available AND NOT a2c_tau_extension`), i.e. 130 patients. The 32 remaining patients (2 A4C-only
plus 30 TAU-extension patients) are excluded from this matrix only and stay in the manifest.

This is a **feature-representation eligibility rule** for the two-view 62-D matrix specifically -- it
does not delete, relabel, or otherwise alter any patient's presence in the Echo patient manifest,
audit reports, or any future A4C-only or TAU analysis.

**Downstream pipeline (unchanged):** the 62-D vector is simply the input feature representation
consumed by the existing, unmodified classical-ML chain already used for Fundus: `StandardScaler ->
ANOVA SelectKBest -> PCA (0.95) -> SMOTE -> classifier`. No change to that chain's implementation is
implied or required by this decision.

**Out of scope / unaffected by this decision:** the Fundus+Echo multimodal fusion design
(`CLAUDE.md` §5, §14) uses distribution-level Optimal Transport rather than direct patient-level
Fundus/Echo pairing, and is unaffected by this section -- this decision concerns only the HMC-QU
Echo branch's own patient-level representation, not fusion with Fundus.

---

## Final summary

### A. Confirmed from Chavan et al. (per user-provided extraction; no source file independently verified)
- Image → matrix → flattened 1-D vector → HVG, for a single static image.
- HVG connects two sequence points when intermediate values satisfy a horizontal-visibility
  condition (exact inequality not reproduced to us).
- HIM combines a local Hamming term $H$ and a global/spectral Ipsen-Mikhailov term $IM$ via
  $d_{HIM} = \frac{1}{\sqrt{1+\xi}}\sqrt{\xi\, IM^2 + H^2}$ (exact definitions of $H$, $IM$, and
  $\xi$'s value/role not given).
- Representative selection: per class, build HVGs for training samples, compute pairwise HIM
  distances, pick the minimum total/column-sum-distance sample as the class representative.
- Classification: compare a test sample's HVG to each class representative by HIM distance; smaller
  distance wins. This is a complete, self-contained decision rule, not a feature-extraction step
  alone.
- The paper's subject is static chest radiographs; it contains no video, frame, or temporal-sequence
  concept.

### B. Confirmed from our project
- `CLAUDE.md`/`docs/02_research_methodology.md`'s own stated Echo pipeline order: Frame
  Preprocessing & LV Sector Masking → First-order/GLCM handcrafted features → Temporal Feature
  Sequences → HVG → HIM Distance against Healthy Reference Graph → Classifier.
- `configs/features/echo_temporal_him.yaml`'s parameter names (`alpha_hamming`,
  `beta_ipsen_mikhailov`, `gamma_lorentzian`, `reference_graph: "mean_healthy"`,
  `interpolation_length: 50`) as evidence of prior (pre-Chavan-identification) intent.
- The Fundus branch's fold-scoped, Normal-only, training-fold-only healthy-reference pattern
  (`FundusHealthyReferenceManager`), which any Echo reference/representative construction must
  mirror for leakage safety.
- The Fundus branch's own precedent for trying *both* a direct distance-based decision rule and a
  distance-as-feature-vector approach in parallel (`src/evaluation/ors_emd.py`, a different paper's
  method, not Chavan et al.) — offered as a relevant pattern, not a decision.
- D1–D9 (patient-level label rule, duplicate handling, view usage, TAU, filename flag, masks/cycle
  bounds, outliers, git-ignore), all unchanged and not re-opened by this document.
- §18's A4C+A2C 62-D concatenation decision (`CLAUDE.md` Decision 009) -- a newly approved project
  decision, not a pre-existing repository fact, recorded here for completeness.

### C. Conflict between the two
- **Pathway conflict**: the project's stated intent inserts a handcrafted-feature step between frame
  and HVG that the paper's own procedure does not use — the paper flattens the image directly.
- **Classifier-role conflict**: the project's stated intent treats the HIM distance as a feature
  feeding a separate generic classifier (matching the Fundus/fusion architecture); the paper's own
  procedure is itself a complete nearest-representative classifier, with no separate generic-
  classifier stage.
- **Parameterization mismatch**: the project's own config file weights $H$ and $IM$ with two separate
  parameters (`alpha_hamming`, `beta_ipsen_mikhailov`) plus a `gamma_lorentzian`; the now-confirmed
  paper formula uses a single weighting parameter $\xi$ and no separate gamma term in the combination
  itself.
- **Reference-graph semantics mismatch**: the config's `reference_graph: "mean_healthy"` naming
  suggests an averaged/prototype graph; the paper's actual procedure selects a single real training
  sample as the representative, never an averaged synthetic graph.

### D. Echo-specific decisions still required
1. Which of Options A–D (§4) converts an Echo video into the 1-D sequence HVG is built from.
2. Whether the Echo branch reproduces the paper's own representative-based nearest-distance
   classifier directly, or uses HIM distance(s) as feature(s) feeding the existing classifier-factory
   stage (or, per the Fundus/ORS-EMD precedent, evaluates both as parallel experiments).
3. Whether the project's config-file two-weight ($\alpha$, $\beta$, $\gamma$) parameterization is
   rewritten to match the paper's confirmed one-parameter ($\xi$) formula, or whether a deliberate,
   documented generalization is intended.
4. Whether the "healthy reference" for HIM comparison is a single selected representative sample (as
   in the paper) or a pooled/averaged reference (as in the Fundus branch's EMD pattern) — and, if the
   former, how it is chosen when there are two classes as in this project (Normal/Abnormal) rather
   than the paper's own class structure (not specified in the extraction).
5. Whether first-order/GLCM handcrafted features have any role in the Echo branch at all once the
   primary reference is understood to not use them (they may still be retained as a separate,
   independent Echo feature block outside the HVG/HIM branch — a different design question).
6. The still-open preprocessing-side items carried over unresolved: frame-sampling count `N` and its
   reconciliation with `interpolation_length: 50`, cardiac-cycle handling (blocked by D7), and the
   LV-sector-masking-vs-D7 conflict already flagged in Revision 1 §16(i) (unaffected by this
   revision, since the paper does not speak to ROI/masking at all).

### E. Recommended question(s) to ask the supervisor before implementation
1. Is a full copy of the Chavan et al. paper (PDF/text) available to add to the repository, so the
   exact HVG horizontal-visibility inequality and the closed-form Hamming/Ipsen-Mikhailov
   definitions can be transcribed into `docs/12_references.md` and verified directly, rather than
   worked from a summary?
2. For Echo video specifically: does the supervisor/thesis intend the HVG/HIM branch to mirror the
   paper's video-free, single-image procedure as literally as possible (favoring Option B or D in
   §4), or is the handcrafted-feature-temporal-sequence pathway already in `CLAUDE.md` (Option C) the
   intended, deliberate Echo-specific extension, independent of whether the paper itself supports it?
3. Is the Echo branch meant to use the paper's own representative-based nearest-HIM-distance
   classification rule as the actual classifier (departing from the Fundus/fusion architecture's
   generic-classifier pattern), or is HIM distance meant only as an engineered feature feeding the
   same classical-ML classifier stage used elsewhere in the project?
4. Does the paper (or the source the supervisor intends) specify closed-form definitions for $H$ and
   $IM$ and a value or fitting rule for $\xi$, and do those match, or should replace,
   `configs/features/echo_temporal_him.yaml`'s current `alpha_hamming`/`beta_ipsen_mikhailov`/
   `gamma_lorentzian` parameterization?
5. Does the "healthy reference" concept for Echo follow the paper's single-representative-sample
   selection procedure, or the Fundus branch's pooled/averaged-distance pattern — and if the former,
   how should representative selection be scoped given only two classes (Normal/Abnormal) rather than
   the paper's own (unspecified in the extraction) class structure?

---

**No code was written or modified while producing this revision. The Echo pipeline was not run, no
video was decoded, no feature was computed, no split was created, and no Fundus or preprocessing file
was touched. Nothing was committed or pushed.**
