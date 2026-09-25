# Echo Preprocessing Design

Design only. Nothing in this document has been implemented: no video was decoded for the
processed dataset, no frame was extracted or saved, no feature was computed, no split was
created, and no Fundus file was touched. `src/preprocessing/echo/`, `src/pipelines/echo_pipeline.py`
and `configs/echo.yaml` remain placeholders after this document. The only repository change made
alongside this document is a `.gitignore` entry for the raw HMC-QU folder (D9, see §12).

Basis: `docs/echo_dataset_audit.md`, `docs/echo_patient_manifest_report.md`,
`docs/echo_label_rule_analysis.md`, `outputs/reports/echo_hmcqu/patient_manifest.csv`, the frozen
Fundus code (`src/preprocessing/fundus/fundus_pipeline.py`, `configs/preprocessing/fundus_prep.yaml`),
and the existing Echo placeholders (`configs/preprocessing/echo_prep.yaml`,
`configs/features/echo_frame_features.yaml`, `configs/features/echo_temporal_him.yaml`,
`src/preprocessing/echo/README.md`). The two Echo config files pre-date this dataset (they assume
DICOM cine input, 256×256, bilateral filtering) and are treated here only as prior art, not as a
starting point — see §13. `opencv-python` is not installed in the active environment, so no frame
was decoded while writing this document; every overlay/crop claim below is therefore inherited from
the audit's already-decoded-frame findings (`echo_dataset_audit.md` §3) and is marked accordingly.

Approved decisions this design follows (from the prior turn): D1 A4C label = patient target; D2
duplicates flagged, never merged/deleted/split apart; D3 patient-level, duplicate-aware splitting
(splitter itself not built here); D4 both A4C and A2C used, 2 A4C-only patients kept; D5 TAU kept
separate, not mixed into the main cohort; D6 filename flag never a feature; D7 masks/cycle bounds
not used for preprocessing yet, metadata kept; D8 outliers retained with a quality flag; D9 raw
dataset git-ignored.

**Amendment (later turn, after the frame-feature-extraction stage was implemented and its own
intensity-range dependency investigated): the §6 step 5 / §13 normalization method, left as
`REQUIRES VALIDATION` when this document was first written, is now CONFIRMED — see §6 step 5 and
§13 below. Nothing else in this document changed.**

---

## 1. Objective

**PROPOSED.** Design (not build) a preprocessing stage that turns the 322 raw HMC-QU AVI videos
(162 patients) into a documented, patient-level, leakage-safe intermediate representation suitable
for the future Echo feature-extraction stage (first-order + GLCM spatial features, HVG/HIM temporal
features — both still placeholders). The stage's output is decided here only as a *contract*
(§11): what fields and structure the output will have. It does not decide model features,
splits, or training.

## 2. Raw Echo data structure

**CONFIRMED** (from the audit and manifest, re-stated for this document):

```
Patient (ES000<n>, 162 total)
 ├── A4C video   (162/162 patients; one video each; folder HMC-QU/A4C)
 └── A2C video   (160/162 patients; one video each; folder HMC-QU/A2C or HMC-QU-TAU/2CH_Extension)
```

- 2 patients (`ES000026`, `ES000130`) have A4C only. 0 patients have A2C only.
- Each video is a short uncompressed (mostly) grayscale-content AVI, ~13–136 frames, ~30 fps (one
  60 fps outlier), resolution predominantly 636×422 or 636×434 (4 outliers otherwise).
- Labels are six wall-segment labels per video (`MI`/`non-MI`), collapsed to one video-level label
  by the verified rule "MI if any segment is MI". A4C's video-level label is, by D1, the patient
  label.
- 30 of the 160 A2C videos are the TAU extension, which by D5 must stay identifiable and separate.
- 4 patient-ID pairs are byte-identical duplicate content (`ES000089`≡`ES000174`,
  `ES000080`≡`ES000178`, `ES000072`≡`ES000196`, and `ES000059`'s own two view-files); by D2 these
  stay in the data, flagged, and must never straddle a split.
- 109 A4C videos (of 162) have a `.mat` LV segmentation mask; A2C has none. By D7, not used yet.

## 3. Patient-level unit

**CONFIRMED** design principle; **PROPOSED** hierarchy names.

The eventual prediction target is per patient (D1: A4C label). The natural sampling/statistical
unit for any leakage-sensitive step (fold splitting, reference-population construction, parameter
fitting) is therefore the **patient**, exactly as in the Fundus pipeline, which splits and builds
its healthy reference at `patient_id` (CLAUDE.md §21–22; `fundus_pipeline.py`'s per-patient manifest
row). Frames are **not** independent samples: they come from a handful of videos per patient (at
most 2), each video is one continuous, highly autocorrelated cardiac-cycle recording, so frames
within a video and videos within a patient are correlated observations, not i.i.d. draws. Treating
frames as independent rows would let information about a patient (e.g. imaging device, HR text,
motion pattern) leak between what should be independent train/validation samples even if patient
IDs were kept apart at the video level.

Hierarchy for this design:

```
patient (unit of labelling, splitting, evaluation)
 └── view (A4C | A2C — unit of "which anatomical window", not a sampling unit on its own)
      └── video (unit of raw acquisition; ≤1 video per view per patient in this dataset)
           └── frame (unit of pixel data; many frames per video, NOT treated as independent samples)
```

Consequence for design: any frame-sampling method (§4) must ultimately produce **one
representation per (patient, view)** — or an explicitly ordered/aggregated sequence per
(patient, view) — never a flat pool of frames labelled with the patient's label and then shuffled
across patients or folds. The eventual patient-level feature vector is an aggregation over the
frames/videos belonging to that patient (mirroring the Fundus 12-D vector being an aggregation over
4 views, not over raw pixels).

## 4. Video reading

**PROPOSED**, pending implementation-time confirmation once `opencv-python` is installed in the
active environment (it is already a declared dependency in `requirements.txt` and was used, in a
scratch environment, for the audit and manifest).

| Aspect | Proposal | Basis |
|---|---|---|
| Supported format | `.avi` only, RIFF container, as found (`uncompressed DIB/BI_RGB` for 322/323 and one `MJPG`) | Every file in the dataset is one of these two; the reader must handle both (OpenCV/`VideoCapture` reads both transparently) rather than assuming raw DIB only |
| Resolution handling | Read at native resolution first; resizing is a later, separate step (§6), not part of reading | Keeps the read step lossless and testable in isolation; four videos deviate from the 636×422/434 majority (974×604, 1024×768×2, 800×600) |
| FPS handling | Read and record the header FPS per video; do **not** resample or drop frames to force a common FPS at read time | 30 fps is near-universal (321/322) but one video is 60 fps; forcing FPS equality at the reader is a modelling choice about "temporal density", not a reading concern, so it belongs with sampling (§5), not here |
| Frame decoding | Decode every frame with `cv2.VideoCapture.read()` (as the audit did, 322/322 videos, 0 decode failures), verify `decoded_frame_count == header_frame_count` as a QC check | Matches the audit's already-verified method, so this is a known-safe read path |
| Grayscale vs RGB | Decode as returned (3-channel BGR/uint8); grayscale conversion is a spatial-preprocessing decision (§6), not a reading decision, because the burned-in overlays (ECG trace, HR text) are colour-coded and a premature grayscale conversion could destroy the one cue that would let an overlay-exclusion step distinguish overlay pixels from anatomy (§7) | Audit §3: overlays are "coloured burned-in overlays" on an otherwise greyscale image; converting to grayscale at read time forecloses that option |
| Variable frame count | Record `decoded_frames` per video (13–136 observed); do not pad/truncate at read time | Padding/truncation is a sampling decision (§5); the reader's job is to report what is actually there |
| Video vs frame-sequence storage internally | Videos are **not** re-encoded or re-saved as videos in the processed dataset. Frame extraction happens once, in memory, per video, feeding directly into spatial preprocessing (§6) and sampling (§5); only the **sampled, spatially-preprocessed frames** (not the raw video) are persisted to `datasets/processed/echo/` | Matches the Fundus convention of persisting only the processed image, not the raw file, and avoids re-storing ~14 GB of raw uncompressed video a second time |

**REQUIRES VALIDATION:** whether `cv2.VideoCapture` on the target implementation machine decodes
the one `MJPG`-codec video and the 60 fps / non-standard-resolution outliers identically to how the
audit's scratch environment did (same frame counts, no color-space surprises) — the audit already
did this once successfully, but it should be re-verified when the real reader is implemented and
run in the project's own environment.

## 5. Frame sampling

**PROPOSED**, with an explicit constraint from D7: cycle bounds (`Reference Frame`/`End of Cycle`)
are **not approved for use** yet, so sampling must not assume they are correct, 1-based, or
consistently defined (the audit found the same physical content annotated with different cycle
bounds for the `ES000059` duplicate and for DUP02, and could not confirm the indexing base — see
`echo_dataset_audit.md` §8, §13.7-8).

Options considered:

| Option | Description | Assessment |
|---|---|---|
| All frames | Keep every decoded frame as a separate sample | Rejected as the *sampling* unit (not as a decoding step, which already reads all frames): reintroduces the frame-independence problem of §3, and mixes videos of 13–136 frames into wildly different sample counts per patient with no cardiac-phase alignment across frames |
| One representative frame (e.g. first, middle, or max-sharpness) | Reduce each video to a single frame | Rejected as the primary method: a single still discards the wall-motion information that is the entire clinical rationale for echocardiography (CLAUDE.md §6: "temporal feature sequences", HVG/HIM design). It would also make the future temporal (HVG/HIM) branch impossible without re-deciding sampling later. Usable only as a QC/visual-validation artifact (§14), not as the modelling representation |
| Cardiac-cycle-based sampling (using `Reference Frame`/`End of Cycle`) | Use the sheet's annotated cycle window | **Rejected for now per D7.** The cycle bounds are unverified: indexing base is unconfirmed, and the two known cases of identical video content with different cycle annotations (`ES000059`, DUP02) show the annotation is not even internally consistent for identical pixels. Using it now would silently encode an unapproved assumption into the pipeline |
| Fixed number of frames, uniformly sampled across the **whole decoded video** | Resample every video (regardless of its native frame count, 13–136) to a fixed count `N`, e.g. by uniform-stride or linear-index selection across `[0, decoded_frames-1]` | **Recommended direction.** Does not depend on cycle metadata (satisfies D7). Produces a fixed-length temporal sequence per (patient, view), which is required by the already-configured temporal design (`echo_temporal_him.yaml`'s `interpolation_length: 50`, itself a placeholder needing re-justification, not reused blindly here) |
| Uniform temporal sampling by time (fps-aware) rather than by frame-index | Sample at a fixed real-time interval, converting via each video's own header FPS | More physiologically faithful than index-uniform sampling *if* FPS metadata is trustworthy, but only one video departs from 30 fps (the 60 fps outlier), so the practical difference is small and adds a dependency on the header-FPS field being accurate, which has not been independently verified beyond the audit's single MJPG-video check |

**Recommended (PROPOSED, not implemented): whole-video, index-uniform fixed-count frame
sampling.** Concretely: for a video with `F` decoded frames and a configured `N`, take `N`
frames at indices `round(i * (F-1) / (N-1))` for `i = 0..N-1` (or `N = F` fallback when `F < N`,
flagged rather than padded — see §8). This is chosen because:

1. It requires no unverified metadata (D7-compliant) — only the frame count already produced by
   decoding, which the audit independently confirmed for all 322 videos.
2. It spans the *entire* recorded video rather than an arbitrary sub-window, so it cannot
   systematically miss a wall-motion abnormality that happens to fall outside a mis-annotated
   cycle window.
3. It gives every (patient, view) a fixed-length sequence, which both a first-order/GLCM per-frame
   feature stage and a later HVG/HIM temporal-graph stage need as a precondition, without deciding
   those stages' internals here.
4. It is not chosen "because it's easy" — the all-frames and single-frame alternatives were both
   considered and rejected above on scientific grounds (independence and information-loss,
   respectively), not on convenience.

**REQUIRES VALIDATION:** the exact value of `N` (frame count). It must be small enough to be
smaller than the shortest video (13 frames) or the shortest-video case must get an explicit
policy (§8), and it should be visually checked (§14) against a range of videos to confirm uniform
sampling still captures at least one full-looking cardiac cycle for the shortest videos before a
final number is fixed. Nothing here fixes `N`.

## 6. Spatial preprocessing

**PROPOSED**, deliberately *not* copied from the Fundus 7-stage pipeline (`fundus_pipeline.py`),
because Echo images differ from fundus images in every relevant respect:

| Fundus property | Echo property | Consequence |
|---|---|---|
| Circular retinal FOV against a black background, one still image | Wedge/sector-shaped ultrasound beam against a black background, *inside a video* | Fundus's contour-based circular crop (`crop_retinal_fov`) is the wrong shape for Echo; Echo needs a sector/cone-aware crop, not reused code |
| No burned-in text | ECG trace, HR text, depth-scale ticks burned into the pixels (audit §3, §10 R8) | Needs an overlay-handling step Fundus has no equivalent of (§7) |
| Green channel carries the vascular signal (justifies green-channel isolation) | Content is greyscale ultrasound (0.07–0.46% median coloured pixels — overlays only); there is no green-channel vascular rationale | Green-channel isolation is a Fundus-specific, literature-justified step (CLAUDE.md §19) that does **not** transfer; Echo grayscale conversion should use a standard luminance/greyscale conversion of the *anatomy* region, not a raw-channel pick |
| Fixed single-image CLAHE + Z-score, no temporal dimension | Per-frame appearance should stay temporally consistent within a sequence | Any contrast enhancement must be parameterized once per video (or per patient) and applied identically to every sampled frame of that video, not independently re-equalized frame-by-frame, to avoid manufacturing apparent motion/flicker from independent per-frame CLAHE |

Proposed sequence (each step marked separately):

1. **Sector/display-region isolation** — REQUIRES VALIDATION. The audit did not measure where the
   active ultrasound sector sits within the frame for a representative sample; `configs/preprocessing/echo_prep.yaml`'s existing `masking.crop_box: null  # auto-detected` is aspirational, not
   verified. Before implementation, a small set of representative frames (§14) must be visually
   inspected to determine whether a fixed crop box is safe across the dataset or whether per-video
   auto-detection (e.g. by thresholding the non-black beam region) is required, given at least 4
   distinct resolution classes and an MJPG outlier.
2. **Resize to a fixed target size** — PROPOSED, size REQUIRES VALIDATION. Aspect ratio should be
   **preserved with padding**, not stretched, because the sector shape and any downstream shape
   descriptors (GLCM, HVG on frame statistics) are sensitive to anisotropic scaling; stretching a
   636×422 sector to a square would distort it disproportionately versus a 1024×768 outlier.
   Padding colour should be black (matching the existing dark background) to avoid inventing new
   intensity structure.
3. **Grayscale conversion** — PROPOSED (standard luminance conversion, e.g. `cv2.COLOR_BGR2GRAY`),
   applied *after* overlay handling (§7) is at least flagged, because overlay colour (green ECG,
   yellow ticks) is currently the only cue that lets colour-based overlay detection work; converting
   to grayscale first would erase that cue permanently.
4. **Denoising** — PROPOSED as optional/config-gated, not mandatory. Ultrasound speckle is itself
   sometimes diagnostically relevant texture (GLCM features are speckle-sensitive by design per
   `echo_frame_features.yaml`); a strong denoise filter (e.g. the existing `echo_prep.yaml`'s
   bilateral filter proposal) could suppress the very texture the feature-extraction stage is meant
   to measure. REQUIRES VALIDATION against the feature-extraction design once that stage is
   designed (out of scope here).
5. **Intensity normalization** — **CONFIRMED (locked in a later turn, after the frame-feature-
   extraction stage's own intensity-range dependency was investigated and resolved):
   min-max normalization, per-frame or per-video (a purely intra-sample statistic — that sample's
   own minimum and maximum pixel value over the *sector region only*, excluding padding), rescaling
   to a fixed output range of exactly `[0, 1]`. Z-score normalization is explicitly NOT used.** This
   needs no cross-patient or training-fold-scoped statistic at all (min/max are computed from that
   single frame/video's own pixels only, never from any other patient's data), so it does not raise
   the Fundus-style leakage question a population-level statistic would (see §15 item 6, now
   resolved on this same basis). Downstream, `src/feature_extraction/echo/frame_features.py` and the
   Echo handcrafted-feature histogram/GLCM binning consume this fixed `[0, 1]` range directly (never
   an adaptive per-frame range) — see `configs/features/echo_frame_features.yaml`.

Explicitly **not** proposed: circular/contour-based crop (wrong geometry for Echo), green-channel
isolation (no vascular rationale in Echo), CLAHE reused verbatim from Fundus config values (Echo's
clip limit/tile grid would need its own justification if CLAHE is used at all — not decided here).

## 7. Overlay handling

**PROPOSED process, REQUIRES VALIDATION for exact coordinates.**

What is confirmed (from the audit, already-decoded frames): burned-in overlays exist — a green ECG
trace along the bottom, yellow depth-scale ticks/markers, and text (e.g. "HR") — and the fraction of
strongly-coloured pixels in the first frame of each video ranges 0.07%–38% (median 0.46%) across all
322 videos. Whether the 38%-outlier case is a genuine colour region (e.g. Doppler) or a large text
overlay was **not** visually reviewed in the audit and is unresolved.

Because exact overlay geometry was not measured (no frame coordinates were recorded, only an
aggregate coloured-pixel percentage), this design does **not** propose fixed pixel crop coordinates.
Instead:

1. Overlays must **not** be removed by an unverified, blind, fixed rectangular crop applied to every
   video, because resolution varies across at least 4 classes (636×422, 636×434, 974×604, 1024×768,
   800×600) and a single fixed box would misalign on the non-standard-resolution outliers (§8, §10).
2. Proposed detection approach (to be visually confirmed, §14): identify overlay pixels by their
   distinctive **colour** (green ECG trace, yellow ticks) via HSV-range thresholding *before* any
   grayscale conversion (§6 step 3), rather than by position, since colour is a more resolution-
   independent cue than a fixed box. Where colour cannot separate an overlay from anatomy (e.g. white
   HR text on a dark background, or the ambiguous 38%-coloured video), the frame must be flagged for
   manual review rather than silently masked.
3. Any detected overlay region should be **masked out of feature computation, not deleted from the
   frame/image** (e.g. tracked as an exclusion mask alongside the frame, mirroring how the existing
   mask files store `predicted` arrays), so that spatial statistics (GLCM, first-order stats) can
   exclude those pixels without needing a second cropped copy of the image and without risking
   removal of adjacent cardiac anatomy that a rectangular crop might also cut into.
4. The ECG trace specifically sits *outside* the ultrasound sector in typical Philips/GE-style echo
   captures, so sector-region isolation (§6 step 1) may already exclude most of it as a side effect;
   this must be checked, not assumed, once representative frames are inspected.
5. **REQUIRES VALIDATION before implementation**: (a) exact HSV thresholds for the green/yellow
   overlay colours on this dataset's frames; (b) whether a colour-based mask reliably separates
   overlay from anatomy across the resolution classes and the 38%-outlier video; (c) whether any
   overlay pixels fall *inside* the sector region (would not be removed by sector cropping alone).

## 8. Quality control

**PROPOSED**: flag-first, exclude-never-silently, mirroring the Fundus pipeline's manifest-based
policy (`MISSING_REQUIRED_VIEW`, `MISSING_FOLDER` etc. recorded, not silently dropped).

| Check | Trigger | Action |
|---|---|---|
| Unreadable video | `cv2.VideoCapture` fails to open or read any frame | Flag `UNREADABLE`; exclude from processing (only an *objective*, binary criterion — an unreadable file cannot be processed at all) |
| Empty video | 0 decoded frames | Flag `EMPTY`; exclude (same justification: nothing to sample from) |
| Abnormal frame dimensions | Resolution outside the dataset's dominant set (636×422/636×434); currently 4 known outlier videos | Flag `NONSTANDARD_RESOLUTION`; **retain** (per D8) |
| Abnormal FPS | ≠ 30 fps; currently 1 known outlier (60 fps) | Flag `NONSTANDARD_FPS`; **retain** (per D8) |
| Black / near-black frames | Frame mean intensity below a to-be-set threshold, or `max == 0` | Flag `BLACK_FRAME_<n>`; retain the video, exclude only the specific frame from sampling if it is fully black (objective criterion: a fully black frame carries no information) — threshold for "near-black" REQUIRES VALIDATION |
| Duplicate frames within a video | Consecutive decoded frames identical or near-identical (frozen frame) | Flag `FROZEN_FRAME_RUN`; do not exclude automatically — could reflect genuine diastasis (near-motionless phase), not a capture fault; review only |
| Extremely short video | Frame count far below the sampling target `N` (§5) | Flag `SHORT_VIDEO`; if `F < N`, do not pad with fabricated frames — either reduce the effective sample count for that video (retain all `F` frames) or exclude, with the choice **left open here** pending the `N` decision |
| Unusual aspect ratio | Width:height departing from the dominant ~1.5:1 | Flag `UNUSUAL_ASPECT`; retain, informs §6 step 1/2 design |
| Known outlier videos (the 4 from the audit) | Patient/video ID match | Flag `AUDIT_OUTLIER`; **retain, with quality flag** (per D8, already the audit's disposition — `outlier_video_check.csv` confirms all 4 are fully decodable with no corruption evidence) |
| Duplicate-group membership | `dup_group_id` present in manifest | Flag `DUPLICATE_CONTENT`; **never** a reason to exclude a patient — only a constraint carried into future splitting (D2/D3, not implemented here) |

Nothing above proposes silently dropping a patient. Only two checks (unreadable, empty) are proposed
as *automatic* exclusions, and both are objective, binary, and already known not to occur in this
dataset (the audit found 0/322 unreadable and 0/322 empty) — they exist as a safety net for future
dataset updates, not because any current video needs excluding.

## 9. A4C / A2C handling

**PROPOSED**, directly implementing D1/D4:

- **A4C is the label-bearing view** (D1): every patient's target comes from the A4C video-level
  label alone. This applies to all 162 patients, since 162/162 have an A4C video.
- **A2C is an additional input view**, available for 160/162 patients (D4). It is processed with the
  same pipeline (§4–§8) as A4C — there is no basis in the audit for a view-specific preprocessing
  difference beyond the segment-label columns, which are not part of preprocessing.
- **The 2 A4C-only patients (`ES000026`, `ES000130`) are kept** (D4 explicit instruction not to
  discard them). Their record simply has no A2C representation. This must be an explicit, typed
  "missing" state in the output contract (§11: `a2c_available = false`), never a zero-filled or
  duplicated array standing in for A2C — the task explicitly forbids duplicating A4C into a fake A2C
  slot, and fabricating an A2C representation would inject non-existent evidence into the record.
- **Representation options for combining views** (not decided or implemented; left for the
  feature-extraction design stage):
  - *A4C-only features*: uses all 162 patients, matches the label source exactly, but discards the
    A2C video and its 6 additional annotated segments entirely.
  - *A2C-only features*: available for 160/162, balanced label distribution at the video level
    (80/80), but under D1 the patient label still comes from A4C, so an A2C-only *feature* pipeline
    would be predicting an A4C-defined target from A2C evidence only — a valid experiment, not the
    default.
  - *A4C + A2C fusion*: uses both views' evidence for patients that have both (160/162 when the 30
    TAU clips are counted as A2C; only 130 have a MAIN A2C -- see the DECISION below); needs an
    explicit, documented policy for the 2 A4C-only patients at the *feature* level (e.g. a
    typed missing-view indicator carried through to the classifier stage, not a fabricated value) —
    exactly how is a feature-extraction design decision, out of scope for this preprocessing design.
  - No option is chosen here; this section only inventories representations for the future
    feature-extraction design to pick from, per the task's request.

**DECISION (locked in a later turn, see `docs/echo_feature_extraction_design.md` §18):** the
"A4C + A2C fusion" option above is the one adopted, specifically as **direct concatenation** of each
view's 31-D HIM feature vector into one 62-D patient-level vector (not averaging or another fusion
form). The 2 A4C-only patients' "typed missing-view indicator" question raised above is resolved as:
they remain fully recorded in this design's manifest/output contract (`a2c_available = false`,
unchanged from this section), and are additionally **excluded from the two-view 62-D feature matrix**
specifically -- never zero-filled, duplicated, fabricated, or imputed -- mirroring the Fundus
`MISSING_REQUIRED_VIEW` precedent (`CLAUDE.md` §12). This is a feature-representation eligibility
rule for that one downstream matrix, not a change to this section's manifest/output contract.

**COHORT CORRECTION (later turn):** the primary two-view cohort is the patients with BOTH a main A4C
and a main A2C video (`HMC-QU/A2C`): **130 patients, a 130 x 62 matrix** -- not 160. The earlier
160/162 figures in this section count the 30 `HMC-QU-TAU/2CH_Extension` clips as A2C; by D5 those stay
separate and identifiable and are never treated as a main A2C or mixed into the primary cohort. The 30
TAU patients (main A4C present, no main A2C) are therefore excluded from the primary two-view matrix,
in addition to the 2 A4C-only patients (`ES000026`, `ES000130`, no A2C of any kind); all 32 remain in
the manifest.

## 10. Leakage prevention

**CONFIRMED principles** (carried over from the approved decisions and the project's existing
Fundus convention; not new inventions):

1. **Patient is the independent unit** for any statistic, split, or evaluation (§3), exactly as the
   Fundus pipeline treats `patient_id` (CLAUDE.md §21).
2. **A4C and A2C of the same patient must never be separated across train/validation** — they are
   two views of one patient-level label, not two independent samples.
3. **Duplicate groups must never straddle a split** (D2/D3): `ES000089`/`ES000174`,
   `ES000080`/`ES000178`, `ES000072`/`ES000196` (byte-identical A4C content across two IDs), and
   `ES000059`'s own A4C/A2C files (identical decoded frames) must stay entirely on one side of any
   future fold. This is a **splitting-time** rule; preprocessing itself must simply carry the
   `dup_group_id` through untouched so the future splitter can enforce it (§11).
4. **No preprocessing parameter may be fit on validation-fold patients.** If any normalization or
   enhancement step in §6 ever needs a population-level statistic (none is currently proposed to
   need one — normalization in §6 step 5 is proposed per-video/per-patient, not global), it must be
   fit inside the training fold only, mirroring the Fundus healthy-reference and PCA/ANOVA/SMOTE
   protocol (CLAUDE.md §21–22). This is a standing constraint on any future design, not something
   this stage currently violates, since no cross-patient statistic is proposed yet.
5. **TAU clips stay identifiable and separate** (D5): the output contract (§11) must carry a
   `tau_extension` flag so TAU-sourced A2C records can be excluded from the main cohort, or handled
   as a distinct evidence set, at any downstream stage without needing to re-derive which clips they
   are.
6. **The N/n filename flag is never propagated as a feature** (D6): it may be retained in the
   manifest/output contract purely as audit metadata (as it already is in `patient_manifest.csv`),
   but no feature-extraction or classification step may read it as an input.
7. **No patient is silently dropped** by preprocessing (§8): every exclusion is a flagged, objective,
   logged decision (unreadable/empty video only), matching the Fundus pipeline's
   manifest-of-every-candidate convention rather than a filtered file listing.

## 11. Output data contract

**PROPOSED.** One record per (patient, view) plus one patient-level summary record, so that the
existing manifest (`patient_manifest.csv`) and this new processed-data manifest can be joined on
`patient_id`. No values are generated here — this defines the *schema* only.

Per (patient, view) record (only for views that exist — no fabricated A2C rows for the 2 A4C-only
patients):

| Field | Meaning |
|---|---|
| `patient_id` | `ES000<n>`, normalised as in the existing manifest |
| `view` | `A4C` or `A2C` |
| `source_video_path` | repo-relative path to the raw `.avi` (never modified) |
| `source_video_md5` | carried from the manifest, for traceability |
| `n_frames_decoded` | from video reading (§4) |
| `n_frames_sampled` | actual count used after sampling (§5); may be `< N` for short videos, per the §8 short-video policy once fixed |
| `sampled_frame_indices` | the indices selected from the source video, for reproducibility |
| `processed_representation_path` | where the sampled, spatially-preprocessed frame sequence is stored (§4: not the raw video) |
| `label` | the A4C-derived patient label (D1), **repeated on the A2C row too**, since the label is patient-level, not view-level — this must not be misread as "A2C's own label" |
| `a4c_or_a2c_video_label` | kept separately, only for traceability/audit, since the video itself may have a different derived label than the D1 patient label (e.g. the 35 discordant patients) — **never used as the training target** |
| `tau_extension` | boolean (D5) |
| `dup_group_id` | carried from the manifest (D2/D3), or empty |
| `quality_flags` | list from §8 |
| `mask_available`, `mask_path` | carried, unused (D7) |
| `cycle_start`, `cycle_end` | carried, unused (D7) |
| `filename_flag` | carried for audit only (D6); never a feature |
| `split_assignment` | **not populated at this stage** — reserved column name only, so the future splitter (D3, not built here) has a defined place to write to without changing the schema later |

Patient-level summary record (one row per patient, 162 rows):

| Field | Meaning |
|---|---|
| `patient_id` | as above |
| `label` | D1 target |
| `a4c_available`, `a2c_available` | booleans |
| `dup_group_ids` | carried |
| `quality_flags` | union of the patient's view-level flags |
| `split_assignment` | reserved, not populated |

This mirrors, at the schema level, the existing `patient_manifest.csv` conventions (same
`patient_id` normalisation, same `dup_group_id`/`quality_flags`/`tau_extension` naming) so the two
manifests stay joinable without renaming.

## 12. Proposed directory structure

**PROPOSED**, extending existing frozen conventions (CLAUDE.md §8: extend, do not add new
top-level directories) — nothing here is created yet:

```
configs/
  preprocessing/echo_prep.yaml        # to be rewritten for HMC-QU/AVI (current content is
                                       # DICOM-era prior art, see §13)
  echo.yaml                            # currently empty; to hold pipeline-level paths/params

src/
  preprocessing/echo/
    echo_pipeline.py                   # future: orchestrates manifest -> QC -> sampling ->
                                        # spatial preprocessing -> output contract, mirroring
                                        # fundus_pipeline.py's shape (not its content)
    video_reader.py                    # future: §4
    frame_sampler.py                   # future: §5
    spatial_preprocessor.py            # future: §6
    overlay_handler.py                 # future: §7
    quality_control.py                 # future: §8
  data_ingestion/
    echo_hmcqu_manifest.py             # already exists (this phase's manifest builder, reused
                                        # as the input to preprocessing, not rewritten)

datasets/
  processed/echo/
    <patient_id>/
      a4c/  frames or sequence file    # future: §11 processed_representation_path targets
      a2c/  frames or sequence file    # absent for the 2 A4C-only patients
    manifest_echo_processed.csv        # future: §11 schema, mirrors manifest_fundus_processed.csv

outputs/
  reports/echo_hmcqu/                  # already exists (this phase's outputs); future QC/visual-
                                        # validation artifacts would land in a new
                                        # outputs/reports/echo_preprocessing_qc/ subfolder, not
                                        # mixed into the existing analysis-phase reports

tests/
  unit/
    test_echo_preprocessing_*.py       # future: synthetic-video/frame unit tests, mirroring the
                                        # existing test_echo_hmcqu_manifest.py style (no dependency
                                        # on the real 14 GB dataset)
```

Nothing under `src/preprocessing/fundus/`, `configs/preprocessing/fundus_prep.yaml`, or any other
Fundus path is touched by this proposal.

## 13. Configuration design

**PROPOSED** structure; values marked REQUIRES VALIDATION are placeholders showing *shape*, not
recommended numbers, and must not be treated as defaults. This supersedes the current
`configs/preprocessing/echo_prep.yaml` content (which assumes DICOM input, `target_fps: 30` as a
resampling target, and an unverified `bilateral` filter) — that file is prior art from an earlier,
abandoned design (per `src/preprocessing/echo/README.md`: "Obsolete Echo implementations were
deleted"), not a baseline to extend.

```yaml
# configs/preprocessing/echo_prep.yaml  (future; not written yet)

input:
  dataset_root: "datasets/HMC-QU Dataset-Kaggle v1.0/HMC-QU Dataset-Kaggle v1.0"  # CONFIRMED path
  manifest_path: "outputs/reports/echo_hmcqu/patient_manifest.csv"                # CONFIRMED, exists
  views: ["A4C", "A2C"]                                                           # CONFIRMED (D4)
  include_tau: false          # CONFIRMED default per D5 (main cohort excludes TAU by default;
                               # a separate flag, not this one, would select the TAU-only set)

video_reading:
  container: "avi"            # CONFIRMED
  decode_backend: "opencv"    # CONFIRMED (matches audit method, requirements.txt)
  verify_frame_count: true    # CONFIRMED (§4 QC check)

sampling:
  strategy: "uniform_index_fixed_count"   # PROPOSED (§5)
  n_frames: null               # REQUIRES VALIDATION — must be <= shortest video (13) or paired
                                # with an explicit short-video policy (§8); no default chosen here
  cycle_bounds_allowed: false  # CONFIRMED false (D7 — hard-disabled, not just unset)

spatial:
  sector_crop:
    enabled: true              # PROPOSED
    mode: "auto_detect"        # REQUIRES VALIDATION — vs. a fixed box; §6 step 1
  target_size: null            # REQUIRES VALIDATION — Fundus's [512, 512] is not reusable by
                                # default; Echo's own size needs visual justification
  preserve_aspect_ratio: true  # PROPOSED (§6 step 2)
  grayscale: true              # PROPOSED, applied after overlay flagging (§6 step 3, §7)
  denoise:
    enabled: false             # PROPOSED default off (§6 step 4: risk to GLCM texture)
  normalization:
    method: "min_max"          # CONFIRMED (§6 step 5); scope = per-frame/per-video only,
                                 # never a global cross-patient statistic (min/max are intra-sample)
    output_range: [0.0, 1.0]   # CONFIRMED (§6 step 5) — fixed, not adaptive downstream

overlay_handling:
  method: "color_threshold"    # PROPOSED (§7)
  hsv_ranges: null              # REQUIRES VALIDATION — not established from the audit (§7.5)
  action: "mask_not_crop"      # PROPOSED (§7.3)

quality_control:
  black_frame_intensity_threshold: null   # REQUIRES VALIDATION (§8)
  short_video_policy: null                # REQUIRES VALIDATION (§8) — "retain all frames" vs
                                           # "exclude", not decided
  known_outlier_disposition: "retain_with_flag"   # CONFIRMED (D8)

leakage_safety:
  split_unit: "patient_id_merged_with_dup_group"  # CONFIRMED design intent (D2/D3); splitter
                                                    # itself not implemented by this config
  filename_flag_as_feature: false                  # CONFIRMED, hard-disabled (D6)
  use_masks: false                                 # CONFIRMED, hard-disabled (D7)
  use_cycle_bounds: false                           # CONFIRMED, hard-disabled (D7)

output:
  processed_root: "datasets/processed/echo"         # CONFIRMED path convention (§12)
  manifest_path: "datasets/processed/echo/manifest_echo_processed.csv"  # CONFIRMED convention
```

The three `false`/`null`-hard-disabled leakage-safety keys are deliberately spelled out (rather than
just omitted) so that a future implementer cannot silently re-enable masks, cycle bounds, or the
filename flag by forgetting to check an approval document — flipping them requires visibly editing
this config against an explicit approval.

## 14. Visual validation plan

**PROPOSED**, not run. Before any implementation begins, a small, fixed set of videos should be
decoded (read-only, no writes to `datasets/`) purely to inspect frames on-screen or as throwaway
images in a scratch/notebook location (never `datasets/processed/`), to resolve the REQUIRES
VALIDATION items in §6/§7/§8 above:

| Case | Example patient/video | Purpose |
|---|---|---|
| Normal A4C | one A4C=non-MI patient, standard resolution | baseline sector shape/position, overlay appearance |
| Abnormal A4C | one A4C=MI patient, standard resolution | confirm no visible difference in sector/overlay geometry vs. normal (geometry should be label-independent) |
| Normal A2C | one A2C=non-MI patient | A2C sector shape may differ from A4C; must be checked separately |
| Abnormal A2C | one A2C=MI patient | same, abnormal case |
| Outlier: `ES000071` A4C (60 fps, MJPG, 974×604) | confirmed decodable, audit §11/§3 | verify sector crop and overlay handling still work outside the dominant resolution class |
| Outlier: `ES000079` A4C/A2C (1024×768) | confirmed decodable | same, largest-resolution case |
| High-colour-share video (the 38% first-frame case, audit §3) | needs identification at implementation time (not named in the audit) | resolve whether that colour is overlay or genuine (Doppler) content — currently unknown |
| TAU A2C clip | one `HMC-QU-TAU/2CH_Extension` video | confirm same sector/overlay geometry as main A2C folder, or document a difference |
| Duplicate-group video, e.g. `ES000089`/`ES000174` pair | already known byte-identical | sanity-check that the same processed output is produced for both copies (as it must be, since they are the same content) |
| Shortest video (13 frames) and longest (136 frames) | needs identification at implementation time | confirm the fixed-`N` sampling strategy behaves sensibly at both extremes before `n_frames` is fixed |

Each case should be checked against: sector/display-region crop correctness, resize/aspect-ratio
behaviour, overlay location and whether the proposed colour-threshold approach isolates it, frame
sampling coverage (does the sampled set still look like it spans a plausible cardiac cycle), and
general image quality (no unexpected artifacts from grayscale conversion or denoising). None of this
plan's outputs would be persisted as part of the processed dataset; they are a one-time design
sign-off step.

## 15. Open questions

Carried over from the audit/manifest reports where still unresolved, plus new ones raised by this
design (nothing here is answered, and none is assumed for design purposes):

1. Exact `n_frames` for sampling (§5) and the short-video policy (§8) for videos with `F < n_frames`.
2. Target spatial size and whether sector cropping should be fixed-box or auto-detected (§6.1–2).
3. Exact overlay colour thresholds, and whether colour-based masking is sufficient or overlays need
   a secondary, position-based check (§7.5).
4. Whether the 38%-coloured-pixel outlier video is a genuine colour signal (e.g. Doppler) or a large
   text overlay — unresolved since the original audit.
5. Whether/how a Fusion-branch-style A4C+A2C combined representation should encode "A2C missing" for
   the 2 A4C-only patients at the feature level (deferred to feature-extraction design, §9).
6. ~~Whether any normalization step should ever need a population-level statistic~~ — **RESOLVED (later
   turn): no.** §6 step 5's min-max normalization is confirmed to be a purely per-frame/per-video
   statistic (that sample's own min/max), never a cross-patient or training-fold-fitted one, so this
   question does not arise for Echo's normalization step. (Left struck through, not deleted, so the
   original open question remains visible alongside its resolution.)
7. Whether `datasets/echo_aiims/` (the 17-patient AIIMS DICOM set, reserved for OT validation per
   CLAUDE.md) needs any preprocessing compatibility with this design, given it is DICOM, not AVI —
   not addressed here, out of scope (this design covers HMC-QU only).

## 16. Implementation plan

**PROPOSED**, sequenced, not started. Presented for reference only — no step below has been taken.

1. Resolve the REQUIRES VALIDATION items in §14 via the visual validation set (read-only inspection,
   no dataset writes) and get explicit sign-off on: `n_frames`, target size, sector-crop mode,
   overlay HSV thresholds, black-frame threshold, short-video policy.
2. Implement `video_reader.py` (§4) with unit tests against small synthetic AVI fixtures (mirroring
   `tests/unit/test_echo_hmcqu_manifest.py`'s no-real-dataset-needed style).
3. Implement `frame_sampler.py` (§5), unit-tested against synthetic frame-count arrays, independent
   of any real video decode.
4. Implement `spatial_preprocessor.py` and `overlay_handler.py` (§6–7), each unit-tested on
   synthetic/small real frames.
5. Implement `quality_control.py` (§8), unit-tested against the known cases (0 unreadable, 4 known
   outliers, etc., cross-checked against the existing `video_inventory.csv`/`outlier_video_check.csv`).
6. Wire these into an `echo_pipeline.py` orchestrator (replacing the current `NotImplementedError`
   placeholder) that reads `patient_manifest.csv`, applies the above per (patient, view), and writes
   the §11 output contract to `datasets/processed/echo/` plus `manifest_echo_processed.csv`.
7. Only after the above is reviewed: design (separately, not here) the patient-level, duplicate-aware
   splitter (D3) and the feature-extraction stage — both explicitly out of scope for this document.

---

**No preprocessing, frame extraction, feature extraction, splitting, or training was performed while
writing this document.** The only repository changes made in this step are this file and a
`.gitignore` entry excluding the raw HMC-QU dataset folder from Git (D9); no dataset file, no Fundus
file, and no code file was modified or created.
