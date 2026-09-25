# Echo Dataset Audit — HMC-QU (v1.0, Kaggle release)

Audit date: 2026-09-21. Scope: inspection and documentation only. No preprocessing, feature
extraction, segmentation, splitting or training was performed, and no dataset file was modified.

Method: all 322 videos were opened and fully decoded (OpenCV, installed into a scratch directory
outside the repo) to verify readability, frame counts, resolution and colour layout; container/codec
fields were parsed from the AVI headers; every video was MD5-hashed (whole file) and its first
frame hashed (duplicate detection); both label spreadsheets were parsed directly from the XLSX XML;
all 109 `.mat` masks were loaded; the README and `COMPARE.m` were read. Anything not derivable from
these sources is marked **UNKNOWN — requires clarification**.

---

## 1. Dataset location

`datasets/HMC-QU Dataset-Kaggle v1.0/HMC-QU Dataset-Kaggle v1.0/` (note the doubled folder name;
about 14 GB). This is the only dataset root the audit treats as "Echo". `datasets/echo_aiims/` also
exists (see §14), and is **not** part of this audit's subject.

Environment notes:
- The requested path `C:\FYP project\cvd-multimodal-detection` does not exist; the repo is at
  `C:\Users\DELL\Desktop\FYP\cvd-multimodal-detection`.
- The repo is currently on branch `main` (no local Echo branch exists; remotes:
  `main`, `experiment/fundus-hyperparameter-tuning`).
- The HMC-QU folder is **untracked and not git-ignored** (see §11, risk R10).

## 2. Directory structure (actual)

```
datasets/HMC-QU Dataset-Kaggle v1.0/
├── .DS_Store
├── __MACOSX/                                  # macOS zip debris: 439 AppleDouble stubs, ~176 B each
│   └── HMC-QU Dataset-Kaggle v1.0/ ...        #   mirrors the real tree; files named "._<name>.avi" etc.
└── HMC-QU Dataset-Kaggle v1.0/
    ├── HMC-QU_README_v1.0.txt
    ├── COMPARE.m                              # MATLAB helper; shows how patient normal/MI is derived
    ├── A4C.xlsx                               # labels + cycle frames + mask flag, 162 recordings
    ├── A2C.xlsx                               # labels + cycle frames, 160 recordings
    ├── HMC-QU/
    │   ├── A4C/   162 × *.avi                 # apical 4-chamber
    │   └── A2C/   130 × *.avi                 # apical 2-chamber
    ├── HMC-QU-TAU/
    │   └── 2CH_Extension/   30 × *.avi        # additional apical 2-chamber recordings
    └── LV Ground-truth Segmentation Masks/
        └── 109 × Mask_<video name>.mat        # A4C only
```

No patient/study/view subfolders exist: **the hierarchy is view → flat list of videos**. There are
no image/frame files, no JSON/CSV, and no DICOM in this dataset.

## 3. File types

| Type | Location | Count | Size | Notes |
|---|---|---|---|---|
| `.avi` A4C | `HMC-QU/A4C` | 162 | 5.1–144 MB each; 8.18 GB total | |
| `.avi` A2C | `HMC-QU/A2C` | 130 | 15.8–129 MB; 4.96 GB | |
| `.avi` A2C (TAU) | `HMC-QU-TAU/2CH_Extension` | 30 | 19.5–65.6 MB; 1.11 GB | |
| `.mat` | `LV Ground-truth Segmentation Masks` | 109 | 14 KB–5.5 MB | MATLAB 5.0 format, key `predicted` |
| `.xlsx` | dataset root | 2 | ~20–24 KB | single sheet `Tabelle1` each |
| `.m`, `.txt` | dataset root | 1 + 1 | | helper script, README |
| `.DS_Store` / `__MACOSX` | various | ~440 | tiny | **junk; a `*.avi` glob under `__MACOSX` matches 322 non-videos** |

Video properties (all 322 videos opened and fully decoded; **0 unreadable**; header frame count ==
decoded frame count == OpenCV count for all 322):

| Property | A4C (162) | A2C (130) | A2C-TAU (30) |
|---|---|---|---|
| Container | RIFF AVI | RIFF AVI | RIFF AVI |
| Codec | uncompressed DIB/BI_RGB for 161; MJPG for 1 (`ES00071 N_4CH_3`) | uncompressed | uncompressed |
| Bit depth (header) | 32-bit ×161, 24-bit ×1 | 24-bit | 24-bit |
| Decoded as | 3-channel uint8 (BGR) | same | same |
| Resolution (W×H) | 636×422 ×122; 636×434 ×38; 974×604 ×1; 1024×768 ×1 | 636×422 ×100; 636×434 ×28; 800×600 ×1; 1024×768 ×1 | 636×422 ×20; 636×434 ×10 |
| FPS | 30 ×161; **60 ×1** (`ES00071 N_4CH_3`) | 30 | 30 |
| Frames per video (min/median/max, mean) | 13 / 46 / 136, 47.0 | 20 / 44 / 92, 45.7 | 24 / 43 / 81, 45.5 |
| Duration (s) min/median/max | 0.43 / 1.53 / 3.40 | 0.67 / 1.47 / 3.07 | 0.80 / 1.43 / 2.70 |

Total: 322 videos, 14.25 GB, ≈14,900 frames. Colour: the 3 channels are **not** identical in any
video. Inspected frames are greyscale ultrasound with coloured burned-in overlays (green ECG trace
at the bottom, yellow depth ticks/marker, text such as "HR", a grey-scale bar). The share of
strongly coloured pixels in the first frame ranges from 0.07% to 38% (median 0.46%).
Whether the 38% case is real colour content (e.g. Doppler) or an overlay: **UNKNOWN — not
visually reviewed**. Pixel range 0–255 in all.

Masks: 109 files, each holds one float32 array `predicted` of shape `(n_frames, 224, 224)` with
values in {0,1}; none is all-zero; n_frames ranges 13–32.

## 4. Patient / study structure

**Identifier encoding.** Filename = `ES<digits>[ ]<flag>_<view><k>`:

| Part | Observed | Meaning |
|---|---|---|
| `ES<digits>` | `ES0001`, `ES00010`, `ES000100`, … i.e. `ES000` + integer 1–201 | patient ID (the README says 162 unique patients). Numerically 162 distinct IDs; 39 integers in 1–201 are absent. |
| optional space | present in 66 A4C names (`ES0001 _4CH_1`) | inconsistent whitespace; **must be normalised** or joins against XLSX/masks will silently miss |
| flag | none, `N` (A4C 42, A2C 69) or lowercase `n` (A4C 27 — all with IDs ≥153) | **UNKNOWN — requires clarification**. It is *not* the MI label (see §5, R6). Same flag on the A4C and A2C name of each patient (160/160). |
| view token | `4CH` (A4C, 162); `CH2` (79) and `2CH` (81) for A2C | two spellings for the same view |
| `_<k>` | 1–6 | **UNKNOWN — requires clarification** (not a running index: every patient has exactly one video per view, yet `k` reaches 6). Possibly a clip/recording number within a larger original study. |

**Multiplicity (verified).**
- 162 distinct patient IDs; **exactly one A4C video per patient** (162/162) and **one A2C video for
  160 of them**. Two patients are A4C-only: `ES00026` and `ES000130`. No A2C-only patients.
- So: no patient has multiple videos *per view*; each patient has ≤2 videos (one per view).
- **Studies: UNKNOWN — requires clarification.** No study ID, accession or date exists anywhere. The
  data cannot show whether A4C and A2C of a patient came from the same examination.
- Patient ID appears in exactly two places at most (`A4C` and `A2C`/`2CH_Extension` folders) and in
  the two XLSX files; masks reference A4C videos only.
- The dataset is anonymised; therefore the ID → true individual mapping cannot be verified. **See
  duplicates in §10: three A4C videos under different IDs are byte-identical, so at least some "unique
  patients" are not independent.**

## 5. Echo views

Exactly two views, encoded by folder and filename token:

| View | Folder | Videos | Filename token |
|---|---|---|---|
| Apical 4-chamber (A4C) | `HMC-QU/A4C` | 162 | `_4CH_` |
| Apical 2-chamber (A2C) | `HMC-QU/A2C` (130) + `HMC-QU-TAU/2CH_Extension` (30) | 160 | `_CH2_` or `_2CH_` |

No PLAX, PSAX, Doppler-labelled or other views. (Whether individual clips contain colour Doppler:
UNKNOWN — not reviewed.) The 30 TAU videos are marked with a trailing `*` in `A2C.xlsx`; the
`*` is not part of the file name. The README describes the A2C set as 160 recordings and does not
explain the TAU extension's provenance beyond the folder name.

## 6. Label source

**Labels exist only in `A4C.xlsx` and `A2C.xlsx`** (one row per video, join key = video name
without `.avi`; after `strip()` and removing the `*`, **all 162 + 160 rows match files 1:1 with
zero orphans on either side**).

Per row, the label is **six wall-segment labels**, each `MI` or `non-MI`:
- A4C columns: SEG3, SEG9, SEG14, SEG16, SEG12, SEG6
- A2C columns: SEG4, SEG10, SEG15, SEG13, SEG7, SEG1
(the two views cover 12 distinct segments in total, disjoint between views).

Other columns: `Reference Frame` and `End of Cycle` (frame indices bounding one cardiac cycle; for
all 322 rows 1 ≤ ref < end ≤ decoded frames), and in `A4C.xlsx` a "mask available" flag whose glyphs
are encoding-damaged but which splits 109 / 53, exactly matching the 109 mask files.

**Video-level MI/non-MI is not stated in the sheet; it is derived.** The README's patient statistics
(A4C: 93 MI / 69 non-MI; A2C: 80 MI / 80 non-MI) are reproduced *exactly* by the rule
"MI if any of the 6 segments is `MI`, else non-MI", and `COMPARE.m` uses the equivalent rule
(`sum(labels) == 6` ⇒ normal, where 1 = non-MI). This is my reading of README + `COMPARE.m`; the
dataset does not state the rule verbatim for the sheets.

Label granularity: **segment-level per video**, collapsed to **video-level**. The README additionally
labels *patients* using the A4C counts (93/69). Frame-level labels: none.

**Ambiguity (critical):** the patient-level label is not well defined when the two views disagree
(see §7).

## 7. Patient / class counts

| Unit | Count |
|---|---|
| Patients (distinct IDs) | **162** |
| Studies | **UNKNOWN — requires clarification** |
| Videos | **322** (162 A4C + 160 A2C) |
| Frames | ≈14,900 (mean 46.3/video) |
| A4C videos with LV masks | 109 (of 162) |

Class distribution (derived with the any-segment-MI rule above):

| Basis | MI | non-MI |
|---|---|---|
| A4C video/patient (README's patient stats) | 93 | 69 |
| A2C video | 80 (68 main + 12 TAU) | 80 (62 main + 18 TAU) |
| Patient, "MI if either view MI" (162 pts) | 105 | 57 |
| Patient, "MI only if both views MI" (160 dual-view pts) | 68 | 92 |

Cross-view agreement (A4C label × A2C label, patients): MI/MI 68; MI/non-MI **23**; non-MI/MI
**12**; non-MI/non-MI 57; MI/– (no A2C) 2. **35 of 160 dual-view patients (21.9%) get different
labels from their two views.** This is expected in principle (each view exposes different wall
segments) but it means a single patient-level Normal/Abnormal label depends on a choice not made by
the dataset. MI segment prevalence in A4C: SEG3 29, SEG9 54, SEG14 73, SEG16 57, SEG12 32, SEG6 19
(of 162); in A2C: SEG4 37, SEG10 36, SEG15 61, SEG13 53, SEG7 44, SEG1 32 (of 160).

## 8. Missing / incomplete data

- 2 patients lack an A2C video (`ES00026`, `ES000130`); their A2C label is likewise absent.
- 53 of 162 A4C videos have no LV mask; there are no masks for A2C.
- 0 unreadable videos; 0 spreadsheet rows without a file; 0 files without a spreadsheet row.
- Sheet quirks: `A2C.xlsx` ends with a footnote row (`* indicates HMC-QU-TAU`) that must be
  dropped; the `*` suffix on names; names with stray spaces; the "mask available" column uses
  non-ASCII glyphs that decode incorrectly.
- Mask frame counts equal `End of Cycle − Reference Frame + 1` for 109/109, i.e. masks cover **one
  cardiac cycle only**, not the whole video (videos have ~2× more frames, e.g. 41 video frames vs 20
  mask frames). Indexing base of the sheet's frame numbers (likely 1-based, since the reference
  frame is 1 in 148/162 A4C rows) is **UNKNOWN — requires clarification**.
- Mask spatial size is 224×224 while videos are 636×422/434 (and 4 others); the geometric mapping
  (resize? crop? which region?) is **UNKNOWN — requires clarification**. The array key is named
  `predicted`; whether these are manual annotations or model outputs is stated in the README as
  "ground-truth", but the key name is unexplained.

## 9. Metadata available

| Field | Available? |
|---|---|
| Patient ID | Yes, only encoded in filename |
| Age, sex, diagnosis text, clinical measurements | **No** |
| Study ID / acquisition date | **No** |
| Site / hospital | Not per record. README says data came from two centres (Hayatabad Medical Complex and Indus Hospital); **record→site mapping UNKNOWN** |
| View | Yes (folder + filename token) |
| Frame rate / resolution / frame count | Only from AVI headers (not from any metadata file) |
| Labels | Six segment labels per video (XLSX) |
| Cardiac-cycle bounds | Yes (XLSX ref-frame / end-of-cycle) |
| Burned-in on-screen text (e.g. heart rate, depth scale, ECG trace) | Yes, inside pixels |

## 10. Data-quality issues

1. **Duplicate videos under different patient IDs (byte-identical files, A4C).**
   - `ES000174 n_4CH_1` = `ES00089 N_4CH_2` — **conflicting labels**: ES000174 has SEG9 and SEG14 = MI
     (video-level MI); ES00089 is all non-MI.
   - `ES000178 n_4CH_2` = `ES00080 N_4CH_3` — same labels (MI in SEG14), different cycle end frames
     (17 vs 20).
   - `ES000196 n_4CH_1` = `ES00072 N_4CH_1` — same labels (all non-MI).
2. **Cross-view duplicate:** `ES00059 N_4CH_2` (A4C) and `ES00059 N_CH2_2` (A2C) are frame-for-frame
   identical (65/65 frames) although they are filed as different views (bytes differ because of
   bit depth). Their sheet cycle ranges also differ (1–21 vs 44–64). One of the two view labels is
   therefore suspect.
3. Only exact-duplicate checks were run (whole-file hash, first-frame hash). **Near-duplicates or the
   same patient re-scanned under another ID cannot be excluded — UNKNOWN.**
4. Outlier videos: `ES00071 N_4CH_3` (60 fps, MJPG, 974×604, 136 frames); `ES00079 N_4CH_1` and
   `ES00079 N_2CH_1` (1024×768); `ES00071 N_CH2_1` (800×600).
5. Naming inconsistencies: `4CH` vs `CH2` vs `2CH`; `N` vs `n` vs none; optional space before `_`;
   variable trailing `_k` (1–6); inconsistent zero-padding is actually consistent (`ES000` + number),
   but is easy to mis-parse.
6. Whole-video pixel sizes vary (≈120–144 MB for long A4C files); videos are uncompressed, so
   loading all of them costs ≈14 GB of disk and RAM-heavy decoding.
7. Junk files: `.DS_Store` and `__MACOSX/` (439 stubs named like real videos with a `._` prefix).

## 11. Potential leakage risks (documented, not fixed)

| # | Risk | Evidence |
|---|---|---|
| R1 | **Patient-level split needed; frames/videos are not independent.** ~46 frames per video, and A4C/A2C of the same patient. | §4 |
| R2 | **Same-patient A4C+A2C** could straddle train/test if videos, not patients, are the sampling unit. | 160/162 patients have both |
| R3 | **Byte-identical videos filed under different IDs.** Splitting by ID puts identical clips in train and test (one pair even has opposite labels: label noise). | §10.1 |
| R4 | **Cross-view identical clip** (`ES00059 N`). | §10.2 |
| R5 | **Multiple frames from one video** or overlapping cycles (masks/cycle windows are sub-ranges of the same video). | §8 |
| R6 | **Filename flag correlates with label.** A4C: unflagged 75 MI/18 non-MI; flagged `N/n` 18 MI/51 non-MI. Not deterministic, but using it, or splitting on it inadvertently, injects a label signal. A2C: unflagged 80 MI/11 non-MI; `N` 0 MI/69 non-MI (deterministic in A2C). | derived |
| R7 | **Acquisition confounds.** ID ≥153 (27 A4C, 27 A2C) is almost all non-MI (A4C: 19 non-MI/8 MI; A2C: 27 non-MI/0 MI); A2C frames of height 434 are 33 non-MI vs 5 MI; A2C `*` TAU videos are 18 non-MI/12 MI vs main 62/68. A classifier may learn site/machine/overlay instead of pathology. | derived |
| R8 | **Burned-in overlays** (ECG trace, HR text, depth scale) are inside the pixels and may carry site/device/timing information and must be considered before masking is designed. | §3 |
| R9 | **Preprocessing statistics** (e.g. healthy reference, normalisation, sector-crop calibration) must be fitted on training patients only, per the project's existing protocol. | CLAUDE.md |
| R10 | **Accidental commit of 14 GB:** `datasets/HMC-QU Dataset-Kaggle v1.0/` is untracked and not covered by `.gitignore` (only `datasets/processed/*` is). By contrast, the AIIMS echo DICOMs are already tracked. A `git add .` would stage the full dataset. | `git status`, `.gitignore` |
| R11 | Masks exist only for 109 A4C videos, so any mask-dependent step silently reduces the sample to that subset, changing class balance (must be tracked). | §8 |

## 12. Recommended patient-level data representation

Proposal (for discussion; nothing implemented):

- One row per **patient** (`patient_id` = integer part of `ES000…`, stored as a zero-padded string
  and never derived from the raw filename), with columns for each view: `a4c_path`, `a2c_path`,
  `a4c_seg_labels` (6), `a2c_seg_labels` (6), `a4c_cycle_ref/end`, `a2c_cycle_ref/end`,
  `has_mask`, `mask_path`, `site_group` (only if the source mapping becomes known), plus quality
  flags: `dup_group_id`, `view_missing`, `nonstandard_video` (fps/size).
- The patient-level target is defined explicitly and by a single documented rule (see Q1), with the
  per-view labels retained alongside so that the choice can be ablated.
- Group all videos with identical content into one `dup_group_id`; splits then keep each group
  entirely in train or entirely in test.
- Folds must be produced at the `patient_id` (or `dup_group_id`) level, consistent with the existing
  Fundus convention (`RepeatedStratifiedKFold`, 5×5, seed 42, splitting on `patient_id`).
- Files must be discovered via the spreadsheets and the two real folders only; exclude `__MACOSX`
  and `.DS_Store`, and normalise names before joining.

## 13. Questions / ambiguities to resolve before implementation

1. **Patient-level label rule.** A4C only (README 93/69), "MI if either view MI" (105/57), "MI only
   if both views MI" (68/92), or per-segment/per-view modelling? Which view(s) will the Echo pipeline
   use? 21.9% of dual-view patients disagree.
2. **Duplicates.** How should the three identical A4C pairs (one with conflicting labels) and the
   cross-view `ES00059` clip be handled: keep one and drop the other, or exclude both? Which label is
   authoritative for `ES000174` / `ES00089`?
3. **Meaning of the filename flag `N` / `n` and of the trailing `_k`.** Does `N` denote a data
   subset/site/acquisition batch? (It is strongly tied to non-MI, so it should not be used.)
4. **Study structure.** Are A4C and A2C of a patient from the same examination? Any repeat
   examinations of the same person under different IDs?
5. **Site/hospital mapping** for each ID (README mentions two centres); needed to assess the
   confounding in R7.
6. **Use of HMC-QU-TAU 2CH_Extension** (30 videos): include in training, or hold out as an external
   test set?
7. **Mask usage.** Are masks needed at all for the classical pipeline (they exist only for 109 A4C
   videos), and how do 224×224 masks map onto 636×422 frames? Are the frame indices in the sheets
   1-based? Are the masks manual or predicted?
8. **Scope of frames:** whole video vs the annotated single cardiac cycle (reference frame → end of
   cycle)?
9. **Overlay handling** (ECG/HR/depth text/scale bar): out of scope for this audit, but affects R8.
10. **Outlier videos** (60 fps, 1024×768, 800×600, MJPG): include, resample or exclude?
11. **Which dataset is "Echo" for training?** This audit covers only HMC-QU; the AIIMS echo folder (§14)
    is a separate question.
12. **`.gitignore`:** add `datasets/HMC-QU*/` before any further git operations? (Not changed.)

## 14. Auxiliary: `datasets/echo_aiims/` (not audited in depth)

Found for context only. 83 files, extension-less DICOM (`IM_*`, `SR_*`) in `DICOM/` and
`DICOM/ECHO data sample/DICOM/`; all 83 are readable by `pydicom`. Modalities: 79 US
(768×1024 single-frame MONOCHROME2/RGB and 600×800 multi-frame YBR_FULL_422 cines of 20–103 frames)
and 4 SR (structured reports). `IM_0006` appears in both folders as an identical file. The DICOM
headers contain patient identifiers (names, IDs); I did not copy them into this report.
Per `CLAUDE.md`, the AIIMS echo (17 patients) is reserved for OT validation, not training. These
DICOMs are already tracked by git.

## 15. Phase 2 — Repository compatibility check (read-only)

- **Layout is frozen** (CLAUDE.md §8): extend existing modules rather than adding top-level dirs.
  Echo placeholders already exist: `src/pipelines/{echo_pipeline,run_echo}.py` (both
  `NotImplementedError`), `src/preprocessing/echo/`, `src/feature_extraction/echo/`,
  `src/feature_engineering/echo/`, `src/feature_selection/echo/` (READMEs/TODOs only),
  `src/data_ingestion/echo_loader.py` (contains only `pass`).
- **Configs:** `configs/echo.yaml` is empty; `configs/preprocessing/echo_prep.yaml`,
  `configs/features/echo_frame_features.yaml` and `echo_temporal_him.yaml` describe an earlier DICOM-based
  design (target 256×256, bilateral filter, GLCM, HVG/HIM). These assume DICOM input and would need
  revisiting for AVI/HMC-QU. `configs/datasets/*.yaml` and `configs/experiments/exp_03_icu_echo_only_ablation.yaml`
  point to the AIIMS ICU cohort, not HMC-QU. `configs/project.yaml` is empty; `configs/base.yaml`
  sets `random_seed: 42`.
- **Fundus split methodology (to be mirrored, not modified):** `sklearn.RepeatedStratifiedKFold`
  (5 splits × 5 repeats, seed 42) in `src/feature_extraction/fundus/fundus_feature_pipeline*.py`;
  unit of splitting = `patient_id`; healthy reference, PCA/ANOVA/SMOTE fitted inside the training
  fold only; per-fold CSVs `outputs/features/fundus/repeat_r/fold_k/{train,val}_features.csv`, which
  `src/evaluation/cross_validation.py` reads back (and asserts train/val patient sets are disjoint).
  Evaluation code in `src/evaluation/{metrics,report,fundus_evaluation_pipeline}.py` computes AUC,
  balanced accuracy, MCC, sensitivity, specificity, F1. Classifiers: DT/RF/SVM/KNN via
  `src/classifiers/classifier_factory.py`.
- **Note:** `RepeatedStratifiedKFold` is not group-aware; the Fundus code works at the patient level
  only because each patient is one row. For Echo, if any step ever produces multiple rows per patient
  (frames, views), a group-aware splitter (or patient-level rows) is required. Nothing is changed here.
- **Output conventions:** `outputs/{cache,features,evaluation,models,metrics,figures,logs,reports}/`;
  `datasets/processed/*` is git-ignored.
- **Tests:** pytest, `tests/unit/` only (19 files; fundus, evaluation, patient-resolver, classifier,
  hyperparameter tests). `tests/integration/` and `tests/fixtures/` are empty stubs. No Echo tests.
- **Docs:** `docs/05_echo_pipeline.md` and `docs/03_dataset_description.md` are essentially empty.
  `PROJECT_STATE.md` lists Echo as "blocked — waiting for dataset confirmation".
- **Isolation:** nothing in the Fundus/ORS-EMD code, configs, or outputs was touched by this audit.
  The only file written to the repo is this report.
- **Dependencies:** `requirements.txt` already pins `opencv-python`, `openpyxl`, `pydicom`, `scipy`
  (needed for `.mat`), but these were **not installed** in the active Python (3.13.5) environment;
  audit tooling was installed into a scratch directory outside the repo. `h5py` is not required for
  these `.mat` files (they are MATLAB v5).

## 16. Reproducibility of this audit

Scripts were kept in the session scratch directory (not committed). Key derived numbers reproduce
from: `A4C.xlsx`, `A2C.xlsx`, AVI headers and full decodes, MD5 hashes, `.mat` array shapes.
