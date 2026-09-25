# Echo Patient-Level Label Rule Analysis

Analysis only. No rule is selected or ranked, and nothing in this document is a recommendation except
the one you requested (keep duplicate groups together when splitting, §7). No preprocessing, frame
extraction, feature extraction, segmentation, splitting or training was run; no dataset file and no
Fundus file was modified; no patient or video was deleted or relabelled.

Every number below is computed from `outputs/reports/echo_hmcqu/patient_manifest.csv` (162 rows) by
`src/data_ingestion/echo_hmcqu_label_rule_analysis.py`, and is exact, not approximated.

Reproduce: `python -m src.data_ingestion.echo_hmcqu_manifest` then
`python -m src.data_ingestion.echo_hmcqu_label_rule_analysis` (needs `opencv-python`, `scipy`).

Files this analysis writes to `outputs/reports/echo_hmcqu/`: `label_rule_comparison.csv`,
`label_rule_comparison_excluding_tau_a2c_patients.csv`, `patient_labels_by_rule.csv`,
`filename_flag_association.csv`, `outlier_video_check.csv`.

Input naming note: the phase request listed `label_rule_check.csv` and `a4c_a2c_disagreements.csv`.
The files that exist are `label_rule_check.json` and `label_disagreements.csv`; those were used.

---

## 1. Dataset basis

- HMC-QU v1.0: 162 patient IDs, 322 videos (162 A4C + 160 A2C), 14.25 GB, all readable.
- One A4C video per patient; one A2C video for 160 of them. **Dual-view: 160. A4C-only: 2**
  (`ES000026`, `ES000130`). **A2C-only: 0.**
- Labels exist per **video** as six wall-segment labels. Video label (verified): MI if any of the six
  segments is MI (`COMPARE.m`: sum of codes = 6 ⇒ normal). A4C 93 MI / 69 non-MI, A2C 80 / 80, both equal to the
  README. `COMPARE.m` loads a `labels` file that is not shipped, so this is checked against the README
  counts and the script logic only.
- The dataset states **no patient-level label**. The README's "93 MI / 69 non-MI" patient statistic equals
  the A4C count; the README does not say the A4C view defines the patient.
- A2C sheet also contains 30 clips from `HMC-QU-TAU/2CH_Extension` (see §8).
- Studies: UNKNOWN — requires clarification (no study ID or date exists).

## 2. Candidate label rules

Three-valued logic is used so that a missing view is never silently filled in.

| Rule | Definition | How the 2 A4C-only patients (both A4C = MI) are handled |
|---|---|---|
| A | patient = A4C video label | Labelled (MI), from A4C. |
| B | MI if A4C = MI **or** A2C = MI | Labelled MI: A4C = MI already decides an OR, whatever the missing A2C would be. Non-MI would have been undefined. |
| C | MI if A4C = MI **and** A2C = MI | **Undefined**: A4C = MI, A2C unknown. (A non-MI single view would have determined non-MI.) |
| D | only patients with A4C label = A2C label | Not assessable for concordance, so **excluded (single view)**. |

Excluded/undefined patients are an analytical bookkeeping label only; nothing is removed from any file.

## 3. Patient-count comparison

| | Rule A | Rule B | Rule C | Rule D |
|---|---|---|---|---|
| Patients in manifest | 162 | 162 | 162 | 162 |
| **Patients labelled (usable)** | **162** | **162** | **160** | **125** |
| Undefined / excluded, total | 0 | 0 | 2 | 37 |
|  – undefined (rule cannot decide) | 0 | 0 | 2 | 0 |
|  – excluded, discordant | 0 | 0 | 0 | 35 |
|  – excluded, single view | 0 | 0 | 0 | 2 |
| Labelled patients that are A4C-only | 2 | 2 | 0 | 0 |
| Labelled patients that are A2C-only | 0 | 0 | 0 | 0 |
| Labelled patients that are dual-view | 160 | 160 | 160 | 125 |
| Discordant patients **included** | 35 | 35 | 35 | 0 |
| Discordant patients **excluded** | 0 | 0 | 0 | 35 |

Where the 35 discordant patients go: Rule A labels them by their A4C label (23 MI, 12 non-MI).
Rule B labels **all 35 MI**. Rule C labels **all 35 non-MI**. Rule D excludes all 35.

## 4. Class-distribution comparison

| | Rule A | Rule B | Rule C | Rule D |
|---|---|---|---|---|
| MI | 93 | 105 | 68 | 68 |
| non-MI | 69 | 57 | 92 | 57 |
| MI % | 57.41 | 64.81 | 42.50 | 54.40 |
| non-MI % | 42.59 | 35.19 | 57.50 | 45.60 |
| Majority : minority | 1.348 | 1.842 | 1.353 | 1.193 |
| Majority-class share (always-predict-majority accuracy) | 57.41% | 64.81% | 57.50% | 54.40% |
| Validation patients per fold, 5-fold stratified: MI / non-MI | 18–19 / 13–14 | 21 / 11–12 | 13–14 / 18–19 | 13–14 / 11–12 |
| Training patients per fold: MI / non-MI | 74–75 / 55–56 | 84 / 45–46 | 54–55 / 73–74 | 54–55 / 45–46 |
| Smallest class overall | 69 (non-MI) | 57 (non-MI) | 68 (MI) | 57 (non-MI) |
| 95% Wilson half-width for a pooled sensitivity / specificity (illustrative, at 0.5) | 0.100 / 0.115 | 0.094 / 0.126 | 0.116 / 0.100 | 0.116 / 0.126 |

The last row is a property of the sample size (worst case, at proportion 0.5), not a model result.

Practical consequences (descriptive, not a preference):

- **Balance.** All four cohorts are moderately imbalanced at most (majority : minority 1.19–1.84). Rule B is
  the most imbalanced (65% MI, MI-majority); Rule D is the closest to balanced; Rules A and C have similar ratios
  (≈1.35) but with **opposite majority classes** (A: MI-majority, C: non-MI-majority).
- **Cohort size.** Rule D uses 125 patients (37 fewer than A/B, 35 fewer than C), which shrinks both classes:
  the MI class is 68 (as in C) and the non-MI class 57 (as in B).
- **5-fold patient-level cross-validation.** With 57–105 patients in each class, each validation fold holds
  roughly 11–21 patients per class. One misclassified patient shifts a fold's sensitivity or specificity by
  1/11 (9.1%) to 1/21 (4.8%) depending on the rule (smallest validation class: A 13, B 11, C 13, D 11 patients).
  Per-fold metrics are therefore coarse for all four rules; pooling predictions across folds and repeats, or
  reporting confidence intervals, gives more stable numbers. A validation fold cannot be empty of either class
  under stratification for any rule.
- **Training-side balance.** Training patients per fold, minority / majority class: A 55-56 non-MI / 74-75 MI;
  B 45-46 non-MI / 84 MI; C 54-55 MI / 73-74 non-MI; D 45-46 non-MI / 54-55 MI. Any training-fold balancing (the Fundus
  protocol uses SMOTE inside the training fold) would work from those real minority counts, which are smallest under
  B and D and so involve the most synthesis relative to the real sample under B.
- **Interpretation of metrics.** For all four rules, balanced accuracy for a constant/random predictor is 0.50 and
  MCC is 0, so those two are comparable in scale across rules. Plain accuracy is not: a majority-class guesser
  already scores 54.4% (D), 57.4% (A), 57.5% (C) or 64.8% (B). Sensitivity and specificity are estimated on 57–105
  patients each, with the widths above; the class with 57 patients (non-MI under B and D) gives the widest
  interval for specificity. MCC also depends on the degree and direction of imbalance, and the direction
  differs between rules (MI-majority under A and B, non-MI-majority under C).
- **Different questions.** The rules define different targets, so their metrics are not comparable to one another:
  a "patient with MI in any annotated segment" (B), "MI in the segments of both views" (C), "MI on the A4C view" (A), and
  "patients on whom the views agree" (D, a filtered population whose exclusions are themselves defined by the
  labels).

## 5. A4C/A2C disagreement analysis

Verified: **35 of 160 dual-view patients (21.9%)** have different video-level labels
(source: `label_disagreements.csv`; the 125 others agree).

| Direction | Patients |
|---|---|
| A4C = MI, A2C = non-MI | **23** |
| A4C = non-MI, A2C = MI | **12** |

MI-labelled view's number of MI segments (the other view has 0 MI segments by definition):

| MI segments in the MI-labelled view | 1 | 2 | 3 | 4 | Total |
|---|---|---|---|---|---|
| Patients | **11** | 14 | 6 | 4 | 35 |

**11 disagreements rest on a single MI segment; 24 involve two or more.** By direction: see frequencies below.

MI segments observed in the MI-labelled view (a patient can contribute several; SEG numbers as in the sheets):

| A4C = MI / A2C = non-MI (23 patients) | SEG14 17, SEG9 13, SEG16 8, SEG12 3, SEG3 3, SEG6 1 |
|---|---|
| **A4C = non-MI / A2C = MI (12 patients)** | SEG4 8, SEG10 7, SEG15 7, SEG13 3, SEG7 2, SEG1 1 |

The A4C sheet uses SEG3, 9, 14, 16, 12, 6 and the A2C sheet uses SEG4, 10, 15, 13, 7, 1; the two sets do not share any
segment number. Which SEG numbers are anatomically adjacent or overlapping is **UNKNOWN — requires clarification**
(the dataset does not define the numbering). No statement is made about which view is clinically correct or whether a
disagreement is an annotation error. Full per-patient table: `docs/echo_patient_manifest_report.md` §3 and
`label_disagreements.csv`.

Other observed context: the disagreement rate is 17/91 (18.7%) for unflagged patients, 10/42 (23.8%) for `N`,
8/27 (29.6%) for `n`; 7/30 for TAU A2C clips and 28/130 otherwise. Three of the 35 patients belong to duplicate groups (§7).

## 6. View-usage analysis

| | Option 1: A4C only | Option 2: A2C only | Option 3: A4C + A2C |
|---|---|---|---|
| Usable patients | 162 | 160 | 160 (dual-view) |
| Patients with the view missing | 0 | 2 (`ES000026`, `ES000130` have no A2C) | 2 have no A2C (A4C only) |
| Label available | A4C video label, all 162: 93 MI / 69 non-MI | A2C video label, all 160: 80 MI / 80 non-MI | A patient label needs a rule (§2–4); 160 patients have both view labels |
| Videos | 162 | 160 (130 main + 30 TAU) | 320 |
| Masks | 109 patients | none | 109 (A4C only) |

Excluding the 30 TAU clips: A2C only would be 130 patients (68 MI / 62 non-MI); the dual-view cohort 130.

Potential advantages (factual):
- Option 1 is the only option with a label for every patient, the only one with masks (109), and matches the README's
  patient statistic.
- Option 2 has an exactly balanced A2C label distribution (80/80), but no masks and 30 of its 160 clips come from the
  unresolved TAU folder.
- Option 3 uses all 322 videos and all 12 annotated segments, and is the only option that lets the two views' labels be
  combined.

Potential methodological risks (factual):
- Option 1 ignores the A2C label and video: 35 patients whose A2C label differs are labelled from A4C alone.
- Option 2 drops 2 patients and 109 masks, ignores the A4C label, and depends on the TAU clips for 30 patients.
- Option 3 needs a patient-level rule for the 35 discordant patients, loses 2 patients (or requires a
  single-view rule for them), and doubles the videos per patient, so the patient must remain the sampling unit;
  for `ES000059` the two "views" are one identical clip (§7).
- Under any option, duplicate-group patients (§7) and the ID-block confound (§9) remain.

## 7. Duplicate analysis

Source: `duplicate_groups.csv` (4 groups, 8 videos). Labels per patient under each rule
(from `patient_labels_by_rule.csv`):

| Group | Patients / views | Content | Video labels | Rule A | Rule B | Rule C | Rule D |
|---|---|---|---|---|---|---|---|
| DUP01 | `ES000089` A4C ≡ `ES000174` A4C | byte-identical, 38 frames | **CONFLICT** (non-MI vs MI) | 89: non-MI / 174: **MI** | 89: non-MI / 174: **MI** | both non-MI | 89: non-MI / 174: excluded |
| DUP02 | `ES000080` A4C ≡ `ES000178` A4C (A2C clips also near-identical, r = 0.970) | byte-identical A4C, 35 frames | agree (both MI) | both MI | both MI | both non-MI | both excluded |
| DUP03 | `ES000072` A4C ≡ `ES000196` A4C | byte-identical, 48 frames | agree (both non-MI) | both non-MI | both non-MI | both non-MI | both non-MI |
| DUP04 | `ES000059` A4C ≡ `ES000059` A2C (same patient) | identical decoded frames, 65 frames, different container bit depth | agree (non-MI) | non-MI | non-MI | non-MI | non-MI |

Leakage consequences:
- **DUP01 / DUP02 / DUP03 (two patient IDs, one clip):** if the two IDs fall in different folds, the identical video is
  in both training and validation; any model can score by recognition. In DUP01 the same input carries two different labels
  under Rules A and B (Rule C gives both non-MI): whichever ID is in training, the other's label can only be matched or
  contradicted by an identical input, and if both are in training the model sees one input with both labels.
- **DUP02:** the A2C videos are also near-identical, so the duplication is on both views; the two patients' labels agree
  on both views.
- **DUP04 (one patient, both views):** the dual-view representation contains one clip twice, so "two views" carry no
  independent information for this patient. Cycle bounds differ between the two sheets (A4C 1–21, A2C 44–64), so cycle
  annotations do not agree even for identical content.
- **Whether the paired IDs are the same person is UNKNOWN — requires clarification.** If they are, the independent patient count
  is at most 159.

Nothing was deleted, no label changed, and no authoritative label chosen (`ES000089`/`ES000174` are untouched).
**Recommendation as requested:** duplicate groups (`DUP01`–`DUP04`) should stay together within one side of any future
patient-level split.

## 8. TAU analysis (`HMC-QU-TAU/2CH_Extension`)

Verified:
- 30 A2C videos, all readable, 636×422 (20) or 636×434 (10), 30 fps, uncompressed 24-bit; no corrupt files.
- Labels are available (the A2C sheet marks them with `*`): 12 MI / 18 non-MI, versus 68 MI / 62 non-MI in the main A2C folder.
- Identity: **all 30 clips belong to patient IDs that already have an A4C video in the main folder** (patient numbers 5–182). TAU therefore adds an A2C
  view to 30 existing patients, not new patients. TAU cannot form a stand-alone cohort (it has no A4C).
- Patient filename flags among those 30: 15 `N`, 3 `n`, 12 none. A4C label of these 30 patients:
  11 MI / 19 non-MI. One of the 30 (`ES000174`) is a duplicate-group patient.
- Disagreement rate among the TAU patients 7/30 vs 28/130 for the main A2C.

Unknown — requires clarification: why the extension exists; whether it was acquired, recorded or labelled differently
from the main A2C set; whether it comes from the same examination as the matching A4C; who labelled it. The README only
counts these clips inside the 160 A2C recordings.

Suitability for the main cohort, based only on verified information: no technical incompatibility was found (same resolution
set, fps, codec, label format, resolvable patient identity), but the provenance questions above are open, so suitability
**cannot be established or ruled out** from the data. It was not merged into anything.

Sensitivity of the rule counts to TAU (patients whose A2C clip is TAU removed entirely, 132 patients left; from
`label_rule_comparison_excluding_tau_a2c_patients.csv`):

| | A | B | C | D |
|---|---|---|---|---|
| Labelled | 132 | 132 | 130 | 102 |
| MI / non-MI | 82 / 50 | 90 / 42 | 60 / 70 | 60 / 42 |
| Excluded/undefined | 0 | 0 | 2 | 30 |

## 9. Filename-flag analysis

Facts (source: `filename_flag_association.csv`):
- Flag present (`N` 42 patients or `n` 27) vs absent (93). The same case appears on both views' names of a patient,
  except that `n` on A4C always has `N` on A2C (27/27).
- Against the A4C label: flagged 18 MI / 51 non-MI; unflagged 75 MI / 18 non-MI (Fisher exact p = 3.5e-12).
- Against the A2C label: flagged **0 MI / 69 non-MI**; unflagged 80 MI / 11 non-MI (p = 1.0e-33).
- Against patient labels: Rule B flagged 18 / 51, unflagged 87 / 6; **Rule C flagged 0 MI / 69 non-MI**; Rule D flagged 0 / 51.
- **The flag is fully determined by the patient number**: `N` = IDs 51–100 (42 patients; all patients in that range), `n` = IDs 153–201 (27),
  unflagged = IDs 1–50 (49) and 101–152 (44). (39 numbers in 1–201 have no patient.)
- The A4C MI share differs a lot across those four ID blocks: 1–50: 35 MI / 14 non-MI; 51–100: 10 / 32; 101–152: 40 / 4; 153–201: 8 / 19.
  Mask availability differs too (34/49, 18/42, 36/44, 21/27 with masks).
- In the 51–100 and 153–201 blocks every A2C label is non-MI (69/69).

What this does and does not show: the flag and the patient number carry a strong association with the label. What the
flag or the blocks represent (site, scanner, date, acquisition batch, reader) is **UNKNOWN — requires clarification**, and
no meaning is inferred here. The flag is treated as audit metadata and a possible leakage/confounding indicator. It, and the numeric
patient ID (which encodes the same blocks), must not be used as a model feature.

## 10. Mask / cycle-bound analysis

Confirmed:
- 109 `.mat` masks, all for A4C videos; none for A2C. Each has key `predicted`, float32, shape (frames, 224, 224), values {0,1}, none empty.
- Mask frame count equals `End of Cycle − Reference Frame + 1` for 109/109, so each mask set covers one annotated cycle.
- The A4C sheet's "mask available" flag matches the 109 files.
- Masks by A4C label: 72 MI / 37 non-MI (the 53 videos without masks are 21 MI / 32 non-MI). By rule (MI / non-MI among labelled patients with masks):
  A 72/37, B 79/30, C 52/55 (2 undefined), D 52/30 (25 discordant + 2 single-view excluded).
- Cycle bounds: reference frame = 1 in 148/162 A4C rows and 112/160 A2C rows. Cycle length A4C 13–73 (median 22), A2C 8–45 (median 21).
  Bounds always lie inside the video, and the cycle ends at the last frame in only 5 A4C and 9 A2C videos, so cycles are sub-ranges.
- Cycle bounds are not consistent for identical content: `ES000059` (identical clip, 1–21 vs 44–64), DUP02 (end 20 vs 17).

Unknown — requires clarification:
- Whether frame numbers are 1-based (likely, since the reference frame is 1 in most rows, but not stated).
- How a 224×224 mask maps onto a 636×422/434 (or other size) frame (resize, crop, region?).
- Whether the masks are manual annotations or model output (the array key is `predicted`; the README calls them ground truth).
- What "Reference Frame" and "End of Cycle" denote physiologically (which phase, how chosen), and why the A2C sheet has bounds while no A2C masks exist.
- Whether the analysis unit is to be the whole video or the annotated cycle.
- Whether a mask-dependent step would restrict analysis to 109 patients (class balance above), and whether that
  subset is representative.

Needed before use: a visual/geometric check of mask vs frame alignment, the annotation protocol from the
dataset authors, and a decision on the analysis unit and subset policy. None of this was done here (it would involve frame extraction).

## 11. Outlier analysis

All four were decoded completely (`outlier_video_check.csv`): frame count equals the header count, no all-black frames,
non-degenerate intensity, no decode errors. No evidence of corruption was found.

| Patient | View | Video | Resolution | FPS | Codec / bits | Frames | Cycle | Difference from typical | Disposition |
|---|---|---|---|---|---|---|---|---|---|
| `ES000071` | A4C | `ES00071 N_4CH_3` | 974×604 | **60** | **MJPG**, 24 | 136 | 1–73 | resolution, fps, codec (only compressed video) | retain, with quality flag |
| `ES000071` | A2C | `ES00071 N_CH2_1` | 800×600 | 30 | uncompressed, 24 | 92 | 48–92 | resolution | retain, with quality flag |
| `ES000079` | A4C | `ES00079 N_4CH_1` | 1024×768 | 30 | uncompressed, 32 | 47 | 1–24 | resolution | retain, with quality flag |
| `ES000079` | A2C | `ES00079 N_2CH_1` | 1024×768 | 30 | uncompressed, 24 | 47 | 4–26 | resolution | retain, with quality flag |

Observations: the 60 fps MJPG clip has a much higher mean pixel intensity (≈82) than the other three (≈15–21); the typical
dataset value was not measured. The A4C cycle bounds for `ES000071` (1–73 of 136 frames) are consistent with a
60 fps recording, but how the sheet's bounds were defined for it is unknown. The labels of `ES000071`: A4C non-MI, A2C non-MI.
`ES000079`: A4C MI, A2C non-MI (one of the 35 discordant patients).

## 12. Open methodological decisions

1. Which patient-level target, if any (§2–5), given that the four rules give 162/162/160/125 labelled patients and
   MI:non-MI of 93:69, 105:57, 68:92, 68:57.
2. How to treat the 2 A4C-only patients under each rule (labelled, undefined or excluded).
3. Whether view-level evaluation (A4C-only or A2C-only) or a combined-view design is intended (§6).
4. Duplicate-group handling and the conflicting labels of DUP01.
5. Whether the ID-block/flag association with the labels (§9) must be controlled in any split or robustness analysis.
6. Status of TAU (§8), masks and cycle bounds (§10), and outliers (§11).
7. Whether Git should ignore the dataset folder.

---

## Decisions requiring supervisor/user approval

- **D1 — Patient-level label rule.** Rule A (162 patients: 93 MI / 69 non-MI), B (162: 105 / 57), C (160 labelled + 2
  undefined: 68 / 92), D (125 concordant: 68 / 57), or per-view labelling with no patient label. Also how the 2 A4C-only
  patients are treated.
- **D2 — Duplicate handling policy.** Keep all duplicates flagged only; keep one member per group; or exclude conflicting
  groups. Which label (if any) is authoritative for `ES000089`/`ES000174`. How to handle `ES000059`'s one-clip-two-views.
  Not decided or applied here.
- **D3 — Patient/duplicate-group splitting.** Split unit: patient ID, or patient ID merged with duplicate group.
  (Duplicate groups staying together is the only recommendation made here.)
- **D4 — A4C/A2C view usage.** A4C only (162), A2C only (160) or both (160 dual-view).
- **D5 — TAU usage.** Include with the main A2C, hold out as separate evidence, or exclude; requires provenance
  clarification.
- **D6 — N/n flag treatment.** Audit-only metadata and leakage check (nothing here uses it as a feature). Whether to
  stratify or evaluate robustness by ID block.
- **D7 — Mask/cycle-bound usage.** Whether to use them, on which subset (109 patients), and whether the analysis unit is the
  full video or the annotated cycle; needs the unknowns in §10 resolved first.
- **D8 — Outlier handling.** Current disposition for all four: retain, with quality flag. Confirm, or specify
  resampling/exclusion.
- **D9 — Dataset Git-ignore policy.** `datasets/HMC-QU Dataset-Kaggle v1.0/` (~14 GB) is untracked and not ignored; the
  AIIMS echo DICOMs are already tracked. Whether to add an ignore rule.
