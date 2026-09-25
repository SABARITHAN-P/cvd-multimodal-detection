# Echo (HMC-QU) Patient-Level Manifest, Label-Disagreement and Duplicate Report

Follows `docs/echo_dataset_audit.md`. Scope: inventory, verification and decisions needed. **Nothing
here is a modelling choice.** No preprocessing, frame export, splitting, feature extraction or
training was run, no dataset file was modified, and no patient was dropped, merged or relabelled.

Reproduce everything with (read-only; needs `opencv-python`, which is in `requirements.txt`):

```
python -m src.data_ingestion.echo_hmcqu_manifest
```

Outputs are in `outputs/reports/echo_hmcqu/`:

| File | Content |
|---|---|
| `patient_manifest.csv` | **162 rows, one per patient**, 56 columns (see §2) |
| `video_inventory.csv` | 322 rows, one per video (hashes, header properties, decoded frame count, segments, cycle bounds) |
| `label_disagreements.csv` | the 35 patients whose A4C and A2C labels differ |
| `duplicate_groups.csv` | the 8 videos in 4 duplicate groups |
| `near_duplicate_candidates.csv` | non-identical pairs with very similar frame signatures (1 pair) |
| `label_rule_check.json` | independent label-rule verification |

Note: my earlier audit said the filename flag "is the same on both views (160/160)". That was only
true for *presence* of a flag. Case differs: see §2.

---

## 1. Video-level label rule: verified

Independently re-derived from the two source sheets (not from the audit), for every one of the 322
videos:

- All 1,932 segment cells are exactly `MI` or `non-MI` (no blanks, no other values).
- Rule applied, exactly as in `COMPARE.m`: encode non-MI = 1, MI = 2; a video is *normal* iff the six
  codes sum to 6, otherwise *MI*. This is identical to "MI if any of the six segments is MI" for all 322
  videos (checked per video).
- Result vs the README:

| View | Videos | MI | non-MI | README | Match |
|---|---|---|---|---|---|
| A4C | 162 | 93 | 69 | 93 / 69 | **yes** |
| A2C | 160 | 80 | 80 | 80 / 80 | **yes** |

- **No disagreement** with the README anywhere it gives a number. Caveat that remains: `COMPARE.m`
  loads a `labels` array (`load labels`) that is **not shipped** with the dataset, so the rule is
  verified against the README counts and the script logic, not against the original `labels.mat`.
- The README's *patient-level* statistic "93 MI / 69 non-MI" equals the **A4C video-level** count. The
  README never says A4C defines patient status. That is an inference, not a documented rule.

## 2. Patient manifest (`patient_manifest.csv`)

162 rows. Per patient it holds, for each view (`a4c_*`, `a2c_*`): video id and repo-relative path,
video-level label, the six segment labels (named by their SEG numbers), cycle start/end, decoded
frames, fps, width/height, codec, bit depth, view-token spelling, filename flag, space-in-name
flag, file MD5, duplicate group, mask availability, TAU-extension flag. Patient-level columns:
`label_agreement` (AGREE / DISAGREE / A2C_MISSING), `filename_flag`,
`filename_flag_consistent_across_views`, `view_name_variant_a2c`, `dup_group_ids`,
`duplicate_status`, `quality_flags`.

**No patient-level Normal/Abnormal column exists** on purpose (decision D1).

Key counts (from the manifest):

- 162 patients; 160 with both views (an A4C and an A2C clip of ANY kind: 130 main `HMC-QU/A2C` + 30
  `HMC-QU-TAU/2CH_Extension`); 2 A4C-only (`ES000026`, `ES000130`); 0 A2C-only.
  (Downstream note, later turn: the PRIMARY two-view 62-D Echo cohort is NOT these 160. It is the 130
  patients with a MAIN A2C (`a2c_available` and not `a2c_tau_extension`); the 30 TAU-extension patients
  have no main A2C and stay separate per D5 (`CLAUDE.md` Decision 009 /
  `docs/echo_feature_extraction_design.md` §18). This audit's own 162-patient count is unaffected -- the
  2 A4C-only and 30 TAU patients remain in this manifest, only excluded from that one downstream matrix.)
- `label_agreement`: AGREE 125, DISAGREE 35, A2C_MISSING 2.
- Filename flag by view (160 dual-view patients): A4C `N` and A2C `N` for 42; A4C **`n`** with A2C **`N`** for
  27 (every patient with a lowercase-`n` A4C name has an uppercase-`N` A2C name); no flag on either view
  for 91. No other combination occurs.
- Quality flags raised: `A4C_NO_MASK` 53, `VIEW_LABEL_DISAGREE` 35, `A2C_TAU_EXTENSION` 30,
  `FLAG_INCONSISTENT_ACROSS_VIEWS` 27 (the N/n case difference), `DUPLICATE_CONTENT` 7 patients,
  `MISSING_A2C` 2, non-standard resolution A4C 2 / A2C 2, non-standard fps 1, non-standard codec 1.
- Patient IDs are normalised (`ES` + 6-digit zero-padded integer); names with the optional space
  before `_` are handled explicitly and both the sheet and file stems were joined 1:1 with zero orphans.

## 3. A4C vs A2C disagreements: verified (35 of 160)

Confirmed: **35 of 160 dual-view patients (21.9%)** have different derived video-level labels.
Direction: A4C = MI / A2C = non-MI **23**; A4C = non-MI / A2C = MI **12**.

- Not driven by a single subgroup: disagreement rate is 17/91 (18.7%) with no filename flag,
  10/42 (23.8%) with `N`, 8/27 (29.6%) with `n`; 7/30 (23.3%) for the TAU A2C clips vs 28/130 (21.5%) for the rest.
- In 11 of the 35 the MI-labelled view rests on **a single MI segment** (the other view has no MI segment).
  The MI-labelled view has between 1 and 4 MI segments.
- The two views annotate *different* wall segments (A4C: SEG3, 9, 14, 16, 12, 6; A2C: SEG4, 10, 15, 13,
  7, 1), so a disagreement is not necessarily an inconsistency: one view may simply show an infarcted
  segment the other view does not cover. Whether that is the case here is **UNKNOWN — requires
  clarification**; there is no recorded per-patient adjudication.
- 3 of the 35 are patients in duplicate groups (`ES000080`, `ES000174`, `ES000178`).

Segment strings below: six characters in sheet order, `M` = MI segment, `.` = non-MI.
A4C order SEG3 SEG9 SEG14 SEG16 SEG12 SEG6; A2C order SEG4 SEG10 SEG15 SEG13 SEG7 SEG1.
Flag column = A4C-name flag / A2C-name flag (`-` = none). Full text in `label_disagreements.csv`.

| Patient | A4C label | A2C label | A4C segs | A2C segs | Flag | Notes |
|---|---|---|---|---|---|---|
| ES000005 | non-MI | MI | `......` | `MMM...` | -/- | TAU |
| ES000007 | non-MI | MI | `......` | `MMM...` | -/- |  |
| ES000013 | non-MI | MI | `......` | `..MM..` | -/- | TAU |
| ES000015 | MI | non-MI | `..MM..` | `......` | -/- |  |
| ES000019 | non-MI | MI | `......` | `MM....` | -/- |  |
| ES000022 | non-MI | MI | `......` | `M.....` | -/- | TAU |
| ES000029 | non-MI | MI | `......` | `MM....` | -/- |  |
| ES000035 | non-MI | MI | `......` | `MM....` | -/- | TAU |
| ES000045 | non-MI | MI | `......` | `..MMM.` | -/- |  |
| ES000046 | non-MI | MI | `......` | `MMM...` | -/- |  |
| ES000057 | MI | non-MI | `.MM...` | `......` | N/N |  |
| ES000074 | MI | non-MI | `.M....` | `......` | N/N |  |
| ES000078 | MI | non-MI | `.MM...` | `......` | N/N | TAU |
| ES000079 | MI | non-MI | `...M..` | `......` | N/N |  |
| ES000080 | MI | non-MI | `..M...` | `......` | N/N | DUP02 |
| ES000083 | MI | non-MI | `.MMMM.` | `......` | N/N |  |
| ES000090 | MI | non-MI | `MMM...` | `......` | N/N |  |
| ES000094 | MI | non-MI | `...M..` | `......` | N/N |  |
| ES000096 | MI | non-MI | `.M....` | `......` | N/N | TAU |
| ES000100 | MI | non-MI | `.MM...` | `......` | N/N |  |
| ES000101 | non-MI | MI | `......` | `..M...` | -/- |  |
| ES000109 | MI | non-MI | `..MM..` | `......` | -/- |  |
| ES000121 | MI | non-MI | `.MMMM.` | `......` | -/- |  |
| ES000123 | MI | non-MI | `..M...` | `......` | -/- |  |
| ES000131 | MI | non-MI | `MMMM..` | `......` | -/- |  |
| ES000137 | non-MI | MI | `......` | `MM....` | -/- |  |
| ES000147 | non-MI | MI | `......` | `..MMMM` | -/- |  |
| ES000153 | MI | non-MI | `...MM.` | `......` | n/N |  |
| ES000161 | MI | non-MI | `MM...M` | `......` | n/N |  |
| ES000174 | MI | non-MI | `.MM...` | `......` | n/N | TAU, DUP01 |
| ES000178 | MI | non-MI | `..M...` | `......` | n/N | DUP02 |
| ES000183 | MI | non-MI | `.MM...` | `......` | n/N |  |
| ES000188 | MI | non-MI | `..M...` | `......` | n/N |  |
| ES000197 | MI | non-MI | `.MM...` | `......` | n/N |  |
| ES000201 | MI | non-MI | `..M...` | `......` | n/N |  |

## 4. Duplicate videos: verified (4 groups, 8 videos)

Method: whole-file MD5 (all 322), MD5 over **decoded pixel content of every frame** (all 322), and a
32×32 grayscale first-frame / mean-frame correlation across all 51,681 video pairs to look for
near-duplicates. Equal content-MD5 means every decoded frame is bit-identical.

Segment strings as above (`M` = MI segment).

| Group | Patient | View | Video | File MD5 | Content MD5 | Properties | Flag | Label | Segs | Cycle |
|---|---|---|---|---|---|---|---|---|---|---|
| DUP01 | ES000089 | A4C | `ES00089 N_4CH_2` | `016af072df71…` | `fd620c071d6d…` | 636×422, 30 fps, 38 fr, 32-bit | N | non-MI | `......` | 1–19 |
| DUP01 | ES000174 | A4C | `ES000174 n_4CH_1` | `016af072df71…` | `fd620c071d6d…` | 636×422, 30 fps, 38 fr, 32-bit | n | MI | `.MM...` | 1–19 |
| DUP02 | ES000080 | A4C | `ES00080 N_4CH_3` | `3c19faa40114…` | `7c4cbf3ba3f4…` | 636×434, 30 fps, 35 fr, 32-bit | N | MI | `..M...` | 1–20 |
| DUP02 | ES000178 | A4C | `ES000178 n_4CH_2` | `3c19faa40114…` | `7c4cbf3ba3f4…` | 636×434, 30 fps, 35 fr, 32-bit | n | MI | `..M...` | 1–17 |
| DUP03 | ES000072 | A4C | `ES00072 N_4CH_1` | `eb923883f11f…` | `cdca70802998…` | 636×434, 30 fps, 48 fr, 32-bit | N | non-MI | `......` | 1–24 |
| DUP03 | ES000196 | A4C | `ES000196 n_4CH_1` | `eb923883f11f…` | `cdca70802998…` | 636×434, 30 fps, 48 fr, 32-bit | n | non-MI | `......` | 1–24 |
| DUP04 | ES000059 | A2C | `ES00059 N_CH2_2` | `7d5cfe8867e1…` | `d079cdeb602b…` | 636×434, 30 fps, 65 fr, 24-bit | N | non-MI | `......` | 44–64 |
| DUP04 | ES000059 | A4C | `ES00059 N_4CH_2` | `5aaf34ed54a3…` | `d079cdeb602b…` | 636×434, 30 fps, 65 fr, 32-bit | N | non-MI | `......` | 1–21 |

Per group:

| Group | Relationship | Labels | Detail |
|---|---|---|---|
| DUP01 | `ES000089` (A4C) ≡ `ES000174` (A4C), byte-identical, 38 frames | **CONFLICT** | `ES000089` has no MI segment (non-MI). `ES000174` has MI in SEG9 and SEG14 (MI). Same cycle bounds (1–19). Their A2C videos are *not* similar (correlation < 0.89), and both A2C labels are non-MI. |
| DUP02 | `ES000080` ≡ `ES000178` (A4C), byte-identical, 35 frames | agree (both MI, SEG14) | cycle end differs (20 vs 17). **Their A2C videos are also near-identical** (`ES00080 N_2CH_2` vs `ES000178 N_2CH_1`, first-frame correlation 0.970; next-closest non-identical pair in the whole dataset is 0.905). A2C labels agree (both non-MI). Strongest evidence of the same person under two IDs. |
| DUP03 | `ES000072` ≡ `ES000196` (A4C), byte-identical, 48 frames | agree (both non-MI) | same cycle bounds (1–24). A2C not similar. |
| DUP04 | `ES000059` A4C ≡ `ES000059` A2C, same patient, different view folders, 65 frames | agree (non-MI) | Bytes differ (32-bit vs 24-bit container) but all 65 decoded frames are identical. The sheets give different cycles (A4C 1–21, A2C 44–64): the same clip is annotated at two different positions. So the "A2C" file is the A4C clip (or vice versa): which view it truly is, is **UNKNOWN — requires clarification**. |

Patterns worth noting (facts, not conclusions):
- In all three cross-patient pairs, one ID is a low-numbered `N` patient (89, 80, 72) and the other a
  high-numbered lowercase-`n` patient (174, 178, 196). Every lowercase-`n` patient has ID ≥ 153.
- Whether the paired IDs are the same person, or the same clip re-used by mistake, **cannot be
  determined from the data**: UNKNOWN — requires clarification.
- If the three pairs are the same person, the number of independent patients is at most 159, not 162. This
  matters because patient-level grouping by ID would put identical clips in both train and test.

## 5. Decisions that need your approval

Nothing below has been assumed or implemented.

**D1. Patient-level label rule.** Options, with resulting class counts on the 162 patients:

| Option | MI | non-MI | Note |
|---|---|---|---|
| A. A4C label only (README's 93/69) | 93 | 69 | Ignores A2C for labelling; all 162 patients labelled. |
| B. MI if **either** view is MI | 105 | 57 | Uses all 12 segments; the 2 A4C-only patients use A4C. |
| C. MI only if **both** views are MI (non-MI otherwise) | 68 | 92 | Leaves 2 A4C-only patients undefined. |
| D. Keep only concordant patients | 68 MI / 57 non-MI = 125 | | Drops 35 disagreements (+2 A4C-only); changes the population. |
| E. Per-view labels, no patient label (view-specific classification) | n/a | n/a | Then "patient-level evaluation" needs its own definition. |

My reading: B is the only rule that uses all annotated segments; A is the only one the README's
numbers support. The choice changes class balance materially (57 vs 92 non-MI), so it is yours to make.

**D2. Duplicates.** Options: keep all and only group them for splitting; keep one member per group and
drop the rest; or exclude the conflicting pair entirely. Which label is authoritative for
`ES000089`/`ES000174`? How to treat `ES000059` (one clip filed as two views)?

**D3. Grouping key for any future split.** Patient ID only, or a merged key (patient ID plus duplicate
group), so that `ES000089`/`ES000174`, `ES000080`/`ES000178`, `ES000072`/`ES000196` can never straddle folds?
(Recommendation to consider: the merged key. Not applied.)

**D4. Views to use.** A4C only, A2C only, or both? With both, the 2 A4C-only patients need a
rule (drop, or view-missing handling).

**D5. HMC-QU-TAU extension (30 A2C clips).** Include in the same pool, or hold out as an external
set? (In the A2C sheet, TAU clips are 12 MI / 18 non-MI.)

**D6. Filename flag `N`/`n`.** Meaning unknown; strongly associated with non-MI (audit R6/R7). Keep it
only as a leakage-check variable, never a feature? Should `N`/`n`/none be treated as a cohort/batch
variable in any stratification or robustness analysis?

**D7. Masks and annotated cycle.** Manifest carries mask availability and cycle bounds only. Whether
masks are used, and whether analysis uses whole videos or the annotated cycle, is not decided.

**D8. Outlier videos.** `ES00071 N` (A4C 60 fps MJPG 974×604; A2C 800×600), `ES00079 N` (A4C and A2C 1024×768):
include as-is, or exclude?

**D9. Repository hygiene.** `datasets/HMC-QU Dataset-Kaggle v1.0/` is untracked and not git-ignored
(~14 GB). Should I add an ignore rule? (Not changed.)

**D10. Your message was cut off** at the last "IMPORTANT:" in the duplicates section. I treated all duplicates as flag-only.
If there was an instruction there (for example "do not drop duplicates" or "report X"), please resend it.

## 6. Repo changes in this step

New files only; no existing file changed and the Fundus pipeline is untouched:

- `src/data_ingestion/echo_hmcqu_manifest.py` (read-only manifest/duplicate/label-rule builder)
- `tests/unit/test_echo_hmcqu_manifest.py` (9 tests: name parsing, label rule, duplicate grouping; pass)
- `outputs/reports/echo_hmcqu/*` (6 files above)
- `docs/echo_patient_manifest_report.md` (this document)

Not verified: the manifest builder was run and tested with `opencv-python` and `pytest` installed in
a scratch folder, because they are not installed in the active Python environment.
