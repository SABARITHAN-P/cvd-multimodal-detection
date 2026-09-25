# Echo Preprocessing

Production HMC-QU Echo video preprocessing (methodology: `docs/echo_preprocessing_design.md`).

- `video_reader.py`: decodes one `.avi` (BGR, no resizing/resampling) and computes its MD5.
- `frame_sampler.py`: `M = min(24, F)`, `indices = round(linspace(0, F-1, M))` (endpoint-inclusive, no duplication).
- `sector.py`: automatic fan-sector detection ("Strategy-D") within a constrained geometry envelope; boolean sector mask.
- `preprocessing.py`: sector bounding box, grayscale, sector-only [0,1] normalization, aspect-preserving resize + padding to 192x192, QC flags/metadata, and the mask-aware call into `src/feature_extraction/echo/frame_features.py`.

Everything is deterministic and label-independent. Technical failures give `qc_status="rejected"` with a recorded reason; unusual-but-valid videos are kept and flagged.
