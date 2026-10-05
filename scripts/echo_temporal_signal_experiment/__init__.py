"""
Echo Temporal-Signal Experiment (separate experimental study)
================================================================
A SECOND, independent Echo feature-extraction study, kept entirely apart
from the frozen/main Echo pipeline (src/feature_extraction/echo/,
src/preprocessing/echo/, src/pipelines/echo_pipeline.py). Nothing in that
frozen pipeline is modified or reimplemented by this package.

Goal: investigate whether alternative classical temporal-signal
constructions (ROI intensity statistics, gradient/edge signals,
frequency-domain descriptors -- see temporal_signals.py) combined with the
project's existing, UNMODIFIED Horizontal Visibility Graph + Hamming +
Ipsen-Mikhailov/HIM machinery (src.feature_extraction.echo.hvg,
src.feature_extraction.echo.him_distance, .temporal_resampling,
.healthy_reference) can improve Echo classification performance beyond the
frozen pipeline's first-order+GLCM signal set.

Every video is re-decoded and re-preprocessed from the original dataset
source (via src.preprocessing.echo.preprocessing.preprocess_video, reused
unmodified) -- no cached feature vectors from outputs/features/echo/ are
read or reused anywhere in this package. All outputs are written under
outputs/features/echo_experiment/ and outputs/evaluation/echo_experiment/,
never touching outputs/features/echo/ or outputs/evaluation/echo/.
"""
