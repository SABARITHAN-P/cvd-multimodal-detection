"""
2D-Fundus / 3D-Echo Feature-Level Fusion via Binomial (Logistic) Probability Projection
===========================================================================================
NEW, SEPARATE experimental study (branch: experiment/2d3d-binomial-fusion). Does NOT
modify, reuse the cached outputs of, or interrupt the frozen main pipeline or the
existing OT+Binomial decision-level fusion experiment.

Idea (per explicit user/supervisor request): keep Fundus as a genuinely 2D feature
(4 views x 3 radial bands, from FFT+EMD) and Echo as a genuinely 3D feature (2 views x
3 intensity channels x S temporal segments, from HVG+HIM applied per segment instead of
once per whole video). Because Fundus and Echo patients are unpaired, Optimal Transport
still estimates an Echo-style 3D tensor for every Fundus patient. Both the (real) Fundus
2D tensor and the (OT-estimated) Echo 3D tensor are then projected into a SHARED
Bernoulli/binomial probability space -- not via decision-level late fusion, but via
small per-group Logistic Regressions (Logistic Regression's output IS a Bernoulli
probability) -- one LR per Fundus band (3) and one LR per Echo channel (3), giving two
length-3 probability vectors. These are concatenated into one 6-D fused feature vector
and classified ONCE by a single final classifier -- genuine feature-level fusion, not
decision-level, with the binomial/Bernoulli projection doing the "bring both into the
same latent space" job.

Modules:
    fundus_2d_features.py   -- Fundus 2D (view x band) EMD-to-healthy grid.
    echo_3d_features.py     -- Echo 3D (view x channel x segment) segment-wise HIM grid.
    ot_bridge.py            -- Class-conditional GW coupling + Ridge mapping, Fundus 2D
                                (flattened) -> Echo 3D (flattened) space.
    binomial_projector.py   -- Per-group Logistic Regression projection into the shared
                                3-D Bernoulli probability space, for each modality.
    run_experiment.py       -- Full 25-fold orchestration and evaluation.
"""
