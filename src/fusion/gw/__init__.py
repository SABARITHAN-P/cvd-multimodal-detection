"""
Classical class-conditional entropic Gromov-Wasserstein transport +
barycentric pseudo-target construction (Decision 021 / 021J).

This package implements ONLY:

    C_X, C_Y  ->  entropic GW  ->  coupling P  ->  barycentric 62-D pseudo-target

It deliberately does NOT implement Ridge regression, feature fusion, or any
downstream stage -- those remain separate, not-yet-implemented components
per Decision 021's own staged design (see docs/06_optimal_transport.md).

No deep learning is used anywhere in this package (project-wide constraint,
CLAUDE.md Section 2). The GW solver is the classical, log-domain-stabilized
entropic solver validated in the Decision 021I.1/021I.2 numerical POCs
(NumPy only).
"""
