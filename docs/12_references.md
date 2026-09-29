# 12_references.md

## Key Papers

### Optimal Transport / multimodal translation (see docs/06_optimal_transport.md)

- **Klein, D. et al., "GENOT: Entropic (Gromov) Wasserstein Flow Matching..."** — the
  primary source investigated for the Fundus→Echo translation problem. Established the
  mathematical distinction between linear entropic OT (LEOT), quadratic entropic OT / GW
  (QEOT), and fused GW (EFGW); confirmed GW handles incomparable source/target spaces
  (p ≠ q) without a cross-domain cost. Its own neural generator (GENOT-Q/F, a conditional
  flow-matching model) was **investigated in depth but ultimately not adopted**, because it
  requires a trainable neural network, conflicting with this project's no-deep-learning
  constraint (`CLAUDE.md` §2). The paper's own Appendix F.2 describes a classical baseline,
  **GW-LR / FGW-LR** ("discrete GW extended out-of-sample with linear regression"), which
  is the direct source for this project's adopted classical methodology: GW coupling →
  barycentric pseudo-targets → linear (here, Ridge) regression for out-of-sample extension.

- **Sebbouh, O., Cuturi, M., Peyré, G., "Structured Transforms Across Spaces with
  Cost-Regularized Optimal Transport," AISTATS 2024** (arXiv:2311.05788) — investigated as a
  possible classical GW out-of-sample mechanism. Its mechanism requires a **learned linear
  transform** between the two spaces with a cost evaluated post-transformation — a
  structurally different requirement from this project's frozen, precomputed, arbitrary
  intra-domain cost matrices `C_X`/`C_Y`. **Found not directly applicable** to this project's
  cost structure; not adopted.

- **Perrot, M., Courty, N., Flamary, R., Habrard, A., "Mapping Estimation for Discrete
  Optimal Transport," NeurIPS 2016** — a genuine, verified out-of-sample mapping mechanism,
  but for **linear** OT (requiring a direct cross-domain cost `c(x,y)`), not GW. Not directly
  applicable to this project's incomparable-space (no cross-domain cost) setting; not
  adopted.

### Echo feature methodology (frozen, unaffected by the above)

- **Jurman, G., Visintainer, R., Filosi, M., Riccadonna, S., Furlanello, C., "The HIM glocal
  metric and kernel for network comparison and classification"** (arXiv:1201.2931v3) — source
  for the Hamming, Ipsen-Mikhailov, and combined HIM distance formulas used throughout the
  Echo pipeline and in the Echo intra-domain cost `C_Y` (Decision 019).
- **Ipsen, M., Mikhailov, A., "Evolutionary reconstruction of networks"**
  (arXiv:nlin/0111023v1) — underlying spectral-density model for the Ipsen-Mikhailov
  component of HIM.
- **Chavan, V., Ranjan, A., Shrivastav, S., Janardhanan, R., "EMD and Horizontal Visibility
  Graph Based Disease Tagging for Covid-Positive Chest Radiographs"** — source for the
  Horizontal Visibility Graph construction and the representative-selection principle
  underlying the Echo healthy-reference algorithm.

## Mathematical Equations

See `docs/06_optimal_transport.md` for the complete, currently-proposed set of equations
governing `C_X`, `C_Y`, the class-conditional GW coupling, barycentric pseudo-target
construction, and the Ridge out-of-sample regression.

## Datasets

See `CLAUDE.md` §6/§7 ("Dataset Description") for the Fundus AIIMS, Echo AIIMS, and Echo
Public (HMC-QU) dataset descriptions.

## Implementation References

None yet — no code implementing the methodology in `docs/06_optimal_transport.md` has been
written. `src/fusion/` remains stub-only (`README.md`, `TODO.md`, `__init__.py`) pending
explicit project/supervisor sign-off on Decision 021.
