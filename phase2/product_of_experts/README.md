# Phase 2: Product-of-Experts fusion of per-modality OT evidence

## Pipeline
1. **Separate OT per modality** (`ot_latent.py`): unbalanced entropic Sinkhorn (eps=0.01, reg_m=0.5,
   Euclidean cost, uniform mass), fundus 108-D RGB EMD vector and echo 62-D HIM vector, each against its
   own Normal/Abnormal training pools. No cross-modal matching, no Gromov-Wasserstein.
2. **Shared latent space**: every patient becomes z = (c_N, c_A), the transport cost under the
   "normal" and "abnormal" hypotheses, standardised with training-fold statistics. Both modalities share
   the same 2-D space with the same meaning. Training patients use leave-one-out pools.
3. **Experts** (`poe.py`): class-conditional Gaussian per modality over z (shrinkage covariance, uniform
   class prior, chosen a priori because of the 78/19 imbalance).
4. **PoE**: p(c | z_f, z_e) proportional to p(c)^(1-M) * prod_m p(c | z_m). A missing modality is left out of the product.

Run: `python -m phase2.product_of_experts.run_poe --prior balanced` (results in `outputs/evaluation/phase2_product_of_experts/`).
Fundus folds: `rebuild_fundus_folds.py` re-draws the 25 splits if they are missing.

## Results (balanced prior, mean over 25 folds; fundus 5x5 CV, echo 5x5 CV on the 104 roster)
| Setting | Acc | Recall | Spec | Bal.Acc | AUC | MCC |
|---|---|---|---|---|---|---|
| fundus expert (real) | 0.783 | 0.463 | 0.861 | 0.662 | 0.697 | 0.349 |
| echo expert (real) | 0.659 | 0.846 | 0.360 | 0.603 | 0.690 | 0.246 |
| PoE, same-class pairing (SIMULATION) | 0.579 | 0.710 | 0.546 | 0.628 | 0.734 | 0.211 |
| PoE, random pairing (CONTROL) | 0.464 | 0.637 | 0.421 | 0.529 | 0.596 | 0.051 |

## Caveats (must accompany any use of these numbers)
- The fundus and echo cohorts are **unpaired**. Fused rows are simulations. The same-class pairing uses the label
  and is an optimistic upper bound, not a clinical result. The random pairing is the control.
- Only the "real" rows (fundus, echo) are genuine cross-validated results. Their PoE is a single expert.
- Fundus folds were re-drawn with the Phase-1 recipe (seed 42) but the original patient row order is not stored,
  so they may differ from the Phase-1 folds.
- Echo features use one fixed healthy reference chosen from the 40 Normal roster patients, not rebuilt per fold.
- The balanced prior was fixed before running. No other setting was tried, but this is still one configuration on the same folds.
- POT's compiled module is blocked by Windows Application Control on this machine, so a numpy Sinkhorn is used.
