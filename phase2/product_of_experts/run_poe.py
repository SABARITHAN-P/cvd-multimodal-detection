"""
Phase 2 -- Product-of-Experts fusion of per-modality OT evidence.

Experiments (all fit on training folds only):
  A. fundus_only   : fundus expert alone (PoE with M=1), 25 folds (5x5), real data.
  B. echo_only     : echo expert alone (PoE with M=1), 5x5 stratified CV on the 104 roster.
  C. poe_matched_SIM : PoE of both experts where each validation fundus patient is paired
                    with an echo patient of the SAME CLASS from the echo validation fold.
                    The cohorts are unpaired, so this pairing uses the label.  It is a
                    simulation / upper bound, NOT a clinical result.
  D. poe_random_CONTROL : same but the echo partner is drawn irrespective of class.  It shows
                    what fusion does when the partner carries no patient-specific information.

Usage:  python -m phase2.product_of_experts.run_poe [--prior balanced|empirical]
"""
import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore")
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

import scripts.fundus_feature_search as fundus_search
from scripts.multimodal_fusion_experiment.fundus_rgb_combined import build_rgb_combined_raw
from src.evaluation.metrics import compute_fold_metrics
from src.evaluation.report import aggregate_metrics
from phase2.product_of_experts.ot_latent import latent_codes
from phase2.product_of_experts.poe import GaussianExpert, class_log_prior, poe_posterior

OUT = REPO_ROOT / "outputs/evaluation/phase2_product_of_experts"
OUT.mkdir(parents=True, exist_ok=True)
N_REP, N_FOLD = 5, 5


def load_echo():
    from scripts.ot_metrics_naive_bayes.echo_full_him_lookup import load_fixed_echo_full_him_vectors
    vecs, _ = load_fixed_echo_full_him_vectors()
    roster = pd.read_csv(REPO_ROOT / "outputs/reports/echo_hmcqu/echo_ot_roster.csv")
    roster = roster[roster["role"].isin(["R", "T_GENOT_target"])]
    ids = roster["patient_id"].tolist()
    y = (roster["role"] == "T_GENOT_target").astype(int).values
    return ids, np.stack([vecs[i] for i in ids]), y


def _score(y, p, name, rep, fold, extra=None):
    m, _ = compute_fold_metrics(y, (p >= 0.5).astype(int), p)
    return {"repeat": rep, "fold": fold, "classifier": name, **m, **(extra or {})}


def run(prior: str, with_echo: bool):
    balanced = prior == "balanced"
    echo = load_echo() if with_echo else None
    rng = np.random.default_rng(42)
    recs = []

    # echo folds are produced first so fundus fold (r,f) can borrow echo fold (r,f)
    echo_fold = {}
    if echo is not None:
        _, XE, yE = echo
        for r in range(N_REP):
            skf = StratifiedKFold(N_FOLD, shuffle=True, random_state=42 + r)
            for f, (tr, va) in enumerate(skf.split(XE, yE)):
                ZtrE, ZvaE = latent_codes(XE[tr], yE[tr], XE[va])
                exp = GaussianExpert().fit(ZtrE, yE[tr])
                lp = class_log_prior(yE[tr], balanced)
                p = poe_posterior([exp.log_lik(ZvaE)], lp)
                recs.append(_score(yE[va], p, "echo_only", r, f))
                echo_fold[(r, f)] = (exp, ZvaE, yE[va])
                print(f"echo r{r} f{f}", flush=True)

    for r in range(N_REP):
        for f in range(N_FOLD):
            tr_ids, va_ids, ytr, yva = fundus_search.load_fold_split(r, f)
            ytr, yva = np.asarray(ytr), np.asarray(yva)
            n_ids = [p for p, l in zip(tr_ids, ytr) if l == 0]
            a_ids = [p for p, l in zip(tr_ids, ytr) if l == 1]
            Xtr, Xva, _ = build_rgb_combined_raw(tr_ids, va_ids, n_ids, a_ids)
            Ztr, Zva = latent_codes(Xtr, ytr, Xva)
            exp_f = GaussianExpert().fit(Ztr, ytr)
            lp = class_log_prior(ytr, balanced)
            ll_f = exp_f.log_lik(Zva)
            recs.append(_score(yva, poe_posterior([ll_f], lp), "fundus_only", r, f))
            print(f"fundus r{r} f{f}", flush=True)

            if echo is not None:
                exp_e, ZvaE, yvaE = echo_fold[(r, f)]
                # echo expert prior must match: reuse the same log-prior (PoE uses p(c)^(1-M))
                ll_e = exp_e.log_lik(ZvaE)
                for name, pick in (("poe_matched_SIM", "matched"), ("poe_random_CONTROL", "random")):
                    idx = np.empty(len(yva), dtype=int)
                    for i, yi in enumerate(yva):
                        pool = np.where(yvaE == yi)[0] if pick == "matched" else np.arange(len(yvaE))
                        idx[i] = rng.choice(pool)
                    p = poe_posterior([ll_f, ll_e[idx]], lp)
                    recs.append(_score(yva, p, name, r, f))

    df = pd.DataFrame(recs)
    tag = f"prior_{prior}"
    df.to_csv(OUT / f"per_fold_{tag}.csv", index=False)
    summ = aggregate_metrics(df, confidence_level=0.95)
    summ["non_degenerate"] = (summ["recall_mean"] >= 0.3) & (summ["specificity_mean"] >= 0.3)
    summ.to_csv(OUT / f"summary_{tag}.csv", index=False)
    cols = ["classifier", "n_folds", "accuracy_mean", "accuracy_std", "recall_mean", "specificity_mean",
            "f1_mean", "balanced_accuracy_mean", "roc_auc_mean", "mcc_mean", "non_degenerate"]
    print(summ[[c for c in cols if c in summ.columns]].to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--prior", choices=["balanced", "empirical"], default="balanced")
    ap.add_argument("--no-echo", action="store_true")
    a = ap.parse_args()
    run(a.prior, with_echo=not a.no_echo)
