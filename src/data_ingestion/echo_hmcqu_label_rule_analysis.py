"""
HMC-QU Patient-Label-Rule Analysis (analysis only)
===================================================
Computes the factual consequences of candidate patient-level label rules from
the manifest built by ``echo_hmcqu_manifest.py``. It selects no rule, creates
no split, trains nothing and touches no dataset file. The only video access is
the optional quality check of the flagged outlier videos (decode + simple
statistics, nothing written).

Rules (three-valued logic, so a missing view is never silently imputed):
    A  patient = A4C video label
    B  MI if A4C = MI OR  A2C = MI
    C  MI if A4C = MI AND A2C = MI
    D  only patients whose A4C and A2C labels are equal
"""

import argparse
import math
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
from scipy.stats import fisher_exact

from src.core.exceptions import FeatureExtractionError
from src.data_ingestion.echo_hmcqu_manifest import DEFAULT_OUTPUT_DIR, REPO_ROOT

MI, NON_MI = "MI", "non-MI"
UNDEFINED, EXCLUDED_DISCORDANT, EXCLUDED_SINGLE_VIEW = "UNDEFINED", "EXCLUDED_DISCORDANT", "EXCLUDED_SINGLE_VIEW"
RULES = ("A", "B", "C", "D")
CV_FOLDS = 5  # the project's Fundus protocol: repeated stratified 5-fold


def load_manifest(path: Path = DEFAULT_OUTPUT_DIR / "patient_manifest.csv") -> pd.DataFrame:
    if not Path(path).exists():
        raise FeatureExtractionError(f"Manifest not found: {path} (run echo_hmcqu_manifest first)")
    return pd.read_csv(path, keep_default_na=False)


def patient_label(row: pd.Series, rule: str) -> str:
    """Label of one patient under one rule; UNDEFINED / EXCLUDED_* when the rule cannot assign one."""
    a4 = row["a4c_video_label"] if row["a4c_available"] else None
    a2 = row["a2c_video_label"] if row["a2c_available"] else None
    if rule == "A":
        return a4 if a4 else UNDEFINED
    if rule == "B":
        if a4 == MI or a2 == MI:
            return MI
        return NON_MI if (a4 == NON_MI and a2 == NON_MI) else UNDEFINED
    if rule == "C":
        if a4 == NON_MI or a2 == NON_MI:
            return NON_MI
        return MI if (a4 == MI and a2 == MI) else UNDEFINED
    if rule == "D":
        if a4 is None or a2 is None:
            return EXCLUDED_SINGLE_VIEW
        return a4 if a4 == a2 else EXCLUDED_DISCORDANT
    raise FeatureExtractionError(f"Unknown rule {rule!r}")


def label_all(manifest: pd.DataFrame) -> pd.DataFrame:
    out = manifest[["patient_id"]].copy()
    for r in RULES:
        out[f"rule_{r}"] = manifest.apply(lambda row: patient_label(row, r), axis=1)
    return out


def wilson_half_width(p: float, n: int, z: float = 1.96) -> float:
    """Half-width of the 95% Wilson interval for a proportion p observed on n patients."""
    if n <= 0:
        return float("nan")
    denom = 1 + z * z / n
    return z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom


def rule_summary(manifest: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """One row per rule: exact counts, composition and expected CV fold sizes."""
    dual = manifest["a4c_available"] & manifest["a2c_available"]
    discordant = manifest["label_agreement"] == "DISAGREE"
    rows = []
    for r in RULES:
        lab = labels[f"rule_{r}"]
        defined = lab.isin([MI, NON_MI])
        n_mi, n_non = int((lab == MI).sum()), int((lab == NON_MI).sum())
        n = n_mi + n_non
        small = min(n_mi, n_non)
        rows.append({
            "rule": r,
            "patients_in_manifest": len(manifest),
            "patients_labelled": n,
            "MI": n_mi, "non_MI": n_non,
            "MI_pct": round(100 * n_mi / n, 2), "non_MI_pct": round(100 * n_non / n, 2),
            "majority_class_share_pct": round(100 * max(n_mi, n_non) / n, 2),
            "imbalance_ratio_majority_to_minority": round(max(n_mi, n_non) / small, 3),
            "undefined_or_excluded": int((~defined).sum()),
            "undefined": int((lab == UNDEFINED).sum()),
            "excluded_discordant": int((lab == EXCLUDED_DISCORDANT).sum()),
            "excluded_single_view": int((lab == EXCLUDED_SINGLE_VIEW).sum()),
            "labelled_a4c_only": int((defined & manifest["a4c_available"] & ~manifest["a2c_available"]).sum()),
            "labelled_a2c_only": int((defined & ~manifest["a4c_available"] & manifest["a2c_available"]).sum()),
            "labelled_dual_view": int((defined & dual).sum()),
            "discordant_included": int((defined & discordant).sum()),
            "discordant_excluded": int((~defined & discordant).sum()),
            "cv5_val_MI_per_fold": f"{n_mi // CV_FOLDS}-{math.ceil(n_mi / CV_FOLDS)}",
            "cv5_val_nonMI_per_fold": f"{n_non // CV_FOLDS}-{math.ceil(n_non / CV_FOLDS)}",
            "cv5_train_MI_per_fold": f"{n_mi - math.ceil(n_mi / CV_FOLDS)}-{n_mi - n_mi // CV_FOLDS}",
            "cv5_train_nonMI_per_fold": f"{n_non - math.ceil(n_non / CV_FOLDS)}-{n_non - n_non // CV_FOLDS}",
            "sensitivity_ci95_halfwidth_at_p0.5_pooled": round(wilson_half_width(0.5, n_mi), 3),
            "specificity_ci95_halfwidth_at_p0.5_pooled": round(wilson_half_width(0.5, n_non), 3),
        })
    return pd.DataFrame(rows)


def disagreement_patterns(dis: pd.DataFrame) -> Dict[str, object]:
    """Direction, MI-segment counts and per-segment frequencies for the discordant patients."""
    a4_seg = {p.split("=")[0] for row in dis["a4c_segment_labels"] for p in row.split(";")}
    a2_seg = {p.split("=")[0] for row in dis["a2c_segment_labels"] for p in row.split(";")}
    direction = {"A4C_MI_A2C_nonMI": int(((dis.a4c_video_label == MI) & (dis.a2c_video_label == NON_MI)).sum()),
                 "A4C_nonMI_A2C_MI": int(((dis.a4c_video_label == NON_MI) & (dis.a2c_video_label == MI)).sum())}
    mi_side = dis.apply(lambda r: r.a4c_mi_segments if r.a4c_video_label == MI else r.a2c_mi_segments, axis=1)
    seg_freq: Dict[str, Dict[str, int]] = {"A4C_MI_A2C_nonMI": {}, "A4C_nonMI_A2C_MI": {}}
    for _, r in dis.iterrows():
        key = "A4C_MI_A2C_nonMI" if r.a4c_video_label == MI else "A4C_nonMI_A2C_MI"
        col = "a4c_segment_labels" if r.a4c_video_label == MI else "a2c_segment_labels"
        for p in r[col].split(";"):
            name, val = p.split("=")
            if val == MI:
                seg_freq[key][name] = seg_freq[key].get(name, 0) + 1
    return {"n": len(dis), "direction": direction,
            "mi_side_segment_count_distribution": {int(k): int(v) for k, v in mi_side.value_counts().sort_index().items()},
            "single_segment": int((mi_side == 1).sum()), "multiple_segments": int((mi_side >= 2).sum()),
            "mi_segment_frequency_by_direction": {k: dict(sorted(v.items(), key=lambda kv: -kv[1])) for k, v in seg_freq.items()},
            "a4c_segment_names": sorted(a4_seg), "a2c_segment_names": sorted(a2_seg)}


def flag_association(manifest: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """Filename-flag (any of N/n vs none) against each label, with a Fisher exact test (audit use only)."""
    flagged = manifest["a4c_filename_flag"].replace("", "none") != "none"
    rows = []
    views = {"A4C video label": manifest["a4c_video_label"],
             "A2C video label": manifest["a2c_video_label"]}
    for r in RULES:
        views[f"Rule {r} label"] = labels[f"rule_{r}"]
    for name, lab in views.items():
        ok = lab.isin([MI, NON_MI])
        t = pd.crosstab(flagged[ok], lab[ok]).reindex(index=[True, False], columns=[MI, NON_MI], fill_value=0)
        odds, p = fisher_exact(t.values)
        rows.append({"label": name, "n": int(ok.sum()),
                     "flagged_MI": int(t.loc[True, MI]), "flagged_nonMI": int(t.loc[True, NON_MI]),
                     "unflagged_MI": int(t.loc[False, MI]), "unflagged_nonMI": int(t.loc[False, NON_MI]),
                     "fisher_odds_ratio": round(float(odds), 4) if math.isfinite(odds) else "inf/0",
                     "fisher_p": float(f"{p:.3g}")})
    return pd.DataFrame(rows)


def check_outlier_videos(video_inventory: pd.DataFrame) -> pd.DataFrame:
    """Decodes flagged outlier videos and reports simple corruption indicators (nothing is written)."""
    try:
        import cv2
        import numpy as np
    except ImportError as exc:
        raise FeatureExtractionError("opencv-python is required for the outlier check") from exc
    out = video_inventory[(video_inventory.header_fps != 30.0) | (~video_inventory.height.isin([422, 434])) |
                          (video_inventory.codec != "RGB(uncompressed)")]
    rows = []
    for _, v in out.iterrows():
        cap = cv2.VideoCapture(str(REPO_ROOT / v.path))
        means, diffs, prev, n, black = [], [], None, 0, 0
        while True:
            ok, f = cap.read()
            if not ok:
                break
            g = f.mean(axis=2)
            n += 1
            means.append(float(g.mean()))
            black += int(g.max() == 0)
            if prev is not None:
                diffs.append(float(np.abs(g - prev).mean()))
            prev = g
        cap.release()
        rows.append({"video_id": v.video_id, "patient_id": v.patient_id, "view": v.view,
                     "resolution": f"{v.width}x{v.height}", "header_fps": v.header_fps, "codec": v.codec,
                     "bit_depth": v.bit_depth, "header_frames": v.header_frames, "decoded_frames": n,
                     "frame_count_matches_header": bool(v.header_frames == n), "all_frames_decoded": n > 0,
                     "all_black_frames": black, "mean_intensity_min": round(min(means), 2),
                     "mean_intensity_max": round(max(means), 2),
                     "mean_frame_to_frame_abs_diff": round(float(np.mean(diffs)), 3) if diffs else None,
                     "max_frame_to_frame_abs_diff": round(float(np.max(diffs)), 3) if diffs else None,
                     "cycle_start": v.cycle_start, "cycle_end": v.cycle_end,
                     "corruption_evidence": "none found" if (n == v.header_frames and black == 0) else "CHECK",
                     "disposition": "retain, with quality flag" if (n == v.header_frames and black == 0) else "REVIEW"})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description="HMC-QU label-rule analysis (analysis only).")
    ap.add_argument("--report-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = ap.parse_args()
    d = args.report_dir
    man = load_manifest(d / "patient_manifest.csv")
    labels = label_all(man)
    summary = rule_summary(man, labels)
    summary.to_csv(d / "label_rule_comparison.csv", index=False)
    labels.merge(man[["patient_id", "label_agreement", "dup_group_ids"]], on="patient_id").to_csv(
        d / "patient_labels_by_rule.csv", index=False)

    tau_free = ~man["a2c_tau_extension"]
    rule_summary(man[tau_free].reset_index(drop=True), labels[tau_free].reset_index(drop=True)).to_csv(
        d / "label_rule_comparison_excluding_tau_a2c_patients.csv", index=False)

    flag_association(man, labels).to_csv(d / "filename_flag_association.csv", index=False)
    check_outlier_videos(pd.read_csv(d / "video_inventory.csv", keep_default_na=False)).to_csv(
        d / "outlier_video_check.csv", index=False)
    print(summary.T.to_string())


if __name__ == "__main__":
    main()
