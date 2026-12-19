"""
Re-creates the 25 fundus CV split files (outputs/features/fundus/repeat_r/fold_f/{train,val}_features.csv,
patient_id + label only) when they are missing from the workspace.

Same recipe as the Phase-1 pipeline: RepeatedStratifiedKFold(5 splits, 5 repeats, seed 42) over the
97 valid patients, labels from the clinical Excel 'Status' column.  The original row order of the
Phase-1 patient table is not stored in the repo, so patients are taken in sorted patient_id order.
The folds are therefore a faithful re-draw, not guaranteed identical to the Phase-1 folds.
Existing split files are never overwritten.
"""
import pickle
from pathlib import Path

import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold

ROOT = Path(__file__).resolve().parents[2]
XLSX = ROOT / "datasets/fundus_aiims/CVD PROJECT DATA (FUNDUS+ECG)/CVD PROJECT DATA (FUNDUS+ECG).xlsx"
HIST = ROOT / "outputs/fundus_search_cache/rgb_histograms.pkl"
OUT = ROOT / "outputs/features/fundus"


def main() -> None:
    ids = sorted(pickle.load(open(HIST, "rb"))["histograms"].keys())
    ex = pd.read_excel(XLSX)
    ex["patient_id"] = ex["Patient code"].astype(str).str.strip().str.upper()
    lab = ex.set_index("patient_id")["Status"].astype(str).str.strip().str.title().map({"Normal": 0, "Abnormal": 1})
    df = pd.DataFrame({"patient_id": ids, "label": [lab[i] for i in ids]})
    assert df["label"].notna().all()
    df["label"] = df["label"].astype(int)
    print(f"{len(df)} patients: {(df.label == 0).sum()} Normal, {(df.label == 1).sum()} Abnormal")
    spl = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42)
    for k, (tr, va) in enumerate(spl.split(df, df["label"].to_numpy())):
        d = OUT / f"repeat_{k // 5}" / f"fold_{k % 5}"
        d.mkdir(parents=True, exist_ok=True)
        for name, idx in (("train", tr), ("val", va)):
            p = d / f"{name}_features.csv"
            if not p.exists():
                df.iloc[idx].to_csv(p, index=False)


if __name__ == "__main__":
    main()
