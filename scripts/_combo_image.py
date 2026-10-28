"""One-off: build one image with (1) Accuracy bar chart for Fundus-only,
Echo-only, Multimodal and (2) real pooled ROC curves for all three, using
genuine per-patient prediction scores (re-run where no cache existed).
Delete after use."""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc

warnings.filterwarnings("ignore")
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import scripts.fundus_feature_search as fs
from scripts.fundus_feature_search import (
    load_cache, load_fold_split, build_feature_sets, classifier_registry, run_combo_fold,
)

N_REPEATS, N_FOLDS, SEED = 5, 5, 42

# ---------------------------------------------------------------------------
# 1. Fundus: rerun rgb_combined + ANOVA k=54 + random_forest across 25 folds,
#    pooling real y_val / y_score (fundus_feature_search.py never cached these).
# ---------------------------------------------------------------------------
print("Rebuilding Fundus pooled predictions (25 folds)...")
baseline_cache = load_cache("baseline")
rgb_cache = load_cache("rgb")
fundus_y_true, fundus_y_score = [], []
for repeat in range(N_REPEATS):
    for fold in range(N_FOLDS):
        train_ids, val_ids, y_train, y_val = load_fold_split(repeat, fold)
        normal_train_ids = [pid for pid, y in zip(train_ids, y_train) if y == 0]
        abnormal_train_ids = [pid for pid, y in zip(train_ids, y_train) if y == 1]
        sets = build_feature_sets(baseline_cache, rgb_cache, train_ids, val_ids, normal_train_ids, abnormal_train_ids)
        X_train, X_val = sets["rgb_combined"]
        clf = classifier_registry(SEED)["random_forest"]

        from sklearn.preprocessing import StandardScaler
        from sklearn.feature_selection import SelectKBest, f_classif
        from imblearn.over_sampling import SMOTE

        scaler = StandardScaler()
        X_train_t = scaler.fit_transform(X_train)
        X_val_t = scaler.transform(X_val)
        selector = SelectKBest(score_func=f_classif, k=54)
        X_train_t = selector.fit_transform(X_train_t, y_train)
        X_val_t = selector.transform(X_val_t)
        minority = int(min(np.bincount(y_train)))
        k_neighbors = min(5, minority - 1)
        if k_neighbors >= 1:
            smote = SMOTE(k_neighbors=k_neighbors, random_state=SEED)
            X_train_t, y_train_res = smote.fit_resample(X_train_t, y_train)
        else:
            y_train_res = y_train
        clf.fit(X_train_t, y_train_res)
        y_score = clf.predict_proba(X_val_t)[:, 1]
        fundus_y_true.extend(y_val.tolist())
        fundus_y_score.extend(y_score.tolist())
print(f"  pooled {len(fundus_y_true)} Fundus predictions")

# ---------------------------------------------------------------------------
# 2. Echo: already-cached real per-patient predictions, random_forest only.
# ---------------------------------------------------------------------------
echo_preds = pd.read_csv(REPO_ROOT / "outputs/evaluation/echo_experiment/A4C_A2C/topology_intensity_basic/predictions.csv")
echo_preds = echo_preds[echo_preds["classifier"] == "random_forest"]
echo_y_true = echo_preds["y_true"].tolist()
echo_y_score = echo_preds["y_score"].tolist()
print(f"  pooled {len(echo_y_true)} Echo predictions (from cache)")

# ---------------------------------------------------------------------------
# 3. Multimodal: rerun per-modality OT + Naive Bayes across 25 folds.
# ---------------------------------------------------------------------------
print("Rebuilding Multimodal pooled predictions (25 folds)...")
from scripts.multimodal_fusion_experiment.fundus_rgb_combined import build_rgb_combined_raw
from scripts.ot_metrics_naive_bayes.gw_single_value_experiment import _load_echo_cohort
from scripts.ot_metrics_naive_bayes.per_modality_combined_value_experiment import _modality_value
from sklearn.naive_bayes import GaussianNB

echo_normal, echo_abnormal = _load_echo_cohort()
multi_y_true, multi_y_score = [], []
for repeat in range(N_REPEATS):
    for fold in range(N_FOLDS):
        train_ids, val_ids, y_train, y_val = fs.load_fold_split(repeat, fold)
        id_to_label = dict(zip(train_ids, y_train))
        normal_train_ids = [p for p in train_ids if id_to_label[p] == 0]
        abnormal_train_ids = [p for p in train_ids if id_to_label[p] == 1]
        X_train, X_val, _ids = build_rgb_combined_raw(train_ids, val_ids, normal_train_ids, abnormal_train_ids)
        id_to_row = {p: i for i, p in enumerate(train_ids)}
        fundus_normal = X_train[[id_to_row[p] for p in normal_train_ids]]
        fundus_abnormal = X_train[[id_to_row[p] for p in abnormal_train_ids]]

        rows_train, rows_val = [], []
        for pid, vec in list(zip(train_ids, X_train)) + list(zip(val_ids, X_val)):
            label = id_to_label[pid] if pid in id_to_label else dict(zip(val_ids, y_val))[pid]
            value = _modality_value(vec, fundus_normal, fundus_abnormal)
            row = {"patient_id": pid, "label": label, "value": value}
            (rows_train if pid in id_to_label else rows_val).append(row)
        train_df, val_df = pd.DataFrame(rows_train), pd.DataFrame(rows_val)
        clf = GaussianNB()
        clf.fit(train_df[["value"]].values, train_df["label"].values)
        p = clf.predict_proba(val_df[["value"]].values)[:, 1]
        multi_y_true.extend(val_df["label"].tolist())
        multi_y_score.extend(p.tolist())
print(f"  pooled {len(multi_y_true)} Multimodal predictions")

# ---------------------------------------------------------------------------
# Build the combined figure
# ---------------------------------------------------------------------------
fpr_f, tpr_f, _ = roc_curve(fundus_y_true, fundus_y_score)
fpr_e, tpr_e, _ = roc_curve(echo_y_true, echo_y_score)
fpr_m, tpr_m, _ = roc_curve(multi_y_true, multi_y_score)
auc_f, auc_e, auc_m = auc(fpr_f, tpr_f), auc(fpr_e, tpr_e), auc(fpr_m, tpr_m)
print(f"Pooled AUC -- Fundus: {auc_f:.3f}, Echo: {auc_e:.3f}, Multimodal: {auc_m:.3f}")

acc = {"Fundus-only": 0.779, "Echo-only": 0.669, "Multimodal": 0.804}
colors = {"Fundus-only": "#1f77b4", "Echo-only": "#ff7f0e", "Multimodal": "#2ca02c"}

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

ax = axes[0]
labels = list(acc.keys())
vals = list(acc.values())
bars = ax.bar(labels, vals, color=[colors[l] for l in labels])
for i, v in enumerate(vals):
    ax.text(i, v + 0.02, f"{v:.3f}", ha="center", va="bottom", fontsize=11, fontweight="bold")
ax.set_ylim(0, 1.05)
ax.set_ylabel("Accuracy")
ax.set_title("Accuracy: Fundus-only vs. Echo-only vs. Multimodal")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

ax = axes[1]
ax.plot(fpr_f, tpr_f, color=colors["Fundus-only"], linewidth=2, label=f"Fundus-only (AUC = {auc_f:.3f})")
ax.plot(fpr_e, tpr_e, color=colors["Echo-only"], linewidth=2, label=f"Echo-only (AUC = {auc_e:.3f})")
ax.plot(fpr_m, tpr_m, color=colors["Multimodal"], linewidth=2, label=f"Multimodal (AUC = {auc_m:.3f})")
ax.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1, label="Chance")
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.set_title("ROC Curves (pooled across all folds)")
ax.legend(loc="lower right", fontsize=9)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

plt.tight_layout()
out = REPO_ROOT / "UCS2717-ProjectReport-LaTeX" / "images" / "accuracy_and_roc_combined.png"
plt.savefig(out, dpi=160)
print("saved", out)
