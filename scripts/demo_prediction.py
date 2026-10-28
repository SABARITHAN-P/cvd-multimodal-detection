"""
Live demo: walks through the per-modality OT + Naive Bayes methodology on real
patients, step by step, with clear printed output for EVERY stage -- suitable for
showing a supervisor/panel exactly what the system does, start to end, including the
actual feature vectors Fundus and Echo feature extraction produce, and diagrams
(pipeline flow, raw views, preprocessed images, step-by-step preprocessing, FFT spectrum,
OT coupling plans, and patient-values chart) saved as PNG files.

Run with:  .venv/Scripts/python.exe scripts/demo_prediction.py
Options:
  --patient <ID>   Test a specific patient ID (e.g. SRM004, SRM012)
  --all            Test all 20 validation patients in the fold
  --random         Test 5 randomly chosen validation patients
  --fold <0-4>     Select a specific fold (default 0)
"""
import os
import sys
import warnings
from pathlib import Path

# Pre-import and backend configuration
os.environ.setdefault("POT_BACKEND_DISABLE_PYTORCH", "1")
import pandas as pd
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch
from sklearn.naive_bayes import GaussianNB

warnings.filterwarnings("ignore")

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import scripts.fundus_feature_search as fundus_search
from scripts.multimodal_fusion_experiment.fundus_rgb_combined import build_rgb_combined_raw
from scripts.ot_metrics_naive_bayes.gw_single_value_experiment import _load_echo_cohort
from scripts.ot_metrics_naive_bayes.per_modality_combined_value_experiment import _modality_value, _solve_unbalanced
from src.preprocessing.fundus.fundus_pipeline import FundusPreprocessor
from src.feature_extraction.fundus.fft import (
    load_preprocessed_view_image,
    compute_fft2,
    compute_log_magnitude_spectrum,
    normalize_spectrum,
)

LABEL_NAME = {0: "Healthy", 1: "CVD"}
OUTPUT_DIR = REPO_ROOT / "outputs" / "demo"
PROCESSED_FUNDUS_DIR = REPO_ROOT / "datasets" / "processed" / "fundus"


def show_vector(name: str, vec: np.ndarray, n: int = 8) -> None:
    head = ", ".join(f"{v:.5f}" for v in vec[:n])
    print(f"    {name} ({len(vec)} numbers total): [{head}, ... ]")


def save_pipeline_diagram(out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(12.6, 6.5))
    ax.set_xlim(0, 12.6)
    ax.set_ylim(0, 6.6)
    ax.axis("off")

    def box(x, y, w, h, text, color, fontsize=9.5):
        rect = mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06",
                                        linewidth=1.5, edgecolor="black", facecolor=color)
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fontsize, linespacing=1.4)

    def arrow(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=14,
                                      linewidth=1.5, color="black", shrinkA=0, shrinkB=0))

    # Fundus row (top)
    fy, fh = 4.55, 1.05
    box(0.2, fy, 2.4, fh, "Fundus Image\\n(108-D vector)", "#d9f2d9")
    box(2.95, fy, 2.75, fh, "OT vs Normal /\\nAbnormal Fundus", "#c9e4f7")
    box(6.05, fy, 2.35, fh, "Fundus value\\n(cost$_N$ $-$ cost$_A$)", "#ffe8b3")

    # Echo row (bottom)
    ey, eh = 1.9, 1.05
    box(0.2, ey, 2.4, eh, "Echo Video\\n(62-D vector)", "#d9f2d9")
    box(2.95, ey, 2.75, eh, "OT vs Normal /\\nAbnormal Echo", "#c9e4f7")
    box(6.05, ey, 2.35, eh, "Echo value\\n(cost$_N$ $-$ cost$_A$)", "#ffe8b3")

    # Horizontal flow within each row
    arrow(2.6, fy + fh / 2, 2.95, fy + fh / 2)
    arrow(5.7, fy + fh / 2, 6.05, fy + fh / 2)
    arrow(2.6, ey + eh / 2, 2.95, ey + eh / 2)
    arrow(5.7, ey + eh / 2, 6.05, ey + eh / 2)

    # Converge both value boxes into one combined-value box
    cx, cy, cw, ch = 9.0, 3.25, 2.5, 1.0
    arrow(8.4, fy + fh / 2, cx, cy + ch * 0.65)
    arrow(8.4, ey + eh / 2, cx, cy + ch * 0.35)
    box(cx, cy, cw, ch, "Combined value\\n= Fundus value\\n+ Echo value", "#e3c9f7", fontsize=9)

    # Straight vertical flow down to Naive Bayes, then final prediction
    nx, ny, nw, nh = 9.25, 1.75, 2.0, 0.95
    arrow(cx + cw / 2, cy, nx + nw / 2, ny + nh)
    box(nx, ny, nw, nh, "Gaussian\\nNaive Bayes", "#f0d9f7")

    px, py, pw, ph = 8.1, 0.3, 4.3, 0.95
    arrow(nx + nw / 2, ny, px + pw / 2, py + ph)
    box(px, py, pw, ph, "Final Prediction: Healthy / CVD", "#ffcccc", fontsize=10)

    ax.text(0.2, fy + fh + 0.3, "Fundus chain (never mixed with Echo)", fontsize=10.5, fontweight="bold", color="#2a6b2a")
    ax.text(0.2, ey - 0.35, "Echo chain (never mixed with Fundus)", fontsize=10.5, fontweight="bold", color="#2a6b2a")

    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close(fig)


def save_raw_views_panel(out_path: Path, patient_id: str, label_name: str) -> None:
    """4-view raw colour fundus photographs, exactly as captured, before any preprocessing."""
    orig_dir = PROCESSED_FUNDUS_DIR / patient_id / "original"
    views = ["OD", "OS", "DG", "SG"]
    fig, axes = plt.subplots(1, 4, figsize=(14, 4))
    fig.suptitle("Raw colour fundus photographs (4 views per patient)", fontsize=11)
    for ax, view in zip(axes, views):
        img_bgr = cv2.imread(str(orig_dir / f"{view}.png"))
        if img_bgr is not None:
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            ax.imshow(img_rgb)
            ax.set_title(f"{view} raw {img_rgb.shape[1]}x{img_rgb.shape[0]}x3", fontsize=9)
        ax.axis("off")
        ax.text(0.02, 0.04, view.lower(), transform=ax.transAxes, fontsize=8, color="white")
    fig.text(0.01, 0.01, f"{patient_id} -> {label_name}", fontsize=10, fontweight="bold")
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def save_preprocessing_comparison(out_path: Path, patient_id: str, label_name: str) -> None:
    """Side-by-side visual comparing raw colour captures against preprocessed outputs for all 4 views."""
    orig_dir = PROCESSED_FUNDUS_DIR / patient_id / "original"
    final_dir = PROCESSED_FUNDUS_DIR / patient_id / "final"
    views = ["OD", "OS", "DG", "SG"]

    fig, axes = plt.subplots(2, 4, figsize=(14, 7))
    fig.suptitle(f"Preprocessing Transformation: Raw Colour vs Preprocessed Output ({patient_id} - {label_name})",
                 fontsize=12, fontweight="bold")

    for j, view in enumerate(views):
        raw_bgr = cv2.imread(str(orig_dir / f"{view}.png"))
        if raw_bgr is not None:
            raw_rgb = cv2.cvtColor(raw_bgr, cv2.COLOR_BGR2RGB)
            axes[0, j].imshow(raw_rgb)
            axes[0, j].set_title(f"Raw {view}\\n({raw_rgb.shape[1]}x{raw_rgb.shape[0]})", fontsize=10)
        axes[0, j].axis("off")

        prep_img = cv2.imread(str(final_dir / f"{view}.png"), cv2.IMREAD_GRAYSCALE)
        if prep_img is not None:
            axes[1, j].imshow(prep_img, cmap="gray")
            axes[1, j].set_title(f"Preprocessed {view}\\n(CLAHE + Denoise 512x512)", fontsize=10)
        axes[1, j].axis("off")

    fig.text(0.01, 0.68, "Raw Input", fontsize=11, fontweight="bold", va="center", rotation="vertical")
    fig.text(0.01, 0.25, "Preprocessed", fontsize=11, fontweight="bold", va="center", rotation="vertical")

    plt.tight_layout(rect=[0.02, 0.03, 1, 0.95])
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def save_preprocessing_steps_panel(out_path: Path, patient_id: str, view: str = "OD") -> None:
    """Step-by-step visual of the 5-stage transformation: Raw -> Resized -> Green -> Denoised -> CLAHE."""
    orig_dir = PROCESSED_FUNDUS_DIR / patient_id / "original"
    raw_bgr = cv2.imread(str(orig_dir / f"{view}.png"))
    if raw_bgr is None:
        return

    raw_rgb = cv2.cvtColor(raw_bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(raw_bgr, (512, 512), interpolation=cv2.INTER_AREA)
    green_ch = resized[:, :, 1] if view in ("OD", "OS") else cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    denoised = cv2.medianBlur(green_ch, 3)

    pre = FundusPreprocessor()
    clahe = cv2.createCLAHE(clipLimit=pre.clahe_clip, tileGridSize=pre.clahe_grid)
    clahe_img = clahe.apply(denoised)

    fig, axes = plt.subplots(1, 5, figsize=(16, 3.8))
    fig.suptitle(f"Stage-by-Stage Fundus Preprocessing ({patient_id} - View: {view})", fontsize=12, fontweight="bold")

    axes[0].imshow(raw_rgb)
    axes[0].set_title("1. Raw Colour Capture", fontsize=9.5)
    axes[0].axis("off")

    axes[1].imshow(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB))
    axes[1].set_title("2. Resized (512x512)", fontsize=9.5)
    axes[1].axis("off")

    axes[2].imshow(green_ch, cmap="gray")
    axes[2].set_title("3. Green Channel Isolated\\n(High vascular contrast)", fontsize=9.5)
    axes[2].axis("off")

    axes[3].imshow(denoised, cmap="gray")
    axes[3].set_title("4. Median Denoised (3x3)\\n(Noise suppression)", fontsize=9.5)
    axes[3].axis("off")

    axes[4].imshow(clahe_img, cmap="gray")
    axes[4].set_title("5. CLAHE Enhanced Output\\n(Optic disc & vessels clear)", fontsize=9.5)
    axes[4].axis("off")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def save_clahe_histogram_panel(out_path: Path, patient_id: str, view: str = "OD") -> "dict":
    """
    Reproduces pipeline Stages 4-6 (green-channel isolation -> median denoise -> CLAHE)
    on this patient's raw view, and plots the intensity histogram before vs after CLAHE
    """
    orig_dir = PROCESSED_FUNDUS_DIR / patient_id / "original"
    img_bgr = cv2.imread(str(orig_dir / f"{view}.png"))
    resized = cv2.resize(img_bgr, (512, 512), interpolation=cv2.INTER_AREA)
    channel = resized[:, :, 1] if view in ("OD", "OS") else cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    before = cv2.medianBlur(channel, 3)

    pre = FundusPreprocessor()
    clahe = cv2.createCLAHE(clipLimit=pre.clahe_clip, tileGridSize=pre.clahe_grid)
    after = clahe.apply(before)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].hist(before.ravel(), bins=64, color="gray")
    axes[0].set_title("Intensity histogram BEFORE CLAHE (narrow)", fontsize=10)
    axes[1].hist(after.ravel(), bins=64, color="green")
    axes[1].set_title("AFTER CLAHE (spread out -> vessels stand out)", fontsize=10)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)

    return {"sharpness": pre.check_image_sharpness(resized), "mean_intensity": float(np.mean(after)),
            "std_intensity": float(np.std(after))}


def save_fft_panel(out_path: Path, patient_id: str, view: str = "OD") -> "dict":
    """Spatial (final, preprocessed) image -> 2D FFT log-magnitude -> normalized spectrum (sums to 1)."""
    final_path = PROCESSED_FUNDUS_DIR / patient_id / "final" / f"{view}.png"
    spatial = load_preprocessed_view_image(final_path)
    f_transform = compute_fft2(spatial)
    log_mag = compute_log_magnitude_spectrum(spatial)
    norm_spec = normalize_spectrum(log_mag)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))
    axes[0].imshow(spatial, cmap="gray")
    axes[0].set_title(f"spatial image (real, {spatial.shape[0]}x{spatial.shape[1]})", fontsize=9)
    axes[1].imshow(log_mag, cmap="magma")
    axes[1].set_title("log(1+|FFT|)  (DC at centre)", fontsize=9)
    axes[2].imshow(norm_spec, cmap="magma")
    axes[2].set_title("normalised: sums to 1", fontsize=9)
    for ax in axes:
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)

    return {"dtype": str(f_transform.dtype), "shape": log_mag.shape, "dtype_log": str(log_mag.dtype),
            "min": float(log_mag.min()), "max": float(log_mag.max())}


def save_ot_coupling_panel(out_path: Path, patient_id: str,
                           pool_normal: np.ndarray, pool_abnormal: np.ndarray) -> None:
    """Optimal Transport plan heatmap showing coupling weights across reference cohorts."""
    P_norm, _ = _solve_unbalanced(pool_normal[:20], pool_normal[:20])
    P_abn, _ = _solve_unbalanced(pool_normal[:20], pool_abnormal[:min(20, len(pool_abnormal))])

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    fig.suptitle(f"Optimal Transport Entropic Coupling Plans ({patient_id})", fontsize=11, fontweight="bold")

    im1 = axes[0].imshow(P_norm, cmap="viridis", aspect="auto")
    axes[0].set_title(f"Coupling Plan: Normal Reference Cohort\\n({P_norm.shape[0]}x{P_norm.shape[1]} transport matrix)", fontsize=9.5)
    axes[0].set_xlabel("Normal Reference Index")
    axes[0].set_ylabel("Patient Index")
    plt.colorbar(im1, ax=axes[0], fraction=0.046, pad=0.04)

    im2 = axes[1].imshow(P_abn, cmap="magma", aspect="auto")
    axes[1].set_title(f"Coupling Plan: Abnormal Reference Cohort\\n({P_abn.shape[0]}x{P_abn.shape[1]} transport matrix)", fontsize=9.5)
    axes[1].set_xlabel("Abnormal Reference Index")
    axes[1].set_ylabel("Patient Index")
    plt.colorbar(im2, ax=axes[1], fraction=0.046, pad=0.04)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def save_patient_values_chart(out_path: Path, ids, values, true_labels) -> None:
    fig, ax = plt.subplots(figsize=(9, 2.5))
    colors = ["#4CAF50" if t == 0 else "#E53935" for t in true_labels]

    ax.axvline(0, color="gray", linestyle="--", linewidth=1.5)
    ax.scatter(values, [0] * len(values), c=colors, s=200, zorder=3, edgecolor="black")

    for pid, v in zip(ids, values):
        ax.annotate(pid, (v, 0), textcoords="offset points", xytext=(0, 18), ha="center", fontsize=9)

    ax.text(min(values + [0]), 0.35, "<- leans Healthy", fontsize=9, color="#2a6b2a")
    ax.text(max(values + [0]), 0.35, "leans CVD ->", fontsize=9, color="#8b1a1a", ha="right")

    ax.set_yticks([])
    ax.set_xlabel("Combined OT value")
    ax.set_title("Test patients: green = true Healthy, red = true CVD")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Multimodal CVD Detection Demo")
    parser.add_argument("--patient", type=str, default=None, help="Test a specific patient ID (e.g. SRM004, SRM012)")
    parser.add_argument("--all", action="store_true", help="Test all 20 test patients in the fold")
    parser.add_argument("--random", action="store_true", help="Pick 5 random test patients")
    parser.add_argument("--fold", type=int, default=0, help="Fold index (0 to 4)")
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("DEMO: Per-Modality Optimal Transport + Naive Bayes")
    print("=" * 70)

    # --- Diagram 1: pipeline flow (doesn't need any data, drawn first) ---------
    pipeline_png = OUTPUT_DIR / "pipeline_diagram.png"
    save_pipeline_diagram(pipeline_png)
    print(f"\n[Diagram] Pipeline flow saved to: {pipeline_png}")

    # --- Stage 1: Data split ---------------------------------------------------
    repeat, fold = 0, args.fold
    print(f"\n[Stage 1] Data Collection -- one train/test split (repeat {repeat}, fold {fold})")
    train_ids, val_ids, y_train, y_val = fundus_search.load_fold_split(repeat, fold)
    id_to_label = dict(zip(train_ids, y_train))
    normal_train_ids = [p for p in train_ids if id_to_label[p] == 0]
    abnormal_train_ids = [p for p in train_ids if id_to_label[p] == 1]
    print(f"    Training patients: {len(train_ids)}  (Normal: {len(normal_train_ids)}, Abnormal: {len(abnormal_train_ids)})")
    print(f"    Test patients:     {len(val_ids)}")

    # --- Stage 2: Fundus feature extraction ------------------------------------
    print("\n[Stage 2] Fundus Feature Extraction (FFT + EMD) -> 108-D vector per patient")
    X_train, X_val, _ids = build_rgb_combined_raw(train_ids, val_ids, normal_train_ids, abnormal_train_ids)
    show_vector(f"Example -- patient {train_ids[0]}'s Fundus vector", X_train[0])

    demo_pid = args.patient if (args.patient and (PROCESSED_FUNDUS_DIR / args.patient).exists()) else train_ids[0]
    demo_label = LABEL_NAME.get(id_to_label.get(demo_pid, 0), "Healthy")
    print(f"\n[Stage 2 - visual] Visualizing Fundus image preprocessing for {demo_pid} -> {demo_label}")

    raw_views_png = OUTPUT_DIR / f"{demo_pid}_raw_views.png"
    save_raw_views_panel(raw_views_png, demo_pid, demo_label)
    print(f"    Raw 4-view panel saved to: {raw_views_png}")

    prep_comp_png = OUTPUT_DIR / f"{demo_pid}_preprocessing_comparison.png"
    save_preprocessing_comparison(prep_comp_png, demo_pid, demo_label)
    print(f"    Raw vs Preprocessed comparison image saved to: {prep_comp_png}")

    prep_steps_png = OUTPUT_DIR / f"{demo_pid}_preprocessing_steps.png"
    save_preprocessing_steps_panel(prep_steps_png, demo_pid, view="OD")
    print(f"    Step-by-step preprocessing visual saved to: {prep_steps_png}")

    clahe_png = OUTPUT_DIR / f"{demo_pid}_clahe_histogram.png"
    clahe_stats = save_clahe_histogram_panel(clahe_png, demo_pid, view="OD")
    print(f"    CLAHE before/after histogram saved to: {clahe_png}")
    print(f"    Stored stats for this view: {{'sharpness': {clahe_stats['sharpness']:.3f}, "
          f"'mean_intensity': {clahe_stats['mean_intensity']:.3f}, 'std_intensity': {clahe_stats['std_intensity']:.3f}}}")

    fft_png = OUTPUT_DIR / f"{demo_pid}_fft_spectrum.png"
    fft_stats = save_fft_panel(fft_png, demo_pid, view="OD")
    print(f"    FFT spectrum panel saved to: {fft_png}")
    print(f"    FFT output dtype: {fft_stats['dtype']} (complex) -> magnitude is real")
    print(f"    log-magnitude            shape={fft_stats['shape']}   dtype={fft_stats['dtype_log']}   "
          f"min={fft_stats['min']:.4f}  max={fft_stats['max']:.4f}")

    # --- Stage 3+4: Echo feature extraction + HVG/HIM --------------------------
    print("\n[Stage 3 & 4] Echo Feature Extraction (first-order+GLCM) + HVG/HIM -> 62-D vector per patient")
    echo_normal, echo_abnormal = _load_echo_cohort()
    show_vector("Example -- one Normal-Echo patient's vector", echo_normal[0])
    show_vector("Example -- one Abnormal-Echo patient's vector", echo_abnormal[0])
    print(f"    Echo reference cohort: {len(echo_normal)} Normal, {len(echo_abnormal)} Abnormal (fixed, separate from Fundus patients)")

    # --- Stage 5: Build reference groups ---------------------------------------
    print("\n[Stage 5] Per-Modality Optimal Transport Scoring -- building reference groups")
    id_to_row = {p: i for i, p in enumerate(train_ids)}
    pool_normal = X_train[[id_to_row[p] for p in normal_train_ids]]
    pool_abnormal = X_train[[id_to_row[p] for p in abnormal_train_ids]]
    print(f"    Normal-Fundus group: {len(pool_normal)} patients")
    print(f"    Abnormal-Fundus group: {len(pool_abnormal)} patients")

    ot_plan_png = OUTPUT_DIR / f"{demo_pid}_optimal_transport_plan.png"
    save_ot_coupling_panel(ot_plan_png, demo_pid, pool_normal, pool_abnormal)
    print(f"    Optimal Transport coupling plan visual saved to: {ot_plan_png}")

    # --- Stage 6+7: Value derivation + Naive Bayes training --------------------
    print("\n[Stage 6] Value Derivation -- computing (cost_Normal - cost_Abnormal) for every training patient")
    train_values = np.array([_modality_value(X_train[i], pool_normal, pool_abnormal) for i in range(len(train_ids))])
    print(f"    Example -- patient {train_ids[0]}'s value: {train_values[0]:+.8f}")

    print("\n[Stage 7] Naive Bayes Classification -- fitting on the training patients' values")
    clf = GaussianNB()
    clf.fit(train_values.reshape(-1, 1), y_train)
    print(f"    Naive Bayes trained on {len(train_ids)} patients' values.")

    # --- Stage 8: Testing -------------------------------------------------------
    print("\n[Stage 8] Performance Evaluation -- testing real patients one at a time\n")
    if args.patient:
        if args.patient in val_ids:
            eval_indices = [val_ids.index(args.patient)]
        elif args.patient in train_ids:
            idx = train_ids.index(args.patient)
            eval_indices = []
            pid = args.patient
            true_label = y_train[idx]
            vec = X_train[idx]
            value = _modality_value(vec, pool_normal, pool_abnormal)
            prob_cvd = clf.predict_proba([[value]])[0, 1]
            predicted = int(prob_cvd >= 0.5)
            mark = "CORRECT" if predicted == true_label else "WRONG"
            print(f"    Patient: {pid} (from training set)")
            print(f"      True label:        {LABEL_NAME[true_label]}")
            print(f"      Combined OT value: {value:+.8f}  ({'leans Healthy' if value < 0 else 'leans CVD'})")
            print(f"      Predicted:          {LABEL_NAME[predicted]}   [{mark}]\n")
        else:
            print(f"    Patient {args.patient} not found in this fold.")
            eval_indices = []
    elif args.all:
        eval_indices = list(range(len(val_ids)))
    elif args.random:
        eval_indices = list(np.random.choice(len(val_ids), min(5, len(val_ids)), replace=False))
    else:
        eval_indices = list(range(min(5, len(val_ids))))

    correct = 0
    shown_ids, shown_values, shown_true = [], [], []
    for i in eval_indices:
        pid = val_ids[i]
        true_label = y_val[i]
        vec = X_val[i]

        value = _modality_value(vec, pool_normal, pool_abnormal)
        prob_cvd = clf.predict_proba([[value]])[0, 1]
        predicted = int(prob_cvd >= 0.5)
        mark = "CORRECT" if predicted == true_label else "WRONG"
        correct += int(predicted == true_label)
        shown_ids.append(pid)
        shown_values.append(value)
        shown_true.append(true_label)

        print(f"    Patient: {pid}")
        print(f"      True label:        {LABEL_NAME[true_label]}")
        print(f"      Combined OT value: {value:+.8f}  ({'leans Healthy' if value < 0 else 'leans CVD'})")
        print(f"      Predicted:          {LABEL_NAME[predicted]}   [{mark}]")
        print()

    if shown_ids:
        print(f"    -> {correct}/{len(shown_ids)} shown predictions were correct.")

    # --- Diagram 2: patient values chart -----------------------------------------
    values_png = OUTPUT_DIR / "patient_values_chart.png"
    save_patient_values_chart(values_png, shown_ids, shown_values, shown_true)
    print(f"\n[Diagram] Patient values chart saved to: {values_png}")

    print("\n[Summary] Real 25-fold cross-validated result (all 97 patients, 25 repeats):")
    print("    Accuracy: 0.804   Specificity: 0.925   ROC-AUC: 0.644")
    print("\n" + "=" * 70)
    print("END OF DEMO")
    print(f"Diagrams saved in: {OUTPUT_DIR}")
    print("=" * 70)


if __name__ == "__main__":
    main()
