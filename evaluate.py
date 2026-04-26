"""
evaluate.py
-----------
Complete model evaluation script for internship submission.
Generates a full PDF-ready report with all performance metrics.

Usage
-----
    python evaluate.py

Outputs
-------
    evaluation_report/
        01_confusion_matrix.png
        02_training_history.png
        03_sample_predictions.png
        04_per_class_metrics.png
        05_confidence_distribution.png
        evaluation_summary.txt
"""

import os
import numpy as np
import cv2
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from pathlib import Path
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)
from sklearn.model_selection import train_test_split
import tensorflow as tf

# ── Config ────────────────────────────────────────────────────────────────────
DATASET_PATH = "./archive (3)/leapGestRecog"
MODEL_PATH   = "hand_gesture_cnn.keras"
IMG_SIZE     = (32, 32)
BATCH_SIZE   = 64
SEED         = 42
OUTPUT_DIR   = "evaluation_report"

GESTURE_MAP = {
    "01_palm":       "Palm",
    "02_l":          "L",
    "03_fist":       "Fist",
    "04_fist_moved": "Fist Moved",
    "05_thumb":      "Thumb",
    "06_index":      "Index",
    "07_ok":         "OK",
    "08_palm_moved": "Palm Moved",
    "09_c":          "C",
    "10_down":       "Down",
}

os.makedirs(OUTPUT_DIR, exist_ok=True)
np.random.seed(SEED)


# ── 1. Load dataset ───────────────────────────────────────────────────────────
def load_dataset(dataset_path):
    dataset_path = Path(dataset_path)
    gesture_keys = sorted(GESTURE_MAP.keys())
    label_to_idx = {k: i for i, k in enumerate(gesture_keys)}
    class_names  = [GESTURE_MAP[k] for k in gesture_keys]
    images, labels, paths = [], [], []

    for subject_dir in sorted(dataset_path.iterdir()):
        if not subject_dir.is_dir():
            continue
        for gesture_dir in sorted(subject_dir.iterdir()):
            if not gesture_dir.is_dir():
                continue
            gesture_key = gesture_dir.name
            if gesture_key not in label_to_idx:
                continue
            idx = label_to_idx[gesture_key]
            for img_file in gesture_dir.glob("*.png"):
                img = cv2.imread(str(img_file), cv2.IMREAD_GRAYSCALE)
                if img is None:
                    continue
                img = cv2.resize(img, IMG_SIZE)
                images.append(img)
                labels.append(idx)
                paths.append(str(img_file))

    images = np.array(images, dtype=np.float32) / 255.0
    images = images[..., np.newaxis]
    labels = np.array(labels, dtype=np.int32)
    return images, labels, paths, class_names


print("Loading dataset...")
images, labels, paths, class_names = load_dataset(DATASET_PATH)
print(f"Total images: {len(images):,}")

# Reproduce the same test split as training
X_temp, X_test, y_temp, y_test, p_temp, p_test = train_test_split(
    images, labels, paths,
    test_size=0.15, stratify=labels, random_state=SEED
)
print(f"Test set   : {len(X_test):,} images\n")

# ── 2. Load model ─────────────────────────────────────────────────────────────
print("Loading model...")
model = tf.keras.models.load_model(MODEL_PATH)

# ── 3. Run predictions ────────────────────────────────────────────────────────
print("Running predictions on test set...")
probs  = model.predict(X_test, batch_size=BATCH_SIZE, verbose=1)
y_pred = np.argmax(probs, axis=1)
confidences = np.max(probs, axis=1) * 100

# ── 4. Core metrics ───────────────────────────────────────────────────────────
acc       = accuracy_score(y_test, y_pred) * 100
precision = precision_score(y_test, y_pred, average="weighted") * 100
recall    = recall_score(y_test, y_pred,    average="weighted") * 100
f1        = f1_score(y_test, y_pred,        average="weighted") * 100
report    = classification_report(y_test, y_pred, target_names=class_names)

print("\n" + "="*60)
print("         EVALUATION RESULTS")
print("="*60)
print(f"  Test Accuracy  : {acc:.2f}%")
print(f"  Precision      : {precision:.2f}%")
print(f"  Recall         : {recall:.2f}%")
print(f"  F1-Score       : {f1:.2f}%")
print(f"  Avg Confidence : {confidences.mean():.2f}%")
print("="*60)
print("\nPer-class Report:")
print(report)


# ── 5. Plot 1: Confusion Matrix ───────────────────────────────────────────────
def plot_confusion_matrix():
    cm      = confusion_matrix(y_test, y_pred)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names,
                linewidths=0.5, ax=ax, annot_kws={"size": 11})
    ax.set_xlabel("Predicted Label", fontsize=13)
    ax.set_ylabel("True Label",      fontsize=13)
    ax.set_title("Confusion Matrix (Normalised)\nHand Gesture Recognition Model",
                 fontsize=14, fontweight="bold", pad=15)
    plt.xticks(rotation=45, ha="right", fontsize=10)
    plt.yticks(rotation=0,  fontsize=10)
    plt.tight_layout()
    path = f"{OUTPUT_DIR}/01_confusion_matrix.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved: {path}")

plot_confusion_matrix()


# ── 6. Plot 2: Per-class metrics bar chart ────────────────────────────────────
def plot_per_class_metrics():
    report_dict = classification_report(
        y_test, y_pred, target_names=class_names, output_dict=True
    )
    precisions = [report_dict[c]["precision"] * 100 for c in class_names]
    recalls    = [report_dict[c]["recall"]    * 100 for c in class_names]
    f1s        = [report_dict[c]["f1-score"]  * 100 for c in class_names]

    x     = np.arange(len(class_names))
    width = 0.25

    fig, ax = plt.subplots(figsize=(14, 6))
    ax.bar(x - width, precisions, width, label="Precision", color="#2196F3", alpha=0.85)
    ax.bar(x,         recalls,    width, label="Recall",    color="#4CAF50", alpha=0.85)
    ax.bar(x + width, f1s,        width, label="F1-Score",  color="#FF9800", alpha=0.85)

    ax.set_xlabel("Gesture Class",  fontsize=12)
    ax.set_ylabel("Score (%)",      fontsize=12)
    ax.set_title("Per-Class Performance Metrics",
                 fontsize=14, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(class_names, rotation=30, ha="right")
    ax.set_ylim(90, 101)
    ax.legend(fontsize=11)
    ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    path = f"{OUTPUT_DIR}/04_per_class_metrics.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved: {path}")

plot_per_class_metrics()


# ── 7. Plot 3: Confidence distribution ───────────────────────────────────────
def plot_confidence_distribution():
    correct_conf   = confidences[y_pred == y_test]
    incorrect_conf = confidences[y_pred != y_test]

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(correct_conf,   bins=20, color="#4CAF50", alpha=0.7,
            label=f"Correct ({len(correct_conf):,})",   edgecolor="white")
    ax.hist(incorrect_conf, bins=20, color="#F44336", alpha=0.7,
            label=f"Incorrect ({len(incorrect_conf):,})", edgecolor="white")
    ax.set_xlabel("Confidence (%)", fontsize=12)
    ax.set_ylabel("Count",          fontsize=12)
    ax.set_title("Prediction Confidence Distribution",
                 fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    path = f"{OUTPUT_DIR}/05_confidence_distribution.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved: {path}")

plot_confidence_distribution()


# ── 8. Plot 4: Sample predictions grid ───────────────────────────────────────
def plot_sample_predictions(n_per_class=2):
    fig, axes = plt.subplots(n_per_class, len(class_names),
                              figsize=(20, n_per_class * 3 + 1))
    fig.suptitle("Sample Predictions per Gesture Class",
                 fontsize=14, fontweight="bold", y=1.01)

    for col, cls_idx in enumerate(range(len(class_names))):
        cls_indices = np.where(y_test == cls_idx)[0]
        chosen      = np.random.choice(cls_indices,
                                       size=min(n_per_class, len(cls_indices)),
                                       replace=False)
        for row, idx in enumerate(chosen):
            ax    = axes[row][col]
            img   = X_test[idx].squeeze()
            pred  = y_pred[idx]
            conf  = confidences[idx]
            color = "green" if pred == cls_idx else "red"
            ax.imshow(img, cmap="gray")
            ax.set_title(
                f"{class_names[pred]}\n{conf:.0f}%",
                color=color, fontsize=8, fontweight="bold"
            )
            if row == 0:
                ax.set_xlabel(class_names[cls_idx], fontsize=8, labelpad=2)
                ax.xaxis.set_label_position("top")
            ax.axis("off")

    plt.tight_layout()
    path = f"{OUTPUT_DIR}/03_sample_predictions.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")

plot_sample_predictions()


# ── 9. Save text summary ──────────────────────────────────────────────────────
summary_path = f"{OUTPUT_DIR}/evaluation_summary.txt"
with open(summary_path, "w") as f:
    f.write("="*60 + "\n")
    f.write("   HAND GESTURE RECOGNITION — EVALUATION REPORT\n")
    f.write("   SkillCraft Technology — Task 04\n")
    f.write("="*60 + "\n\n")
    f.write(f"Dataset      : leapgestrecog (Kaggle - GTI-UPM)\n")
    f.write(f"Total Images : {len(images):,}\n")
    f.write(f"Test Images  : {len(X_test):,}\n")
    f.write(f"Classes      : {len(class_names)} gestures\n")
    f.write(f"Model        : CNN (3 Conv Blocks + GlobalAvgPool)\n")
    f.write(f"Image Size   : {IMG_SIZE[0]}x{IMG_SIZE[1]} grayscale\n\n")
    f.write("-"*60 + "\n")
    f.write("OVERALL METRICS\n")
    f.write("-"*60 + "\n")
    f.write(f"Test Accuracy        : {acc:.2f}%\n")
    f.write(f"Weighted Precision   : {precision:.2f}%\n")
    f.write(f"Weighted Recall      : {recall:.2f}%\n")
    f.write(f"Weighted F1-Score    : {f1:.2f}%\n")
    f.write(f"Avg Confidence       : {confidences.mean():.2f}%\n\n")
    f.write("-"*60 + "\n")
    f.write("PER-CLASS REPORT\n")
    f.write("-"*60 + "\n")
    f.write(report)

print(f"Saved: {summary_path}")

print("\n" + "="*60)
print(f"  All outputs saved to: ./{OUTPUT_DIR}/")
print("="*60)
print("\nFiles generated:")
print("  01_confusion_matrix.png")
print("  03_sample_predictions.png")
print("  04_per_class_metrics.png")
print("  05_confidence_distribution.png")
print("  evaluation_summary.txt")