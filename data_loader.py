"""
data_loader.py
--------------
Loads and preprocesses the leapgestrecog dataset.

Dataset structure (after extracting from Kaggle):
    leapGestRecog/
        00/
            01_palm/  02_l/  03_fist/ ... (10 gesture folders)
        01/
            01_palm/  ...
        ... (10 subjects total)
"""

import os
import numpy as np
import cv2
from pathlib import Path
from sklearn.model_selection import train_test_split

# ── Config ──────────────────────────────────────────────────────────────────
IMG_SIZE = (32, 32)   # reduced for faster CPU training
SEED     = 42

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


def load_dataset(dataset_path: str, img_size: tuple = IMG_SIZE):
    """
    Reads all images, resizes to img_size, normalizes to [0,1].

    Returns
    -------
    images : np.ndarray  shape (N, H, W, 1)  float32
    labels : np.ndarray  shape (N,)           int32
    class_names : list of str  (readable gesture names, ordered by index)
    """
    dataset_path = Path(dataset_path)
    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at '{dataset_path}'.\n"
            "Download from https://www.kaggle.com/datasets/gti-upm/leapgestrecog "
            "and extract so the folder 'leapGestRecog' is in your project root."
        )

    gesture_keys  = sorted(GESTURE_MAP.keys())          # deterministic order
    label_to_idx  = {k: i for i, k in enumerate(gesture_keys)}
    class_names   = [GESTURE_MAP[k] for k in gesture_keys]

    images, labels = [], []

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
                img = cv2.resize(img, img_size)
                images.append(img)
                labels.append(idx)

    images = np.array(images, dtype=np.float32) / 255.0   # normalise
    images = images[..., np.newaxis]                        # → (N, H, W, 1)
    labels = np.array(labels, dtype=np.int32)

    print(f"[data_loader] Loaded {len(images):,} images | {len(class_names)} classes")
    return images, labels, class_names


def get_splits(images, labels, val_size=0.15, test_size=0.15):
    """
    Splits data into train / val / test sets (stratified).

    Returns
    -------
    (X_train, y_train), (X_val, y_val), (X_test, y_test)
    """
    # First split off test set
    X_temp, X_test, y_temp, y_test = train_test_split(
        images, labels,
        test_size=test_size,
        stratify=labels,
        random_state=SEED,
    )
    # Split remaining into train / val
    relative_val = val_size / (1.0 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp,
        test_size=relative_val,
        stratify=y_temp,
        random_state=SEED,
    )

    print(f"[data_loader] Train: {len(X_train):,} | Val: {len(X_val):,} | Test: {len(X_test):,}")
    return (X_train, y_train), (X_val, y_val), (X_test, y_test)