"""
train.py
--------
Full training pipeline for hand gesture recognition.

Usage
-----
    python train.py

Outputs
-------
    hand_gesture_cnn.keras   – saved trained model
    training_history.png     – loss / accuracy curves
    confusion_matrix.png     – test-set confusion matrix
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix

import tensorflow as tf
from tensorflow.keras import optimizers, callbacks
from tensorflow.keras.preprocessing.image import ImageDataGenerator

from data_loader import load_dataset, get_splits
from model import build_cnn

# ── Hyperparameters ──────────────────────────────────────────────────────────
DATASET_PATH = "./archive (3)/leapGestRecog"
MODEL_SAVE   = "hand_gesture_cnn.keras"
BATCH_SIZE   = 64       # larger batch = faster
EPOCHS       = 20       # enough for convergence
LR           = 1e-3
SEED         = 42

tf.random.set_seed(SEED)
np.random.seed(SEED)


# ── 1. Load data ─────────────────────────────────────────────────────────────
images, labels, class_names = load_dataset(DATASET_PATH)
NUM_CLASSES = len(class_names)

(X_train, y_train), (X_val, y_val), (X_test, y_test) = get_splits(images, labels)


# ── 2. Data augmentation (training only) ─────────────────────────────────────
train_datagen = ImageDataGenerator(
    rotation_range=10,
    width_shift_range=0.10,
    height_shift_range=0.10,
    zoom_range=0.10,
    horizontal_flip=True,
)

train_gen = train_datagen.flow(X_train, y_train, batch_size=BATCH_SIZE, seed=SEED)
val_gen   = tf.data.Dataset.from_tensor_slices((X_val, y_val)) \
                           .batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)


# ── 3. Build & compile model ─────────────────────────────────────────────────
model = build_cnn(num_classes=NUM_CLASSES)
model.summary()

model.compile(
    optimizer=optimizers.Adam(learning_rate=LR),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)


# ── 4. Callbacks ──────────────────────────────────────────────────────────────
cb_list = [
    callbacks.EarlyStopping(
        monitor="val_accuracy", patience=6, restore_best_weights=True, verbose=1
    ),
    callbacks.ReduceLROnPlateau(
        monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6, verbose=1
    ),
    callbacks.ModelCheckpoint(
        MODEL_SAVE, monitor="val_accuracy", save_best_only=True, verbose=1
    ),
]


# ── 5. Train ──────────────────────────────────────────────────────────────────
print("\n[train] Starting training...\n")
history = model.fit(
    train_gen,
    steps_per_epoch=len(X_train) // BATCH_SIZE,
    validation_data=val_gen,
    epochs=EPOCHS,
    callbacks=cb_list,
)


# ── 6. Evaluate on test set ───────────────────────────────────────────────────
print("\n[train] Evaluating on test set...")
test_loss, test_acc = model.evaluate(
    X_test, y_test, batch_size=BATCH_SIZE, verbose=0
)
print(f"  Test Accuracy : {test_acc * 100:.2f}%")
print(f"  Test Loss     : {test_loss:.4f}\n")

y_pred = np.argmax(model.predict(X_test, batch_size=BATCH_SIZE, verbose=0), axis=1)
print(classification_report(y_test, y_pred, target_names=class_names))


# ── 7. Plot training curves ───────────────────────────────────────────────────
def plot_history(history):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Training History", fontsize=14, fontweight="bold")

    # Accuracy
    axes[0].plot(history.history["accuracy"],     label="Train Acc")
    axes[0].plot(history.history["val_accuracy"], label="Val Acc")
    axes[0].set_title("Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Loss
    axes[1].plot(history.history["loss"],     label="Train Loss")
    axes[1].plot(history.history["val_loss"], label="Val Loss")
    axes[1].set_title("Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("training_history.png", dpi=150)
    print("[train] Saved training_history.png")
    plt.show()


def plot_confusion_matrix(y_true, y_pred, class_names):
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)  # row-normalise

    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(
        cm_norm, annot=True, fmt=".2f", cmap="Blues",
        xticklabels=class_names, yticklabels=class_names,
        linewidths=0.5, ax=ax,
    )
    ax.set_xlabel("Predicted Label", fontsize=12)
    ax.set_ylabel("True Label", fontsize=12)
    ax.set_title("Confusion Matrix (normalised)", fontsize=14, fontweight="bold")
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=150)
    print("[train] Saved confusion_matrix.png")
    plt.show()


plot_history(history)
plot_confusion_matrix(y_test, y_pred, class_names)

print(f"\n[train] Done! Model saved to '{MODEL_SAVE}'")