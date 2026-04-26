"""
predict.py
----------
Run inference on a single image or a folder of images.

Usage
-----
    # Single image
    python predict.py --image path/to/hand.png

    # Folder of images
    python predict.py --folder path/to/images/

    # Specify a different model file
    python predict.py --image hand.png --model my_model.keras
"""

import argparse
import numpy as np
import cv2
import tensorflow as tf
import matplotlib.pyplot as plt
from pathlib import Path

# ── Class names (must match training order) ───────────────────────────────────
CLASS_NAMES = [
    "Palm", "L", "Fist", "Fist Moved", "Thumb",
    "Index", "OK", "Palm Moved", "C", "Down",
]
IMG_SIZE = (32, 32)


def preprocess(image_path: str) -> np.ndarray:
    """Load, resize, normalise and add batch + channel dims."""
    img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")
    img = cv2.resize(img, IMG_SIZE)
    img = img.astype(np.float32) / 255.0
    img = img[np.newaxis, ..., np.newaxis]   # → (1, 64, 64, 1)
    return img


def predict_single(model: tf.keras.Model, image_path: str, show: bool = True):
    """Predict gesture for one image and optionally display it."""
    img_tensor = preprocess(image_path)
    probs      = model.predict(img_tensor, verbose=0)[0]
    pred_idx   = int(np.argmax(probs))
    pred_label = CLASS_NAMES[pred_idx]
    confidence = probs[pred_idx] * 100

    print(f"  File       : {image_path}")
    print(f"  Prediction : {pred_label}  ({confidence:.1f}% confidence)")

    if show:
        img_display = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))

        # Image
        axes[0].imshow(img_display, cmap="gray")
        axes[0].set_title(f"Predicted: {pred_label} ({confidence:.1f}%)", fontsize=13)
        axes[0].axis("off")

        # Probability bar chart
        colors = ["steelblue"] * len(CLASS_NAMES)
        colors[pred_idx] = "tomato"
        axes[1].barh(CLASS_NAMES, probs * 100, color=colors)
        axes[1].set_xlabel("Confidence (%)")
        axes[1].set_title("Class Probabilities")
        axes[1].set_xlim(0, 100)
        axes[1].invert_yaxis()
        axes[1].grid(True, axis="x", alpha=0.3)

        plt.tight_layout()
        plt.show()

    return pred_label, confidence


def predict_folder(model: tf.keras.Model, folder_path: str):
    """Run predictions on every .png / .jpg in a folder."""
    folder = Path(folder_path)
    image_files = sorted(list(folder.glob("*.png")) + list(folder.glob("*.jpg")))
    if not image_files:
        print(f"No .png or .jpg images found in '{folder_path}'")
        return

    print(f"\nRunning predictions on {len(image_files)} images...\n")
    for img_path in image_files:
        predict_single(model, str(img_path), show=False)
    print()


# ── CLI ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Hand Gesture Predictor")
    parser.add_argument("--image",  type=str, help="Path to a single image")
    parser.add_argument("--folder", type=str, help="Path to a folder of images")
    parser.add_argument("--model",  type=str, default="hand_gesture_cnn.keras",
                        help="Path to trained .keras model (default: hand_gesture_cnn.keras)")
    args = parser.parse_args()

    if not args.image and not args.folder:
        parser.print_help()
        raise SystemExit("\nError: provide --image or --folder")

    print(f"[predict] Loading model from '{args.model}' ...")
    model = tf.keras.models.load_model(args.model)
    print("[predict] Model loaded.\n")

    if args.image:
        predict_single(model, args.image, show=True)

    if args.folder:
        predict_folder(model, args.folder)