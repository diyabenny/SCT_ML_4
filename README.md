# Hand Gesture Recognition

A deep learning model that classifies 10 hand gestures from images using a CNN built with TensorFlow and Keras.

Built as Task 04 of the Machine Learning Internship at **SkillCraft Technology**.

---

## Results

- Test Accuracy — 99.90%
- Precision — 99.90%
- Recall — 99.90%
- F1-Score — 99.90%

> The dataset is captured in controlled conditions using a Leap Motion sensor, which contributes to the high accuracy.

---

## Gesture Classes

Palm, L, Fist, Fist Moved, Thumb, Index, OK, Palm Moved, C, Down

---

## Setup

**1. Install dependencies**
```bash
pip install -r requirements.txt
```

**2. Download the dataset**

Get it from [Kaggle](https://www.kaggle.com/datasets/gti-upm/leapgestrecog) and place it so the path is:
```
archive (3)/leapGestRecog/
```

**3. Train the model**
```bash
python train.py
```

**4. Evaluate the model**
```bash
python evaluate.py
```

**5. Predict on an image**
```bash
python predict.py --image path/to/image.png
```

---

## Project Files

- `data_loader.py` — Loads and splits the dataset
- `model.py` — CNN architecture
- `train.py` — Training pipeline
- `evaluate.py` — Evaluation and report generation
- `predict.py` — Predict on new images
- `evaluation_report/` — Confusion matrix, metrics plots, summary

---

## Tech Stack

Python | TensorFlow | Keras | OpenCV | scikit-learn | Matplotlib