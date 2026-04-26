"""
model.py
--------
Improved CNN for hand gesture recognition.
Input : (32, 32, 1) grayscale image
Output: 10-class softmax
Optimized for fast CPU training with high accuracy.
"""

import tensorflow as tf
from tensorflow.keras import layers, models, regularizers


def build_cnn(num_classes: int = 10, input_shape: tuple = (32, 32, 1)) -> tf.keras.Model:
    """
    Lightweight but accurate CNN optimized for CPU:

        Block 1: Conv(32)  → BN → ReLU → MaxPool → Dropout
        Block 2: Conv(64)  → BN → ReLU → MaxPool → Dropout
        Block 3: Conv(128) → BN → ReLU → MaxPool → Dropout
        Head   : GlobalAvgPool → Dense(256) → BN → ReLU → Dropout → Softmax
    """

    def conv_block(x, filters, dropout_rate=0.25):
        x = layers.Conv2D(filters, (3, 3), padding="same",
                          kernel_regularizer=regularizers.l2(1e-4))(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.Conv2D(filters, (3, 3), padding="same",
                          kernel_regularizer=regularizers.l2(1e-4))(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.MaxPooling2D((2, 2))(x)
        x = layers.Dropout(dropout_rate)(x)
        return x

    inputs = layers.Input(shape=input_shape)

    x = conv_block(inputs, 32,  dropout_rate=0.20)
    x = conv_block(x,      64,  dropout_rate=0.25)
    x = conv_block(x,      128, dropout_rate=0.30)

    x = layers.GlobalAveragePooling2D()(x)

    x = layers.Dense(256, kernel_regularizer=regularizers.l2(1e-4))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Dropout(0.40)(x)

    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = models.Model(inputs, outputs, name="HandGestureCNN")
    return model


if __name__ == "__main__":
    m = build_cnn()
    m.summary()