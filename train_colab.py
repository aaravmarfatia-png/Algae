#!/usr/bin/env python3
"""
train_colab.py - Cloud GPU Training Script for Google Colab

Trains a MobileNetV2-based binary classifier to detect Spirulina cell presence
in hemocytometer micrograph patches. Exports Grad-CAM heatmap overlays and
saves the final Keras model as model_float32.h5.

Usage (in Colab):
    1. Upload /dataset/raw/ images and /dataset/labels.csv
    2. Run all cells or execute: !python train_colab.py

Label format (labels.csv):
    filename,label
    20240101_120000_0000.jpg,1
    20240101_120001_0001.jpg,0
    ...
    label: 1 = cell present, 0 = no cell
"""

import os
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import (
    ModelCheckpoint,
    EarlyStopping,
    ReduceLROnPlateau,
)
import cv2
import pandas as pd

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
DATASET_DIR = Path("dataset/raw")
LABELS_CSV = Path("dataset/labels.csv")
OUTPUT_MODEL = "model_float32.h5"
GRADCAM_DIR = Path("outputs/gradcam")
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 30
LEARNING_RATE = 1e-4
VALIDATION_SPLIT = 0.2
CONFIDENCE_THRESHOLD = 0.5


# ---------------------------------------------------------------------------
# Data Pipeline
# ---------------------------------------------------------------------------
def load_dataset(csv_path: Path, img_dir: Path):
    """Load image paths and binary labels from CSV."""
    if not csv_path.exists():
        print(f"[ERROR] Labels file not found: {csv_path}")
        print("        Create a CSV with columns: filename,label")
        sys.exit(1)

    df = pd.read_csv(csv_path)
    df["filepath"] = df["filename"].apply(lambda f: str(img_dir / f))

    # Verify all files exist
    missing = df[~df["filepath"].apply(os.path.exists)]
    if len(missing) > 0:
        print(f"[WARN] {len(missing)} images referenced in CSV not found, skipping.")
        df = df[df["filepath"].apply(os.path.exists)]

    print(f"[INFO] Dataset loaded: {len(df)} samples "
          f"(positive={df['label'].sum()}, negative={len(df) - df['label'].sum()})")
    return df


def build_generators(df: pd.DataFrame):
    """Create training and validation generators with augmentation."""
    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255.0,
        rotation_range=90,
        horizontal_flip=True,
        vertical_flip=True,
        brightness_range=[0.7, 1.3],
        zoom_range=0.15,
        shear_range=0.1,
        fill_mode="reflect",
        validation_split=VALIDATION_SPLIT,
    )

    val_datagen = ImageDataGenerator(
        rescale=1.0 / 255.0,
        validation_split=VALIDATION_SPLIT,
    )

    # Ensure label column is string for flow_from_dataframe
    df["label_str"] = df["label"].astype(str)

    train_gen = train_datagen.flow_from_dataframe(
        df,
        x_col="filepath",
        y_col="label_str",
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="binary",
        subset="training",
        shuffle=True,
    )

    val_gen = val_datagen.flow_from_dataframe(
        df,
        x_col="filepath",
        y_col="label_str",
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="binary",
        subset="validation",
        shuffle=False,
    )

    return train_gen, val_gen


# ---------------------------------------------------------------------------
# Model Architecture
# ---------------------------------------------------------------------------
def build_model() -> Model:
    """MobileNetV2 with custom binary classification head."""
    base = MobileNetV2(
        input_shape=(224, 224, 3),
        include_top=False,
        weights="imagenet",
    )

    # Freeze early layers, fine-tune last 30 layers
    for layer in base.layers[:-30]:
        layer.trainable = False
    for layer in base.layers[-30:]:
        layer.trainable = True

    x = base.output
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(128, activation="relu", name="dense_128")(x)
    x = layers.Dropout(0.2)(x)
    output = layers.Dense(1, activation="sigmoid", name="cell_prediction")(x)

    model = Model(inputs=base.input, outputs=output, name="spirulina_detector")
    return model


# ---------------------------------------------------------------------------
# Grad-CAM Visualization
# ---------------------------------------------------------------------------
def compute_gradcam(model: Model, img_array: np.ndarray, layer_name: str = "out_relu"):
    """
    Generate Grad-CAM heatmap for the target class activation.

    Args:
        model: Trained Keras model.
        img_array: Preprocessed image array (1, 224, 224, 3) in [0, 1].
        layer_name: Name of the convolutional layer to visualize.

    Returns:
        heatmap: Normalized heatmap array (0-255, uint8).
    """
    # Build sub-model that outputs conv layer activations + predictions
    grad_model = Model(
        inputs=model.input,
        outputs=[model.get_layer(layer_name).output, model.output],
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        loss = predictions[:, 0]

    # Gradient of the prediction w.r.t. conv layer output
    grads = tape.gradient(loss, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    # Weight the feature maps by gradient importance
    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)

    return heatmap.numpy()


def export_gradcam_overlays(model: Model, df: pd.DataFrame, num_samples: int = 20):
    """Generate and save Grad-CAM overlay PNGs for a subset of images."""
    GRADCAM_DIR.mkdir(parents=True, exist_ok=True)

    # Find the last conv layer in MobileNetV2
    conv_layer_name = None
    for layer in reversed(model.layers):
        if "conv" in layer.name.lower() or layer.name == "out_relu":
            conv_layer_name = layer.name
            break

    if conv_layer_name is None:
        print("[WARN] Could not find convolutional layer for Grad-CAM.")
        return

    print(f"[INFO] Generating Grad-CAM using layer: {conv_layer_name}")

    sample_df = df.sample(n=min(num_samples, len(df)), random_state=42)

    for idx, row in sample_df.iterrows():
        filepath = row["filepath"]
        img = cv2.imread(filepath)
        if img is None:
            continue

        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_resized = cv2.resize(img_rgb, IMG_SIZE)
        img_input = img_resized.astype(np.float32) / 255.0
        img_input = np.expand_dims(img_input, axis=0)

        # Compute heatmap
        try:
            heatmap = compute_gradcam(model, img_input, conv_layer_name)
        except Exception as e:
            print(f"[WARN] Grad-CAM failed for {filepath}: {e}")
            continue

        # Resize heatmap to match original image
        heatmap_resized = cv2.resize(heatmap, (img.shape[1], img.shape[0]))
        heatmap_colored = cv2.applyColorMap(
            (heatmap_resized * 255).astype(np.uint8), cv2.COLORMAP_JET
        )

        # Overlay on original
        overlay = cv2.addWeighted(img, 0.6, heatmap_colored, 0.4, 0)

        # Add prediction text
        pred = model.predict(img_input, verbose=0)[0][0]
        label = "CELL" if pred >= CONFIDENCE_THRESHOLD else "NO CELL"
        cv2.putText(
            overlay,
            f"{label} ({pred:.2f})",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
        )

        # Save
        out_name = f"gradcam_{Path(filepath).stem}.png"
        cv2.imwrite(str(GRADCAM_DIR / out_name), overlay)

    print(f"[INFO] Grad-CAM overlays saved to: {GRADCAM_DIR}/")


# ---------------------------------------------------------------------------
# Training Loop
# ---------------------------------------------------------------------------
def train():
    """Main training pipeline."""
    print("=" * 60)
    print("  Spirulina Cell Detection - MobileNetV2 Training")
    print("=" * 60)

    # Load data
    df = load_dataset(LABELS_CSV, DATASET_DIR)
    train_gen, val_gen = build_generators(df)

    # Build model
    model = build_model()
    model.compile(
        optimizer=Adam(learning_rate=LEARNING_RATE),
        loss="binary_crossentropy",
        metrics=["accuracy", keras.metrics.AUC(name="auc")],
    )

    model.summary()

    # Callbacks
    callbacks = [
        ModelCheckpoint(
            OUTPUT_MODEL,
            monitor="val_auc",
            mode="max",
            save_best_only=True,
            verbose=1,
        ),
        EarlyStopping(
            monitor="val_loss",
            patience=8,
            restore_best_weights=True,
            verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-7,
            verbose=1,
        ),
    ]

    # Train
    print(f"\n[INFO] Training for {EPOCHS} epochs...")
    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=EPOCHS,
        callbacks=callbacks,
        verbose=1,
    )

    # Final evaluation
    val_loss, val_acc, val_auc = model.evaluate(val_gen, verbose=0)
    print(f"\n[RESULT] Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f} | Val AUC: {val_auc:.4f}")

    # Save final model (in case early stopping didn't trigger checkpoint)
    model.save(OUTPUT_MODEL)
    print(f"[INFO] Model saved: {OUTPUT_MODEL}")
    print(f"[INFO] Model size: {os.path.getsize(OUTPUT_MODEL) / 1e6:.1f} MB")

    # Export Grad-CAM visualizations
    print("\n[INFO] Generating Grad-CAM heatmaps...")
    export_gradcam_overlays(model, df, num_samples=20)

    print("\n[DONE] Training pipeline complete.")
    return model, history


if __name__ == "__main__":
    train()
