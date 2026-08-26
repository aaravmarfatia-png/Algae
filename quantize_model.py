#!/usr/bin/env python3
"""
quantize_model.py - TFLite INT8 Quantization Converter

Converts the trained Keras model (model_float32.h5) into a dynamic-range INT8
quantized TFLite flatbuffer optimized for Raspberry Pi 4 inference.

Target: < 4 MB output file size for efficient edge deployment.
Output: model_quantized.tflite

Usage:
    python quantize_model.py
    python quantize_model.py --input model_float32.h5 --output model_quantized.tflite
"""

import os
import sys
import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
DEFAULT_INPUT_MODEL = "model_float32.h5"
DEFAULT_OUTPUT_MODEL = "model_quantized.tflite"
TARGET_SIZE_MB = 4.0
IMG_SIZE = (224, 224)
REPRESENTATIVE_SAMPLES = 100


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Convert Keras .h5 model to quantized TFLite flatbuffer."
    )
    parser.add_argument(
        "--input", "-i",
        type=str,
        default=DEFAULT_INPUT_MODEL,
        help=f"Path to input Keras model (default: {DEFAULT_INPUT_MODEL})",
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        default=DEFAULT_OUTPUT_MODEL,
        help=f"Path for output TFLite model (default: {DEFAULT_OUTPUT_MODEL})",
    )
    parser.add_argument(
        "--dataset-dir",
        type=str,
        default="dataset/raw",
        help="Path to representative dataset images for full INT8 calibration (optional).",
    )
    parser.add_argument(
        "--full-int8",
        action="store_true",
        default=False,
        help="Enable full integer quantization with representative dataset calibration.",
    )
    return parser.parse_args()


def load_keras_model(model_path: str) -> tf.keras.Model:
    """Load the trained Keras model from disk."""
    if not os.path.exists(model_path):
        print(f"[ERROR] Model file not found: {model_path}")
        print("        Run train_colab.py first to generate the model.")
        sys.exit(1)

    print(f"[INFO] Loading model: {model_path}")
    model = tf.keras.models.load_model(model_path)

    input_size_mb = os.path.getsize(model_path) / 1e6
    print(f"[INFO] Input model size: {input_size_mb:.2f} MB")
    print(f"[INFO] Input shape: {model.input_shape}")
    print(f"[INFO] Output shape: {model.output_shape}")

    return model


def representative_dataset_generator(dataset_dir: str):
    """
    Generator function for full INT8 calibration.
    Yields representative input samples from the dataset directory.
    """
    dataset_path = Path(dataset_dir)
    if not dataset_path.exists():
        print("[WARN] Dataset directory not found for calibration. Using random data.")
        for _ in range(REPRESENTATIVE_SAMPLES):
            sample = np.random.rand(1, IMG_SIZE[0], IMG_SIZE[1], 3).astype(np.float32)
            yield [sample]
        return

    image_files = list(dataset_path.glob("*.jpg")) + list(dataset_path.glob("*.png"))
    if not image_files:
        print("[WARN] No images found for calibration. Using random data.")
        for _ in range(REPRESENTATIVE_SAMPLES):
            sample = np.random.rand(1, IMG_SIZE[0], IMG_SIZE[1], 3).astype(np.float32)
            yield [sample]
        return

    import cv2

    num_samples = min(REPRESENTATIVE_SAMPLES, len(image_files))
    print(f"[INFO] Using {num_samples} images for INT8 calibration.")

    for img_path in image_files[:num_samples]:
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, IMG_SIZE)
        img = img.astype(np.float32) / 255.0
        img = np.expand_dims(img, axis=0)
        yield [img]


def convert_dynamic_range(model: tf.keras.Model, output_path: str) -> bytes:
    """
    Apply dynamic range INT8 quantization (weights only).
    This is the default mode - no representative dataset required.
    """
    print("\n[INFO] Applying dynamic range quantization (INT8 weights)...")

    converter = tf.lite.TFLiteConverter.from_keras_model(model)

    # Core optimization: dynamic range quantization
    converter.optimizations = [tf.lite.Optimize.DEFAULT]

    # Convert
    tflite_model = converter.convert()

    # Save
    with open(output_path, "wb") as f:
        f.write(tflite_model)

    return tflite_model


def convert_full_int8(
    model: tf.keras.Model, output_path: str, dataset_dir: str
) -> bytes:
    """
    Apply full INT8 quantization with representative dataset calibration.
    Both weights and activations are quantized for maximum compression.
    """
    print("\n[INFO] Applying full INT8 quantization with calibration...")

    converter = tf.lite.TFLiteConverter.from_keras_model(model)

    # Optimizations
    converter.optimizations = [tf.lite.Optimize.DEFAULT]

    # Representative dataset for activation quantization
    converter.representative_dataset = lambda: representative_dataset_generator(
        dataset_dir
    )

    # Ensure full integer ops where possible, with float fallback
    converter.target_spec.supported_ops = [
        tf.lite.OpsSet.TFLITE_BUILTINS_INT8,
        tf.lite.OpsSet.TFLITE_BUILTINS,  # Fallback for unsupported ops
    ]
    converter.inference_input_type = tf.float32  # Keep float I/O for compatibility
    converter.inference_output_type = tf.float32

    # Convert
    tflite_model = converter.convert()

    # Save
    with open(output_path, "wb") as f:
        f.write(tflite_model)

    return tflite_model


def validate_tflite_model(model_path: str) -> None:
    """Run a quick sanity check on the converted TFLite model."""
    print("\n[INFO] Validating TFLite model...")

    interpreter = tf.lite.Interpreter(model_path=model_path)
    interpreter.allocate_tensors()

    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    print(f"       Input:  {input_details[0]['shape']} dtype={input_details[0]['dtype']}")
    print(f"       Output: {output_details[0]['shape']} dtype={output_details[0]['dtype']}")

    # Test inference with random data
    test_input = np.random.rand(1, IMG_SIZE[0], IMG_SIZE[1], 3).astype(np.float32)
    interpreter.set_tensor(input_details[0]["index"], test_input)
    interpreter.invoke()
    output = interpreter.get_tensor(output_details[0]["index"])

    print(f"       Test prediction: {output[0][0]:.4f} (random input, expected ~0.5)")
    print("[INFO] Validation passed.")


def main():
    """Main quantization pipeline."""
    args = parse_args()

    print("=" * 60)
    print("  Spirulina Model Quantization - TFLite INT8 Converter")
    print("=" * 60)

    # Load trained model
    model = load_keras_model(args.input)

    # Convert based on mode
    if args.full_int8:
        tflite_model = convert_full_int8(model, args.output, args.dataset_dir)
    else:
        tflite_model = convert_dynamic_range(model, args.output)

    # Report size
    output_size_mb = len(tflite_model) / 1e6
    input_size_mb = os.path.getsize(args.input) / 1e6
    compression_ratio = input_size_mb / output_size_mb if output_size_mb > 0 else 0

    print(f"\n{'=' * 60}")
    print(f"  Quantization Results")
    print(f"{'=' * 60}")
    print(f"  Input model:       {input_size_mb:.2f} MB")
    print(f"  Output model:      {output_size_mb:.2f} MB")
    print(f"  Compression ratio: {compression_ratio:.1f}x")
    print(f"  Target met (<{TARGET_SIZE_MB} MB): {'YES' if output_size_mb < TARGET_SIZE_MB else 'NO'}")
    print(f"  Output path:       {args.output}")

    if output_size_mb >= TARGET_SIZE_MB:
        print(f"\n[WARN] Model exceeds {TARGET_SIZE_MB} MB target.")
        print("       Consider using --full-int8 for aggressive quantization,")
        print("       or pruning the model architecture.")

    # Validate
    validate_tflite_model(args.output)

    print(f"\n[DONE] Quantized model ready for deployment: {args.output}")


if __name__ == "__main__":
    main()
