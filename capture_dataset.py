#!/usr/bin/env python3
"""
capture_dataset.py - Data Collection Utility for Spirulina Hemocytometer Micrographs

Opens a UVC video stream on /dev/video0, displays a live preview with an ROI overlay,
and saves cropped hemocytometer grid images on spacebar press.

Hardware: Raspberry Pi 4 (2GB) + USB microscope camera (UVC)
Output:   /dataset/raw/<timestamp>_<index>.jpg
"""

import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
CAMERA_DEVICE = "/dev/video0"
CAPTURE_WIDTH = 1920
CAPTURE_HEIGHT = 1080
OUTPUT_DIR = Path("/dataset/raw")
JPEG_QUALITY = 95

# ROI rectangle (x, y, w, h) covering hemocytometer grid center.
# Adjust these values to match your optics/magnification.
ROI_X = 440
ROI_Y = 180
ROI_W = 1040
ROI_H = 720


def initialize_camera(device: str) -> cv2.VideoCapture:
    """Open and configure the UVC camera device."""
    if not os.path.exists(device):
        print(f"[ERROR] Camera device not found: {device}")
        print("        Ensure the USB microscope is connected and recognized.")
        sys.exit(1)

    cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
    if not cap.isOpened():
        print(f"[ERROR] Failed to open camera at {device}")
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAPTURE_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAPTURE_HEIGHT)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))

    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"[INFO] Camera opened: {actual_w}x{actual_h}")
    return cap


def ensure_output_directory(path: Path) -> None:
    """Create output directory tree if it doesn't exist."""
    path.mkdir(parents=True, exist_ok=True)
    print(f"[INFO] Saving micrographs to: {path}")


def get_next_index(path: Path) -> int:
    """Determine the next sequential index from existing files."""
    existing = list(path.glob("*.jpg"))
    if not existing:
        return 0
    indices = []
    for f in existing:
        parts = f.stem.split("_")
        if parts and parts[-1].isdigit():
            indices.append(int(parts[-1]))
    return max(indices, default=-1) + 1


def draw_roi_overlay(frame: np.ndarray) -> np.ndarray:
    """Draw the ROI rectangle on a display copy of the frame."""
    display = frame.copy()
    cv2.rectangle(
        display,
        (ROI_X, ROI_Y),
        (ROI_X + ROI_W, ROI_Y + ROI_H),
        color=(0, 255, 0),
        thickness=2,
    )
    cv2.putText(
        display,
        "ROI - Press SPACE to capture",
        (ROI_X, ROI_Y - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 0),
        2,
    )
    return display


def crop_roi(frame: np.ndarray) -> np.ndarray:
    """Crop the hemocytometer grid ROI from the full frame."""
    return frame[ROI_Y : ROI_Y + ROI_H, ROI_X : ROI_X + ROI_W]


def save_micrograph(image: np.ndarray, output_dir: Path, index: int) -> str:
    """Save the cropped ROI as a high-res JPEG with timestamp."""
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    filename = f"{timestamp}_{index:04d}.jpg"
    filepath = output_dir / filename
    encode_params = [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]
    cv2.imwrite(str(filepath), image, encode_params)
    return filename


def main() -> None:
    """Main capture loop."""
    print("=" * 60)
    print("  Spirulina Dataset Capture Utility")
    print("  Controls: SPACE=capture | Q/ESC=quit")
    print("=" * 60)

    ensure_output_directory(OUTPUT_DIR)
    cap = initialize_camera(CAMERA_DEVICE)
    index = get_next_index(OUTPUT_DIR)
    capture_count = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("[WARN] Frame grab failed, retrying...")
                time.sleep(0.1)
                continue

            display = draw_roi_overlay(frame)

            # Show count on screen
            cv2.putText(
                display,
                f"Captured: {capture_count}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2,
            )

            cv2.imshow("Spirulina Capture", display)
            key = cv2.waitKey(1) & 0xFF

            if key == ord(" "):
                roi = crop_roi(frame)
                filename = save_micrograph(roi, OUTPUT_DIR, index)
                print(f"[SAVED] {filename} ({roi.shape[1]}x{roi.shape[0]})")
                index += 1
                capture_count += 1

            elif key == ord("q") or key == 27:  # Q or ESC
                print(f"\n[INFO] Session complete. {capture_count} images captured.")
                break

    except KeyboardInterrupt:
        print(f"\n[INFO] Interrupted. {capture_count} images captured.")

    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
