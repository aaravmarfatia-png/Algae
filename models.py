"""Shared data models and constants for the Spirulina Counter system."""

from dataclasses import dataclass
from typing import Tuple


@dataclass
class Detection:
    """Single cell detection result from a frame.

    Attributes:
        confidence: Detection confidence score in [0.0, 1.0], threshold at 0.50.
        bbox: Bounding box as (x, y, width, height) in pixels.
        frame_index: Sequential frame number.
    """

    confidence: float
    bbox: Tuple[int, int, int, int]
    frame_index: int


# --- Constants ---

# MobileNetV2 input shape (height, width, channels)
IMG_SIZE = (224, 224, 3)

# Minimum confidence score for a detection to be included
CONFIDENCE_THRESHOLD = 0.50

# Serial communication settings for Sangaboard Pico
SERIAL_BAUD = 115200
SERIAL_TIMEOUT = 30

# Maximum absolute step value for motor movement commands
MAX_MOTOR_STEPS = 100000
