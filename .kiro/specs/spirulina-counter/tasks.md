# Implementation Plan: Spirulina Counter

## Overview

Implement a five-module Python system for automated Spirulina microalgae counting on Raspberry Pi 4. The implementation proceeds module-by-module: capture → training → quantization → edge server → benchmarking, with each step building on the previous. The edge server (app.py) is the most complex module, integrating TFLite inference, serial motor control, and a Flask HTTP dashboard under strict memory and latency constraints.

## Tasks

- [ ] 1. Set up project structure and shared utilities
  - [ ] 1.1 Create directory structure and requirements files
    - Create project root with directories: `dataset/raw/`, `outputs/gradcam/`, `logs/`, `tests/`
    - Create `requirements-edge.txt` with: `opencv-python-headless`, `numpy`, `pyserial`, `flask`, `tflite-runtime`
    - Create `requirements-training.txt` with: `tensorflow`, `keras`, `opencv-python`, `pandas`, `numpy`
    - Create `requirements-dev.txt` with: `pytest`, `hypothesis`
    - _Requirements: 10.1, 10.2, 10.4, 10.5_

  - [ ] 1.2 Define shared data models and constants
    - Create `models.py` with the `Detection` dataclass (`confidence`, `bbox`, `frame_index`)
    - Define constants: `IMG_SIZE = (224, 224, 3)`, `CONFIDENCE_THRESHOLD = 0.50`, `SERIAL_BAUD = 115200`, `SERIAL_TIMEOUT = 30`, `MAX_MOTOR_STEPS = 100000`
    - _Requirements: 6.3, 6.5, 7.1, 7.2_

- [ ] 2. Implement Capture Module (`capture_dataset.py`)
  - [ ] 2.1 Implement camera initialization and stream display
    - Implement `initialize_camera(device)` that opens `/dev/video0` via OpenCV with a 5-second timeout
    - If device unavailable or open fails within 5s, log error to stderr and `sys.exit(1)`
    - Implement main loop displaying frames in preview window at >= 10 FPS at native resolution
    - Detect stream disconnection (read returns False), log error, close window, exit within 3 seconds
    - _Requirements: 1.1, 1.2, 1.3, 1.4_

  - [ ] 2.2 Implement ROI cropping and micrograph saving
    - Implement `crop_roi(frame)` that extracts hemocytometer grid region from frame
    - Implement `save_micrograph(image, output_dir, index)` that saves JPEG at quality 95 to `/dataset/raw/`
    - Generate filenames in format `img_YYYYMMDD_HHMMSS_NNN.jpg` with zero-padded sequential index
    - Create `/dataset/raw/` directory if it doesn't exist
    - Print confirmation with absolute file path and `width×height` dimensions
    - Handle spacebar keypress to trigger capture
    - Handle write permission/disk space errors gracefully (log to stderr, continue)
    - _Requirements: 2.1, 2.2, 2.3, 2.4, 2.5, 2.6_

  - [ ]* 2.3 Write property tests for capture module
    - **Property 1: ROI crop preserves expected dimensions**
    - **Property 2: Micrograph filename matches timestamp format**
    - **Property 3: Save confirmation message contains path and dimensions**
    - **Validates: Requirements 2.1, 2.3, 2.4**

- [ ] 3. Implement Training Module (`train_colab.py`)
  - [ ] 3.1 Implement MobileNetV2 model building and data pipeline
    - Implement `build_model()` loading MobileNetV2 with ImageNet weights, input shape 224×224×3
    - Freeze all base layers, add GlobalAveragePooling2D + Dense(1, sigmoid) head
    - Implement `build_generators(df)` with augmentation: rotation 20°, horizontal/vertical flip, brightness [0.8, 1.2]
    - Implement `load_dataset(csv_path, img_dir)` to read labels CSV and validate image paths
    - _Requirements: 3.1, 3.2, 3.3_

  - [ ] 3.2 Implement training loop and model saving
    - Implement `train()` function: Adam optimizer (lr=0.0001), binary cross-entropy loss, 30 epochs
    - Save final model to `model_float32.h5` only after all 30 epochs complete
    - If training is interrupted, do not overwrite any previously saved model file
    - _Requirements: 3.4, 3.5, 3.6_

  - [ ] 3.3 Implement Grad-CAM visualization export
    - Implement `compute_gradcam(model, img_array, layer_name)` using gradient tape
    - Implement `export_gradcam_overlays(model, df, num_samples)` — up to 2 images per class, max 20 total
    - Superimpose heatmap at original resolution with blue-to-red colormap, opacity 0.3–0.5
    - Export to `/outputs/gradcam/` as PNG with filename identifying source image and predicted class
    - If Grad-CAM fails for an image, skip it, log error with image ID, continue
    - _Requirements: 4.1, 4.2, 4.3, 4.4_

  - [ ]* 3.4 Write property test for Grad-CAM overlay
    - **Property 4: Grad-CAM overlay preserves image dimensions**
    - **Validates: Requirements 4.3**

- [ ] 4. Implement Quantization Module (`quantize_model.py`)
  - [ ] 4.1 Implement INT8 quantization pipeline
    - Implement `load_keras_model(model_path)` — if file not found, print to stderr and exit non-zero within 5s
    - Implement `convert_dynamic_range(model, output_path)` using `tf.lite.Optimize.DEFAULT`
    - Save output to `model_quantized.tflite`; verify output < 4MB
    - If conversion fails (incompatible format), print error to stderr, exit non-zero, no partial output
    - Exit with code 0 on success
    - _Requirements: 5.1, 5.2, 5.3, 5.4, 5.5, 5.6, 5.7_

  - [ ]* 4.2 Write unit tests for quantization module
    - Test successful conversion flow with a small test model
    - Test missing input file error handling
    - Test incompatible model format error handling
    - _Requirements: 5.5, 5.6_

- [ ] 5. Checkpoint - Ensure all tests pass
  - Ensure all tests pass, ask the user if questions arise.

- [ ] 6. Implement Edge Server - Inference Engine (`app.py` part 1)
  - [ ] 6.1 Implement InferenceEngine class
    - Implement `__init__(model_path)` loading model via `tflite_runtime.Interpreter`, allocate tensors
    - If model file missing or fails to load, log error with file path and exit non-zero within 5s
    - Implement `preprocess(frame)` — resize to 224×224, normalize to [0.0, 1.0] float32, shape (1, 224, 224, 3)
    - Implement `predict(preprocessed)` — run `invoke()`, return confidence score
    - Implement `detect_cells(frame)` — full pipeline with 0.50 threshold; if inference > 85ms, skip frame results
    - _Requirements: 6.1, 6.3, 6.4, 6.5, 6.8, 6.9_

  - [ ]* 6.2 Write property tests for inference engine
    - **Property 5: Frame preprocessing produces normalized tensor**
    - **Property 6: Detection confidence threshold determines inclusion**
    - **Validates: Requirements 6.3, 6.5**

- [ ] 7. Implement Edge Server - Motor Controller (`app.py` part 2)
  - [ ] 7.1 Implement MotorController class
    - Implement `__init__(port, baud)` opening serial at `/dev/ttyACM0`, 115200 baud
    - If port unavailable, log warning and continue with `available = False` (graceful degradation)
    - Implement `move_stage(x_steps, y_steps)` — validate integers in [-100000, 100000]
    - Format command as `MR <x> <y> 0\n`, send over serial, wait for `done\n` within 30s
    - If timeout, log error with command and timeout duration, return failure
    - If parameters invalid (non-integer or out of range), reject without sending, log error
    - Implement `close()` to release serial port
    - _Requirements: 7.1, 7.2, 7.3, 7.4, 7.5, 7.6_

  - [ ]* 7.2 Write property tests for motor controller
    - **Property 9: Motor command formatting matches protocol**
    - **Property 10: Motor command input validation rejects invalid parameters**
    - **Validates: Requirements 7.2, 7.6, 8.6**

- [ ] 8. Implement Edge Server - Frame Pipeline (`app.py` part 3)
  - [ ] 8.1 Implement FramePipeline class
    - Implement `__init__(camera_device, engine)` — open `/dev/video0`, validate camera available
    - If camera unavailable, log error with device path and exit non-zero within 5s
    - Implement `start()` — launch daemon thread running inference loop
    - Inference loop: read frame → detect_cells → draw green bounding boxes + confidence via `cv2.rectangle`/`cv2.putText` → update cumulative count → store in shared buffer with `threading.Lock`
    - Implement `get_latest_frame()` — thread-safe read of processed frame
    - Implement `cell_count` property — cumulative count across all frames (excluding skipped)
    - Implement `stop()` — stop loop, release camera
    - Maintain total process RAM below 500MB
    - _Requirements: 6.2, 6.5, 6.6, 6.7, 6.9, 10.3_

  - [ ]* 8.2 Write property tests for frame pipeline counting logic
    - **Property 7: Cumulative cell count equals sum of frame detections**
    - **Property 8: Timed-out frames do not increment count**
    - **Validates: Requirements 6.6, 6.9**

- [ ] 9. Implement Edge Server - Flask Dashboard (`app.py` part 4)
  - [ ] 9.1 Implement Flask routes and dashboard
    - Create multi-threaded Flask app on port 5000, ready within 5s of process start
    - Implement `GET /` — HTML dashboard showing current frame count, cumulative total (updated every 2s), stage movement controls; respond within 2s
    - Implement `GET /video_feed` — MJPEG multipart stream at >= 1 FPS with bounding boxes and confidence overlaid
    - If no frames available, serve placeholder image (not error or hang)
    - Implement `POST /move` — accept direction/steps, validate, delegate to MotorController
    - If invalid direction or step value in move request, return error message without altering stage position
    - Support >= 3 simultaneous clients without >10% inference slowdown
    - _Requirements: 8.1, 8.2, 8.3, 8.4, 8.5, 8.6_

  - [ ]* 9.2 Write integration tests for Flask routes
    - Test dashboard response content and status code
    - Test video feed content-type (multipart/x-mixed-replace)
    - Test placeholder image when no frames available
    - Test invalid move request error response
    - _Requirements: 8.1, 8.2, 8.3, 8.5, 8.6_

- [ ] 10. Implement Edge Server - Main entry point (`app.py` part 5)
  - [ ] 10.1 Wire all app.py components together
    - Create main entry point that initializes InferenceEngine, MotorController, FramePipeline, Flask app
    - Ensure startup completes within 30 seconds on RPi4
    - Handle initialization errors for each component according to requirements (camera/model → exit; serial → degrade)
    - Wire Flask routes to FramePipeline and MotorController instances
    - _Requirements: 6.1, 6.7, 6.8, 7.5, 8.1, 10.3, 10.6_

- [ ] 11. Checkpoint - Ensure all tests pass
  - Ensure all tests pass, ask the user if questions arise.

- [ ] 12. Implement Benchmark Module (`benchmark.py`)
  - [ ] 12.1 Implement BenchmarkRunner class
    - Implement `__init__(csv_path)` — create `/logs/benchmark.csv` with header row if it doesn't exist
    - Implement `validate_input(value)` — accept non-negative integers in [0, 10,000,000], reject all others with error
    - Implement `add_record(manual_count, predicted_count, latency_ms)` — append row with ISO 8601 timestamp, GroundTruth_Count, Predicted_Count, Latency_MS
    - Implement `compute_mae()` — requires >= 2 records, compute `sum(|pred - actual|) / n`
    - Implement `compute_r_squared()` — requires >= 2 records, compute `1 - SS_res / SS_tot`
    - If < 2 records exist when summary requested, display error with minimum required
    - Implement `export_summary(output_path)` — write MAE and R² to `/logs/benchmark_summary.csv`
    - _Requirements: 9.1, 9.2, 9.3, 9.4, 9.5, 9.6, 9.7, 9.8, 9.9_

  - [ ] 12.2 Implement benchmark CLI (`main()`)
    - Accept manual count input from user
    - Read automated count from app.py's most recent prediction
    - Support summary display and export commands
    - _Requirements: 9.1, 9.3, 9.6, 9.7, 9.9_

  - [ ]* 12.3 Write property tests for benchmark module
    - **Property 11: Benchmark input validation accepts valid range only**
    - **Property 12: Benchmark CSV round-trip preserves data**
    - **Property 13: MAE computation correctness**
    - **Property 14: R-squared computation correctness**
    - **Validates: Requirements 9.1, 9.2, 9.4, 9.6, 9.7**

- [ ] 13. Create test configuration and shared fixtures
  - [ ] 13.1 Set up pytest configuration and conftest
    - Create `conftest.py` with shared fixtures: mock camera (OpenCV VideoCapture with test video), mock serial port, tmp_path-based filesystem fixtures, Flask test client
    - Create `pytest.ini` or `pyproject.toml` test section with Hypothesis settings (max_examples=100)
    - _Requirements: 10.1, 10.2_

- [ ] 14. Final checkpoint - Ensure all tests pass
  - Ensure all tests pass, ask the user if questions arise.

## Notes

- Tasks marked with `*` are optional and can be skipped for faster MVP
- Each task references specific requirements for traceability
- Checkpoints ensure incremental validation
- Property tests validate universal correctness properties from the design document
- Unit tests validate specific examples and edge cases
- The design uses Python throughout — all implementations use Python 3
- Edge modules (`app.py`, `capture_dataset.py`, `benchmark.py`) use only lightweight dependencies from `requirements-edge.txt`
- Training module (`train_colab.py`) runs on Google Colab with full TensorFlow
- Integration tests use mocked hardware (camera, serial) via pytest fixtures

## Task Dependency Graph

```json
{
  "waves": [
    { "id": 0, "tasks": ["1.1", "1.2"] },
    { "id": 1, "tasks": ["2.1", "3.1", "4.1", "13.1"] },
    { "id": 2, "tasks": ["2.2", "3.2", "4.2"] },
    { "id": 3, "tasks": ["2.3", "3.3", "6.1"] },
    { "id": 4, "tasks": ["3.4", "6.2", "7.1"] },
    { "id": 5, "tasks": ["7.2", "8.1"] },
    { "id": 6, "tasks": ["8.2", "9.1"] },
    { "id": 7, "tasks": ["9.2", "10.1"] },
    { "id": 8, "tasks": ["12.1"] },
    { "id": 9, "tasks": ["12.2", "12.3"] }
  ]
}
```
