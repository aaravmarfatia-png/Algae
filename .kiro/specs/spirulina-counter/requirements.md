# Requirements Document

## Introduction

The Spirulina Counter is an automated microalgae (Spirulina) counting platform designed for an ISEF science fair competition. It runs on a Raspberry Pi 4 (2GB RAM) connected to a Raspberry Pi Pico motor controller via serial and a USB camera over UVC. The system consists of five modular Python files covering data collection, cloud GPU model training, model quantization, edge inference with motor control, and accuracy benchmarking.

## Glossary

- **Capture_Module**: The Python module (`capture_dataset.py`) responsible for opening the UVC video stream and saving hemocytometer grid micrographs to disk.
- **Training_Module**: The Python module (`train_colab.py`) that fine-tunes a MobileNetV2 model on Google Colab for binary cell presence classification.
- **Quantization_Module**: The Python module (`quantize_model.py`) that converts the trained Keras model to an INT8 quantized TFLite flatbuffer.
- **Edge_Server**: The Python module (`app.py`) that runs TFLite inference, controls the motorized stage, and serves an HTTP dashboard on the Raspberry Pi 4.
- **Benchmark_Module**: The Python module (`benchmark.py`) that compares automated counts to manual visual counts and computes statistical accuracy metrics.
- **ROI**: Region of Interest — the cropped area of the hemocytometer grid extracted from a camera frame.
- **Sangaboard**: The firmware running on the Raspberry Pi Pico that accepts ASCII motion commands over serial.
- **UVC**: USB Video Class — the standard protocol used by the USB camera.
- **Hemocytometer**: A specialized microscope slide with an etched grid used for counting cells.
- **Grad-CAM**: Gradient-weighted Class Activation Mapping — a visualization technique that highlights regions of an image that influenced model predictions.
- **TFLite**: TensorFlow Lite — a lightweight runtime for deploying neural network models on edge devices.
- **MAE**: Mean Absolute Error — the average of absolute differences between predicted and ground truth counts.
- **R_Squared**: The Coefficient of Determination — a statistical measure indicating how well predictions approximate actual values.

## Requirements

### Requirement 1: UVC Video Stream Initialization

**User Story:** As a researcher, I want the system to open the USB camera video stream, so that I can capture live hemocytometer images for data collection.

#### Acceptance Criteria

1. WHEN `capture_dataset.py` is executed, THE Capture_Module SHALL attempt to open the UVC video stream on `/dev/video0` using OpenCV and succeed within 5 seconds of execution start.
2. IF `/dev/video0` is not available or the stream fails to open within 5 seconds, THEN THE Capture_Module SHALL log an error message indicating the failure reason to standard error and exit with a non-zero exit code.
3. WHILE the video stream is open, THE Capture_Module SHALL display frames in a preview window at a minimum rate of 10 frames per second at the camera's native resolution.
4. IF the video stream disconnects or becomes unreadable while the preview window is active, THEN THE Capture_Module SHALL log an error message indicating the disconnection, close the preview window, and exit with a non-zero exit code within 3 seconds of detecting the failure.

### Requirement 2: Micrograph Capture and Storage

**User Story:** As a researcher, I want to crop the hemocytometer grid ROI and save high-resolution micrographs, so that I can build a labeled training dataset.

#### Acceptance Criteria

1. WHEN the user presses the spacebar, THE Capture_Module SHALL crop the hemocytometer grid ROI from the current frame.
2. WHEN a ROI is cropped, THE Capture_Module SHALL save the image as a JPEG file with quality 95 to `/dataset/raw/`.
3. THE Capture_Module SHALL name each saved file with an automatic timestamp in the format `img_YYYYMMDD_HHMMSS_NNN.jpg` where NNN is a zero-padded sequential index starting from 001.
4. WHEN a micrograph is saved, THE Capture_Module SHALL print a confirmation message to standard output including the absolute file path and image dimensions in pixels (width × height).
5. IF the `/dataset/raw/` directory does not exist when a micrograph save is attempted, THEN THE Capture_Module SHALL create the directory before saving the file.
6. IF saving a micrograph to disk fails due to write permission or disk space errors, THEN THE Capture_Module SHALL log an error message to standard error indicating the failure reason and continue capturing without crashing.

### Requirement 3: MobileNetV2 Transfer Learning

**User Story:** As a researcher, I want to fine-tune a pre-trained MobileNetV2 network for binary cell detection, so that I can classify Spirulina cell presence in hemocytometer images.

#### Acceptance Criteria

1. WHEN `train_colab.py` is executed, THE Training_Module SHALL load a MobileNetV2 network pre-trained with ImageNet weights using an input shape of 224×224×3.
2. WHEN the MobileNetV2 base model is loaded, THE Training_Module SHALL freeze all base model layers and replace the classification head with a global average pooling layer followed by a single dense output neuron with sigmoid activation for binary cell presence classification.
3. THE Training_Module SHALL apply data augmentation including random rotations up to 20 degrees, horizontal flips, vertical flips, and random brightness adjustments within a factor range of 0.8 to 1.2.
4. THE Training_Module SHALL train the model for 30 epochs using the Adam optimizer with a learning rate of 0.0001 and Binary Cross-Entropy loss function.
5. WHEN training completes all 30 epochs, THE Training_Module SHALL save the final Keras model to `model_float32.h5`.
6. IF training is interrupted before completing all 30 epochs, THEN THE Training_Module SHALL not overwrite any previously saved model file.

### Requirement 4: Grad-CAM Visualization Export

**User Story:** As a researcher, I want to generate Grad-CAM heatmap overlays, so that I can visually verify which image regions the model uses for predictions (important for ISEF judging).

#### Acceptance Criteria

1. WHEN training completes, THE Training_Module SHALL compute Grad-CAM heatmaps for up to 2 validation images per class, selecting the first 2 images per class from the validation set in dataset order, with a maximum of 20 heatmaps total.
2. WHEN Grad-CAM heatmaps are computed, THE Training_Module SHALL export each heatmap overlay as a PNG file to `/outputs/gradcam/`, with each file named to identify the source image and its predicted class.
3. WHEN a Grad-CAM overlay is generated, THE Training_Module SHALL superimpose the heatmap on the original image at the original image resolution using a continuous color map ranging from blue (low activation) to red (high activation), with the heatmap rendered at an opacity between 0.3 and 0.5 so that the original image remains visible beneath the overlay.
4. IF Grad-CAM computation fails for a given image, THEN THE Training_Module SHALL skip that image, log an error message indicating the failure and the affected image identifier, and continue processing the remaining images.

### Requirement 5: INT8 Model Quantization

**User Story:** As a researcher, I want to quantize the trained model to INT8 format, so that it can run efficiently on the Raspberry Pi 4 within memory constraints.

#### Acceptance Criteria

1. WHEN `quantize_model.py` is executed, THE Quantization_Module SHALL load `model_float32.h5` using `tf.lite.TFLiteConverter`.
2. WHEN the model is loaded, THE Quantization_Module SHALL apply `tf.lite.Optimize.DEFAULT` for dynamic INT8 quantization.
3. WHEN quantization completes, THE Quantization_Module SHALL save the output flatbuffer to `model_quantized.tflite`.
4. THE Quantization_Module SHALL produce a quantized model file smaller than 4 MB in size.
5. IF `model_float32.h5` is not found, THEN THE Quantization_Module SHALL print an error message to stderr indicating the missing file path and exit with a non-zero exit code within 5 seconds.
6. IF quantization fails due to an incompatible model format or conversion error, THEN THE Quantization_Module SHALL print an error message to stderr indicating the cause of the failure and exit with a non-zero exit code without producing a partial output file.
7. WHEN quantization completes successfully, THE Quantization_Module SHALL exit with exit code 0.

### Requirement 6: TFLite Edge Inference

**User Story:** As a researcher, I want to run real-time cell detection inference on the Raspberry Pi 4, so that I can count Spirulina cells without a cloud connection.

#### Acceptance Criteria

1. WHEN `app.py` is executed, THE Edge_Server SHALL load `model_quantized.tflite` using `tflite_runtime.Interpreter` (not full TensorFlow).
2. WHILE the Edge_Server is running, THE Edge_Server SHALL maintain total process RAM usage below 500 MB.
3. WHEN a frame is captured, THE Edge_Server SHALL preprocess the frame to a (224, 224, 3) normalized float32 array with pixel values in the range [0.0, 1.0].
4. WHEN inference is executed, THE Edge_Server SHALL complete TFLite tensor inference within 85 milliseconds.
5. WHEN a detection confidence score is greater than or equal to 0.50, THE Edge_Server SHALL draw a green bounding box and confidence score on the frame using `cv2.rectangle` and `cv2.putText`.
6. WHEN detections are drawn, THE Edge_Server SHALL increment a cumulative cell count by the number of detected cells in that frame and display the running total on the current frame overlay.
7. IF `/dev/video0` is not available, THEN THE Edge_Server SHALL log an error message indicating the device path and failure reason, release any acquired resources, and exit with a non-zero exit code within 5 seconds.
8. IF `model_quantized.tflite` is not found or fails to load, THEN THE Edge_Server SHALL log an error message indicating the file path and failure reason, and exit with a non-zero exit code within 5 seconds.
9. IF inference on a single frame exceeds 85 milliseconds, THEN THE Edge_Server SHALL skip that frame's detection results and proceed to the next captured frame without incrementing the cell count.

### Requirement 7: Serial Motor Stage Control

**User Story:** As a researcher, I want to move the motorized microscope stage programmatically, so that I can scan multiple grid squares without manual adjustment.

#### Acceptance Criteria

1. WHEN `app.py` is executed, THE Edge_Server SHALL initialize a serial connection on `/dev/ttyACM0` at 115200 baud.
2. WHEN `move_stage(x_steps, y_steps)` is called with integer values in the range -100000 to 100000, THE Edge_Server SHALL send an ASCII command in the format `MR <x_steps> <y_steps> 0\n` over the serial connection.
3. WHEN a motion command is sent, THE Edge_Server SHALL wait for a `done\n` reply from the Sangaboard within 30 seconds before proceeding.
4. IF the Sangaboard does not reply with `done\n` within 30 seconds of a motion command, THEN THE Edge_Server SHALL log an error message indicating the timeout duration and the command that was sent, and SHALL treat the motion as failed.
5. IF `/dev/ttyACM0` is not available at initialization, THEN THE Edge_Server SHALL log an error message indicating the unavailable device path and SHALL continue operation with all non-motor functions available.
6. IF `move_stage` is called with non-integer values or values outside the range -100000 to 100000, THEN THE Edge_Server SHALL reject the command without sending data over the serial connection and SHALL log an error message indicating the invalid parameter values.

### Requirement 8: Flask HTTP Dashboard

**User Story:** As a researcher, I want to view live inference results and control the stage from a web browser, so that I can monitor the counting process remotely.

#### Acceptance Criteria

1. WHEN `app.py` is executed, THE Edge_Server SHALL start a multi-threaded Flask application on HTTP port 5000, accepting connections within 5 seconds of process start.
2. WHEN a GET request is received at `/`, THE Edge_Server SHALL respond within 2 seconds with an HTML dashboard displaying cell count statistics (current frame count and cumulative total) updated at least every 2 seconds, and stage movement controls for directional positioning.
3. WHEN a GET request is received at `/video_feed`, THE Edge_Server SHALL respond with an MJPEG multipart video stream at a minimum of 1 frame per second, displaying processed frames with bounding boxes and confidence scores overlaid on detected cells.
4. WHILE the Flask application is running, THE Edge_Server SHALL serve at least 3 simultaneous client connections without increasing inference pipeline frame processing time by more than 10%.
5. IF the video feed has no processed frames available, THEN THE Edge_Server SHALL respond to `/video_feed` requests with a placeholder image indicating that the feed is not yet available, rather than hanging or returning an error code.
6. IF a stage movement control request contains an invalid direction or step value, THEN THE Edge_Server SHALL respond with an error message indicating the invalid parameter and SHALL NOT alter the current stage position.

### Requirement 9: Accuracy Benchmarking and Logging

**User Story:** As a researcher, I want to compare automated cell counts against manual visual counts, so that I can quantify system accuracy for the ISEF competition judges.

#### Acceptance Criteria

1. WHEN `benchmark.py` is executed, THE Benchmark_Module SHALL accept a manual visual cell count input from the user as a non-negative integer between 0 and 10,000,000.
2. IF the manual count input is not a non-negative integer within the range 0 to 10,000,000, THEN THE Benchmark_Module SHALL reject the input and display an error message indicating the accepted range.
3. WHEN a benchmark run is initiated, THE Benchmark_Module SHALL read the automated cell count most recently predicted by `app.py` and pair it with the user-provided manual count.
4. WHEN a benchmark record is created, THE Benchmark_Module SHALL append a row to `/logs/benchmark.csv` containing columns: Timestamp (ISO 8601 format), GroundTruth_Count, Predicted_Count, and Latency_MS (elapsed time in milliseconds between prediction request and result).
5. IF `/logs/benchmark.csv` does not exist when a benchmark record is created, THEN THE Benchmark_Module SHALL create the file with a header row before appending the record.
6. WHEN the user requests a summary and at least 2 benchmark records exist, THE Benchmark_Module SHALL compute and display the Mean Absolute Error (MAE) across all benchmark records.
7. WHEN the user requests a summary and at least 2 benchmark records exist, THE Benchmark_Module SHALL compute and display the R-Squared Coefficient of Determination across all benchmark records.
8. IF the user requests a summary and fewer than 2 benchmark records exist, THEN THE Benchmark_Module SHALL display an error message indicating the minimum number of records required.
9. WHEN the user requests a summary export, THE Benchmark_Module SHALL write the statistical summary (MAE and R-Squared values) to a CSV file at `/logs/benchmark_summary.csv` for inclusion in the ISEF research paper.

### Requirement 10: Dependency and Platform Constraints

**User Story:** As a developer, I want the project to use only lightweight, Raspberry Pi-compatible libraries, so that deployment is reliable on constrained hardware.

#### Acceptance Criteria

1. THE Edge_Server SHALL use only `opencv-python-headless`, `numpy`, `pySerial`, `flask`, and `tflite-runtime` as direct runtime dependencies listed in its requirements file.
2. THE Edge_Server SHALL NOT import or depend on the full TensorFlow library at runtime.
3. WHILE running on a Raspberry Pi 4 with 2 GB RAM and processing inference requests at a rate of 1 frame per second, THE Edge_Server SHALL maintain total process resident memory (RSS) below 500 MB.
4. THE Capture_Module SHALL use `opencv-python-headless` for all image capture and image processing operations.
5. THE Training_Module SHALL use the full TensorFlow and Keras libraries (execution target is Google Colab, not the Raspberry Pi).
6. WHEN the Edge_Server starts on a Raspberry Pi 4 with 2 GB RAM, THE Edge_Server SHALL complete initialization and be ready to accept requests within 30 seconds.
