# Design Document: Spirulina Counter

## Overview

The Spirulina Counter is a five-module Python system for automated microalgae counting, targeting the ISEF science fair competition. It runs on a Raspberry Pi 4 (2GB RAM) with a USB microscope camera and a Pico-based motorized stage, providing end-to-end workflow from data capture through cloud training to real-time edge inference.

The system decomposes into:

1. **capture_dataset.py** — UVC camera stream with hemocytometer ROI cropping and JPEG persistence
2. **train_colab.py** — MobileNetV2 transfer learning with Grad-CAM visualization (Google Colab)
3. **quantize_model.py** — INT8 TFLite conversion for edge deployment
4. **app.py** — Edge inference server with serial motor control and Flask HTTP dashboard
5. **benchmark.py** — Accuracy benchmarking with MAE/R² statistics and CSV logging

Key constraints driving the design:
- 2GB RAM ceiling on RPi4 (process RSS < 500MB)
- tflite-runtime only (no full TensorFlow at edge)
- Inference latency < 85ms per frame
- Serial protocol to Sangaboard at 115200 baud with blocking command/reply
- Multi-client Flask dashboard without degrading inference throughput

## Architecture

```mermaid
graph TB
    subgraph "Google Colab (Cloud)"
        DS[Dataset Upload] --> TM[train_colab.py]
        TM --> MF[model_float32.h5]
        TM --> GC[Grad-CAM PNGs]
    end

    subgraph "Dev Machine / Pi"
        MF --> QM[quantize_model.py]
        QM --> MT[model_quantized.tflite]
    end

    subgraph "Raspberry Pi 4 (Edge)"
        CAM[USB Camera /dev/video0] --> CAP[capture_dataset.py]
        CAP --> RAW[/dataset/raw/*.jpg]

        CAM --> APP[app.py]
        MT --> APP
        APP --> SER[Serial /dev/ttyACM0]
        SER --> PICO[Sangaboard Pico]
        APP --> FLASK[Flask :5000]
        FLASK --> DASH[HTML Dashboard /]
        FLASK --> VF[MJPEG Stream /video_feed]
    end

    subgraph "Benchmarking"
        APP --> BM[benchmark.py]
        BM --> CSV[/logs/benchmark.csv]
        BM --> SUM[/logs/benchmark_summary.csv]
    end
```

### Module Interaction Sequence (Edge Runtime)

```mermaid
sequenceDiagram
    participant C as USB Camera
    participant A as app.py
    participant T as TFLite Interpreter
    participant S as Sangaboard (Serial)
    participant F as Flask Clients

    A->>C: Open /dev/video0
    A->>T: Load model_quantized.tflite
    A->>S: Open /dev/ttyACM0 @ 115200

    loop Inference Loop (background thread)
        C->>A: Read frame
        A->>A: Preprocess (resize 224x224, normalize)
        A->>T: invoke()
        T->>A: confidence scores
        A->>A: Draw bounding boxes, update count
        A->>A: Store processed frame in shared buffer
    end

    F->>A: GET /video_feed
    A->>F: MJPEG multipart stream (reads shared buffer)

    F->>A: POST /move (direction, steps)
    A->>S: MR <x> <y> 0\n
    S->>A: done\n
    A->>F: 200 OK
```

### Design Decisions

| Decision | Choice | Rationale |
|----------|--------|-----------|
| Inference runtime | tflite-runtime (not full TF) | ~30MB vs ~400MB+ install; fits in 500MB RSS budget |
| Quantization | Dynamic range INT8 | No representative dataset required on device; < 4MB model |
| Web framework | Flask (threaded mode) | Lightweight, simple MJPEG pattern; adequate for ≤3 clients |
| Video streaming | MJPEG multipart/x-mixed-replace | Universal browser support, no WebSocket/JS complexity |
| Frame sharing | threading.Lock + shared numpy buffer | Decouples inference loop from HTTP serving threads |
| Motor protocol | Synchronous serial with 30s timeout | Matches Sangaboard ASCII command/reply contract |
| Inference loop | Dedicated daemon thread | Prevents Flask request handling from blocking inference |

## Components and Interfaces

### 1. Capture Module (`capture_dataset.py`)

**Responsibility**: Interactive data collection from USB microscope.

```python
# Public interface
def initialize_camera(device: str) -> cv2.VideoCapture
def crop_roi(frame: np.ndarray) -> np.ndarray
def save_micrograph(image: np.ndarray, output_dir: Path, index: int) -> str
def get_next_index(path: Path) -> int
def main() -> None
```

**Dependencies**: `opencv-python-headless`, `numpy`

**I/O**: Reads from `/dev/video0`, writes JPEG files to `/dataset/raw/`

### 2. Training Module (`train_colab.py`)

**Responsibility**: Fine-tune MobileNetV2 for binary cell detection on Colab GPU.

```python
# Public interface
def load_dataset(csv_path: Path, img_dir: Path) -> pd.DataFrame
def build_generators(df: pd.DataFrame) -> Tuple[ImageDataGenerator, ImageDataGenerator]
def build_model() -> keras.Model
def compute_gradcam(model: keras.Model, img_array: np.ndarray, layer_name: str) -> np.ndarray
def export_gradcam_overlays(model: keras.Model, df: pd.DataFrame, num_samples: int) -> None
def train() -> Tuple[keras.Model, keras.callbacks.History]
```

**Dependencies**: `tensorflow`, `keras`, `opencv-python`, `pandas`, `numpy`

**I/O**: Reads `/dataset/raw/` + `labels.csv`, writes `model_float32.h5` + `/outputs/gradcam/*.png`

### 3. Quantization Module (`quantize_model.py`)

**Responsibility**: Convert Keras model to INT8 TFLite flatbuffer.

```python
# Public interface
def load_keras_model(model_path: str) -> tf.keras.Model
def convert_dynamic_range(model: tf.keras.Model, output_path: str) -> bytes
def convert_full_int8(model: tf.keras.Model, output_path: str, dataset_dir: str) -> bytes
def validate_tflite_model(model_path: str) -> None
def main() -> None
```

**Dependencies**: `tensorflow`, `numpy`, `opencv-python` (optional, for calibration)

**I/O**: Reads `model_float32.h5`, writes `model_quantized.tflite`

### 4. Edge Server (`app.py`)

**Responsibility**: Real-time inference, motor control, and HTTP dashboard on RPi4.

```python
# --- Inference Engine ---
class InferenceEngine:
    """Manages TFLite model loading and frame inference."""
    
    def __init__(self, model_path: str):
        """Load tflite-runtime Interpreter and allocate tensors."""
        
    def preprocess(self, frame: np.ndarray) -> np.ndarray:
        """Resize to 224x224, normalize to [0.0, 1.0] float32."""
        
    def predict(self, preprocessed: np.ndarray) -> float:
        """Run inference, return confidence score. Must complete < 85ms."""
        
    def detect_cells(self, frame: np.ndarray) -> List[Detection]:
        """Full pipeline: preprocess -> predict -> threshold -> detections."""


# --- Motor Controller ---
class MotorController:
    """Serial interface to Sangaboard Pico."""
    
    def __init__(self, port: str = "/dev/ttyACM0", baud: int = 115200):
        """Open serial connection. Graceful fallback if unavailable."""
        
    @property
    def available(self) -> bool:
        """Whether serial connection is active."""
        
    def move_stage(self, x_steps: int, y_steps: int) -> bool:
        """Send MR command, wait for 'done\\n' reply (30s timeout)."""
        
    def close(self) -> None:
        """Release serial port."""


# --- Frame Pipeline ---
class FramePipeline:
    """Thread-safe camera capture and inference loop."""
    
    def __init__(self, camera_device: str, engine: InferenceEngine):
        """Initialize camera and inference engine."""
        
    def start(self) -> None:
        """Start background inference thread."""
        
    def get_latest_frame(self) -> Optional[np.ndarray]:
        """Return most recent processed frame (with overlays)."""
        
    @property
    def cell_count(self) -> int:
        """Cumulative cell count across all processed frames."""
        
    def stop(self) -> None:
        """Stop inference loop and release camera."""


# --- Flask Application ---
app = Flask(__name__)

@app.route("/")
def dashboard() -> str:
    """Serve HTML dashboard with count stats and stage controls."""

@app.route("/video_feed")
def video_feed() -> Response:
    """MJPEG multipart stream from FramePipeline."""

@app.route("/move", methods=["POST"])
def move_stage() -> Response:
    """Accept direction/steps, delegate to MotorController."""
```

**Dependencies**: `flask`, `tflite-runtime`, `opencv-python-headless`, `numpy`, `pyserial`

**I/O**: Reads `/dev/video0` + `model_quantized.tflite` + `/dev/ttyACM0`; serves HTTP on port 5000

### 5. Benchmark Module (`benchmark.py`)

**Responsibility**: Statistical accuracy comparison between automated and manual counts.

```python
# Public interface
class BenchmarkRecord:
    """Single comparison data point."""
    timestamp: str          # ISO 8601
    ground_truth: int       # Manual count
    predicted: int          # Automated count
    latency_ms: float       # Prediction latency

class BenchmarkRunner:
    """Manages benchmark recording and statistics."""
    
    def __init__(self, csv_path: Path = Path("/logs/benchmark.csv")):
        """Initialize with CSV path, creating file with headers if needed."""
    
    def add_record(self, manual_count: int, predicted_count: int, latency_ms: float) -> None:
        """Append a benchmark record to CSV."""
    
    def validate_input(self, value: Any) -> int:
        """Validate manual count is non-negative integer in [0, 10_000_000]."""
    
    def compute_mae(self) -> float:
        """Mean Absolute Error across all records. Requires >= 2 records."""
    
    def compute_r_squared(self) -> float:
        """R² coefficient of determination. Requires >= 2 records."""
    
    def export_summary(self, output_path: Path = Path("/logs/benchmark_summary.csv")) -> None:
        """Write MAE and R² to summary CSV."""

def main() -> None:
    """CLI interface for adding records and viewing/exporting summaries."""
```

**Dependencies**: `numpy` (for statistics), standard library (`csv`, `datetime`, `pathlib`)

**I/O**: Reads/writes `/logs/benchmark.csv` and `/logs/benchmark_summary.csv`

## Data Models

### File System Layout

```
/
├── dataset/
│   ├── raw/                          # Captured micrographs
│   │   └── img_YYYYMMDD_HHMMSS_NNN.jpg
│   └── labels.csv                    # Training labels
├── outputs/
│   └── gradcam/                      # Grad-CAM overlay PNGs
├── logs/
│   ├── benchmark.csv                 # Benchmark records
│   └── benchmark_summary.csv         # Statistical summary
├── model_float32.h5                  # Full Keras model (Colab output)
├── model_quantized.tflite            # INT8 quantized (< 4MB)
├── capture_dataset.py
├── train_colab.py
├── quantize_model.py
├── app.py
└── benchmark.py
```

### Detection Data Structure

```python
@dataclass
class Detection:
    """Single cell detection result from a frame."""
    confidence: float       # [0.0, 1.0] — threshold at 0.50
    bbox: Tuple[int, int, int, int]  # (x, y, width, height) in pixels
    frame_index: int        # Sequential frame number
```

### Benchmark CSV Schema

| Column | Type | Description |
|--------|------|-------------|
| Timestamp | str (ISO 8601) | When the benchmark was recorded |
| GroundTruth_Count | int | Manual visual cell count |
| Predicted_Count | int | Automated count from app.py |
| Latency_MS | float | Inference latency in milliseconds |

### Motor Command Protocol

```
Request:  MR <x_steps> <y_steps> 0\n
Response: done\n

Constraints:
  - x_steps, y_steps: integers in [-100000, 100000]
  - Timeout: 30 seconds for reply
  - Baud: 115200, 8N1
```

### Flask Dashboard State (In-Memory)

```python
@dataclass
class DashboardState:
    """Shared state between inference thread and Flask handlers."""
    current_frame: Optional[np.ndarray]   # Latest processed frame with overlays
    frame_lock: threading.Lock            # Protects current_frame access
    cumulative_count: int                 # Total cells detected
    current_frame_count: int              # Cells in most recent frame
    fps: float                            # Current inference framerate
    motor_available: bool                 # Whether serial connection is active
```

### Training Configuration

```python
# Fixed hyperparameters from requirements
IMG_SIZE = (224, 224, 3)          # MobileNetV2 input shape
BATCH_SIZE = 32
EPOCHS = 30
LEARNING_RATE = 0.0001
OPTIMIZER = "Adam"
LOSS = "binary_crossentropy"
AUGMENTATION = {
    "rotation_range": 20,          # degrees
    "horizontal_flip": True,
    "vertical_flip": True,
    "brightness_range": [0.8, 1.2],
}
```

## Correctness Properties

*A property is a characteristic or behavior that should hold true across all valid executions of a system — essentially, a formal statement about what the system should do. Properties serve as the bridge between human-readable specifications and machine-verifiable correctness guarantees.*

### Property 1: ROI crop preserves expected dimensions

*For any* input frame with height >= ROI_Y + ROI_H and width >= ROI_X + ROI_W, `crop_roi(frame)` shall produce an image of exactly shape `(ROI_H, ROI_W, channels)` where channels matches the input frame's channel count.

**Validates: Requirements 2.1**

### Property 2: Micrograph filename matches timestamp format

*For any* valid timestamp and sequential index in [0, 999], the generated filename shall match the regex pattern `img_\d{8}_\d{6}_\d{3}\.jpg` and the index portion shall be zero-padded to exactly 3 digits.

**Validates: Requirements 2.3**

### Property 3: Save confirmation message contains path and dimensions

*For any* absolute file path string and (width, height) dimension pair, the confirmation message produced after saving shall contain both the complete file path and the dimension string formatted as `width×height` (or equivalent).

**Validates: Requirements 2.4**

### Property 4: Grad-CAM overlay preserves image dimensions

*For any* original image and computed heatmap, the overlay output shall have identical height and width to the original image, and all pixel values shall remain in [0, 255].

**Validates: Requirements 4.3**

### Property 5: Frame preprocessing produces normalized tensor

*For any* input image of arbitrary dimensions (H, W, C) where H >= 1, W >= 1, and C in {1, 3}, `preprocess(frame)` shall produce a numpy array of shape `(1, 224, 224, 3)` with dtype float32 and all values in the range [0.0, 1.0].

**Validates: Requirements 6.3**

### Property 6: Detection confidence threshold determines inclusion

*For any* confidence score in [0.0, 1.0], the detection shall be included in results if and only if the score is >= 0.50. Scores below 0.50 shall produce no bounding box or count increment.

**Validates: Requirements 6.5**

### Property 7: Cumulative cell count equals sum of frame detections

*For any* sequence of N frames, each producing a non-negative integer detection count, the cumulative cell count after processing all N frames shall equal the sum of all individual frame detection counts (excluding any skipped frames).

**Validates: Requirements 6.6**

### Property 8: Timed-out frames do not increment count

*For any* frame where inference duration exceeds 85 milliseconds, the cumulative cell count before and after processing that frame shall be equal (i.e., zero increment).

**Validates: Requirements 6.9**

### Property 9: Motor command formatting matches protocol

*For any* integer pair (x_steps, y_steps) where both values are in [-100000, 100000], the formatted serial command shall be exactly the ASCII string `MR <x_steps> <y_steps> 0\n` with no additional whitespace or characters.

**Validates: Requirements 7.2**

### Property 10: Motor command input validation rejects invalid parameters

*For any* input to `move_stage` where either parameter is not an integer, or either parameter is outside the range [-100000, 100000], the function shall reject the command without sending any data over the serial connection and shall return a failure indication.

**Validates: Requirements 7.6, 8.6**

### Property 11: Benchmark input validation accepts valid range only

*For any* value, `validate_input(value)` shall accept it if and only if it is a non-negative integer in [0, 10,000,000]. All other values (negative integers, floats, strings, values > 10,000,000) shall be rejected with an error.

**Validates: Requirements 9.1, 9.2**

### Property 12: Benchmark CSV round-trip preserves data

*For any* valid BenchmarkRecord (ISO 8601 timestamp, non-negative integer ground truth and predicted counts, positive float latency), writing the record to CSV and reading it back shall produce values equivalent to the original record.

**Validates: Requirements 9.4**

### Property 13: MAE computation correctness

*For any* list of at least 2 pairs of (predicted_count, ground_truth_count) where all values are non-negative integers, the computed MAE shall equal `sum(|predicted_i - ground_truth_i|) / n` within floating-point tolerance.

**Validates: Requirements 9.6**

### Property 14: R-squared computation correctness

*For any* list of at least 2 pairs of (predicted_count, ground_truth_count) where ground truth values are not all identical, the computed R² shall equal `1 - SS_res / SS_tot` where `SS_res = sum((actual_i - predicted_i)²)` and `SS_tot = sum((actual_i - mean(actual))²)`, within floating-point tolerance.

**Validates: Requirements 9.7**

## Error Handling

### Capture Module (`capture_dataset.py`)

| Error Condition | Detection Method | Response | Recovery |
|----------------|-----------------|----------|----------|
| Camera device not found | `os.path.exists()` check | Log to stderr | Exit with non-zero code |
| Stream fails to open within 5s | `cap.isOpened()` after timeout | Log to stderr | Exit with non-zero code |
| Stream disconnects mid-capture | `cap.read()` returns False | Log to stderr, close window | Exit within 3 seconds |
| Write permission denied | `cv2.imwrite()` returns False | Log to stderr | Continue capturing |
| Disk space exhausted | `OSError` on write | Log to stderr | Continue capturing |

### Training Module (`train_colab.py`)

| Error Condition | Detection Method | Response | Recovery |
|----------------|-----------------|----------|----------|
| Labels CSV not found | `Path.exists()` check | Log error | Exit |
| Missing image files | Per-file existence check | Log warning | Skip missing, continue |
| Grad-CAM computation fails | try/except around gradient tape | Log error + image ID | Skip image, continue |
| Training interrupted | KeyboardInterrupt / signal | Do not overwrite model | Preserve existing .h5 |

### Quantization Module (`quantize_model.py`)

| Error Condition | Detection Method | Response | Recovery |
|----------------|-----------------|----------|----------|
| Input model not found | `os.path.exists()` check | Print to stderr | Exit non-zero within 5s |
| Incompatible model format | TFLiteConverter exception | Print to stderr | Exit non-zero, no partial output |
| Output exceeds 4MB | Size check after conversion | Log warning | Still save file (soft constraint) |

### Edge Server (`app.py`)

| Error Condition | Detection Method | Response | Recovery |
|----------------|-----------------|----------|----------|
| Camera unavailable | `cap.isOpened()` fails | Log error + device path | Exit non-zero within 5s |
| Model file missing/corrupt | Interpreter load exception | Log error + file path | Exit non-zero within 5s |
| Serial port unavailable | `serial.SerialException` | Log warning | Continue without motor |
| Motor timeout (30s) | `serial.readline()` timeout | Log error + command | Mark motion as failed |
| Frame inference > 85ms | Timer check after invoke | Skip frame detections | Proceed to next frame |
| Invalid motor parameters | Type/range check | Log error + values | Reject command, no serial write |
| Invalid HTTP stage request | Request parameter validation | Return error response | Don't alter stage position |
| Video feed not ready | Null frame buffer check | Serve placeholder image | Continue normally |
| RAM approaching 500MB | Periodic RSS check (optional) | Log warning | Reduce frame buffer size |

### Benchmark Module (`benchmark.py`)

| Error Condition | Detection Method | Response | Recovery |
|----------------|-----------------|----------|----------|
| Invalid manual count input | Type and range validation | Display error with valid range | Re-prompt user |
| CSV file missing | `Path.exists()` check | Create with header row | Proceed normally |
| < 2 records for summary | Row count check | Display minimum required | Skip computation |
| CSV write failure | IOError exception | Log error | Report to user |

## Testing Strategy

### Dual Testing Approach

This project uses both **unit/example tests** and **property-based tests** for comprehensive coverage:

- **Property-based tests** (using [Hypothesis](https://hypothesis.readthedocs.io/) for Python): Verify universal invariants across randomly generated inputs. Each property test runs a minimum of 100 iterations.
- **Unit/example tests** (using `pytest`): Verify specific scenarios, edge cases, integration points, and error handling paths.
- **Integration tests**: Verify hardware interactions with mocked devices (camera, serial, filesystem).

### Property-Based Testing Configuration

**Library**: Hypothesis (Python)
**Minimum iterations**: 100 per property (`@settings(max_examples=100)`)
**Tag format**: Each property test includes a comment referencing its design property:

```python
# Feature: spirulina-counter, Property 5: Frame preprocessing produces normalized tensor
@given(st.integers(min_value=1, max_value=4096), st.integers(min_value=1, max_value=4096))
def test_preprocess_output_shape_and_range(width, height):
    ...
```

### Test Organization

```
tests/
├── test_capture.py          # Properties 1-3, unit tests for camera init
├── test_training.py         # Property 4, unit tests for model architecture
├── test_quantize.py         # Unit tests for conversion pipeline
├── test_inference.py        # Properties 5-8, detection logic
├── test_motor.py            # Properties 9-10, serial command formatting
├── test_benchmark.py        # Properties 11-14, statistics, CSV I/O
├── test_flask_routes.py     # Integration tests for HTTP endpoints
└── conftest.py              # Shared fixtures (mock camera, mock serial)
```

### Property Test Mapping

| Test File | Properties | What's Tested |
|-----------|-----------|---------------|
| test_capture.py | 1, 2, 3 | ROI crop dimensions, filename format, confirmation message |
| test_training.py | 4 | Grad-CAM overlay dimension preservation |
| test_inference.py | 5, 6, 7, 8 | Preprocessing normalization, threshold logic, counting |
| test_motor.py | 9, 10 | Command formatting, input validation |
| test_benchmark.py | 11, 12, 13, 14 | Input validation, CSV round-trip, MAE, R² |

### Unit Test Coverage (Non-PBT)

| Area | Tests |
|------|-------|
| Camera initialization | Open success, device not found, timeout |
| Training pipeline | Model architecture verification, augmentation config, checkpoint saving |
| Quantization | Successful conversion, missing input, size validation |
| Flask routes | Dashboard response, video feed content-type, placeholder image, error responses |
| Serial comms | Connection success, port unavailable (graceful degradation), timeout handling |
| Benchmark CLI | Summary with insufficient data, file creation, export |

### Integration Test Strategy

Integration tests require either real hardware or hardware mocks:

- **Camera tests**: Use OpenCV's `VideoCapture` with a test video file as device substitute
- **Serial tests**: Use `unittest.mock.patch` on `serial.Serial` or a virtual serial port pair
- **Flask tests**: Use Flask's test client (`app.test_client()`)
- **Filesystem tests**: Use `tmp_path` pytest fixture for isolated file I/O

### Performance Tests (Manual / CI on RPi4)

- Inference latency < 85ms (measured with `time.perf_counter()`)
- Process RSS < 500MB (measured with `psutil.Process().memory_info().rss`)
- Flask startup < 5 seconds
- Concurrent client load (3 clients) without >10% inference slowdown

