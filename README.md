# Sign Language Recognition on Apple Vision Pro

An Apple Vision Pro app that uses the headset's hand tracking to:

1. **Collect data:** record labelled hand-joint data for sign-language gestures and save it as CSV.
2. **Recognize signs:** run trained models on-device, in real time and fully offline, and show the result as text (and speech).

Recognized signs: **Hello, Thank You, Yes, No, Help** (plus **Rest** for no sign).

```
Hand tracking (30 fps) → feature extraction → on-device Core ML model → text / speech
```

## Repository layout

| Path | Contents |
|---|---|
| `SignLanguageRecorder/` | The visionOS app (SwiftUI + ARKit + Core ML) |
| `SignLanguageRecorder.xcodeproj` | Xcode project |
| `Packages/RealityKitContent/` | RealityKit asset package used by the app |
| `Data/` | Recorded sessions, one CSV per subject (`S01`–`S05`). `Data/excluded/` holds a practice run that is not used for training. |
| `notebook/` | Exploratory analysis: preprocessing, visualisation, feature extraction, model comparison, CNN hyperparameter search, ensembles |
| `cnn/` | Temporal CNN / LSTM training script and Core ML export |
| `lightgbm/` | LightGBM / XGBoost notebooks, training pipeline, saved model and results, Core ML export |
| `results/cnn/` | CNN evaluation results (metrics, confusion matrices) |

## Requirements

- Apple Vision Pro, visionOS 26.5 or later
- Xcode 26 or later
- Python 3.12 for training (packages listed in `lightgbm/requirements.txt`; the CNN scripts also need `torch` and `coremltools`)

## Running the app

1. Open `SignLanguageRecorder.xcodeproj` in Xcode.
2. Under **Signing & Capabilities**, choose your own team (the bundle ID is `com.example.SignLanguageRecorder`; change it if needed).
3. Build and run on the Vision Pro.
4. Allow hand-tracking and world-tracking access when asked.

The app has two modes.

### 1. Data collection

A guided loop records each sign: warm-up → 2 s "get ready" → 3 s recording → **Keep** or **Redo**. Each window is labelled automatically, so no manual labelling is needed. A live hand skeleton (cyan = left, green = right) shows the subject how well their hands are being tracked.

Recordings are saved as one CSV per session and appear in the **Files** app, so they can be copied off the device without a Mac.

### 2. Real-time recognition

Two models run side by side on the live hand-tracking stream so their predictions can be compared:

| | CNN | LightGBM |
|---|---|---|
| Model | Temporal CNN | Gradient-boosted trees (1080 trees) |
| Input | 90 frames × 164 values (head-relative joint coordinates, normalized, + 2 hand-tracking flags) | 324 features (mean and std of each head-relative coordinate over the window) |
| Speech output | Yes | No (text only) |
| Accuracy (leave-one-subject-out) | 75.7% (macro-F1 0.750) | 80.8% (macro-F1 0.806) |

Each model keeps a rolling window of the last 90 frames (~3 s) and runs every 5 frames (~6 times per second) in the background. A sign is shown only when it is not `Rest` and the confidence is at least 0.60. All inference runs on the device; no network connection is needed.

Tuning parameters (in `SignClassifier.swift` and `LGBMClassifier.swift`):

| Parameter | Default | Effect |
|---|---|---|
| `windowSize` | 90 | Shorter = faster response, less context. LightGBM only: the CNN's window is fixed by the model (read from `sign_cnn_norm.json`). |
| `inferenceStride` | 5 | Larger = less computation, fewer updates |
| `confidenceThreshold` | 0.60 | Higher = fewer false positives |

**Known limitation:** the LightGBM model was trained on whole gestures but runs on a 90-frame rolling average, so a quick sign (e.g. `No`) can be read as `Rest`. A shorter window (45–60 frames) may help but is untested. Inference latency has not been measured yet.

## CSV format

Each row is one frame. **182 columns = 13 metadata + 7 head pose + 162 joint coordinates.**

**Metadata**

| Column | Meaning |
|---|---|
| `schema_version` | CSV format version |
| `subject_id` | Subject code (e.g. `S01`); used for leave-one-subject-out splits |
| `session_id` | Recording session (date and time) |
| `dominant_hand` | `right` or `left` |
| `attempt_id` | Pass number: `0` = warm-up, `1`–`10` = real attempts |
| `sign_label` | `Hello`, `ThankYou`, `Yes`, `No`, `Help` or `Rest` |
| `window_id` | Unique ID of each recorded window; use it to split the file into samples |
| `is_warmup` | `1` for warm-up windows |
| `kept` | `1` = kept, `0` = discarded with Redo |
| `frame_index` | Frame number within the window |
| `timestamp` | Device time in seconds |
| `left_hand_tracked`, `right_hand_tracked` | `1` if that hand was tracked in this frame |

**Head pose:** `head_x`, `head_y`, `head_z` (position in metres) and `head_qx`, `head_qy`, `head_qz`, `head_qw` (orientation quaternion).

**Joints:** columns are named `{hand}_{joint}_{axis}`, with hand `L` or `R`, 27 joints per hand and axis `x`, `y` or `z` (from `L_wrist_x` to `R_littleFingerTip_z`). Values are raw ARKit world-space positions in metres. When a hand is not tracked, all of its columns are empty (NaN), never zero.

The 27 joints, in order:

```
wrist, forearmWrist, forearmArm,
thumbKnuckle, thumbIntermediateBase, thumbIntermediateTip, thumbTip,
indexFingerMetacarpal, indexFingerKnuckle, indexFingerIntermediateBase, indexFingerIntermediateTip, indexFingerTip,
middleFingerMetacarpal, middleFingerKnuckle, middleFingerIntermediateBase, middleFingerIntermediateTip, middleFingerTip,
ringFingerMetacarpal, ringFingerKnuckle, ringFingerIntermediateBase, ringFingerIntermediateTip, ringFingerTip,
littleFingerMetacarpal, littleFingerKnuckle, littleFingerIntermediateBase, littleFingerIntermediateTip, littleFingerTip
```

Reading one window in Python:

```python
import pandas as pd

df = pd.read_csv("Data/session_S01_20260821_135029.csv")
df = df[(df["kept"] == 1) & (df["is_warmup"] == 0)]
for window_id, w in df.groupby("window_id"):
    w = w.sort_values("frame_index")
    label = w["sign_label"].iloc[0]
    # w is one sample: (frames × columns)
```

## Dataset

5 subjects, 300 kept windows, 50 per sign.

## Training the models

**CNN**

```bash
python3 cnn/lstm_cnn.py        # trains and evaluates CNN and LSTM; writes results/cnn/
python3 cnn/export_coreml.py   # converts the CNN to Core ML (writes to results/cnn/)
```

**LightGBM:** run the notebooks in `lightgbm/` in order (1 → 5), then:

```bash
python3 lightgbm/export_coreml.py   # converts the LightGBM model to Core ML
```

Both export scripts check that the Core ML model gives the same predictions as the original model. The LightGBM export writes `SignLGBM.mlpackage` and `sign_lgbm_norm.json` straight into `SignLanguageRecorder/`. The CNN export writes `SignCNN.mlpackage` and `sign_cnn_norm.json` to `results/cnn/`; copy them into `SignLanguageRecorder/`. Xcode picks up files in that folder automatically.

Preprocessing (head-relative coordinates, interpolation of missing frames, normalization) is reimplemented in Swift (`SignPreprocessor.swift`, `LGBMPreprocessor.swift`) to match the Python code exactly. Normalization values are stored in the `*_norm.json` files, not inside the Core ML models.
