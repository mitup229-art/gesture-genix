# Gesture Genix — AI-Based Hand Sign Interpreter
> **MCA Final Capstone Project**  
> Computer Vision • Machine Learning • Real-Time Offline Inference • Speech Synthesis

---

## Overview

**Gesture Genix** is an end-to-end AI system designed to bridge the communication gap between sign language users and non-signers. Using a standard laptop webcam, the system:
1. Detects and tracks 21 3D hand keypoints in real time using the **MediaPipe Tasks API**.
2. Normalizes landmark geometry into a 42-dimensional scale- and translation-invariant feature vector.
3. Classifies up to 10 hand gestures using a multi-layer perceptron (**MLP Neural Network** via `scikit-learn`).
4. Smooths frame-by-frame predictions using a 10-frame majority-vote buffer to eliminate jitter.
5. Assembles gestures into grammatically fluent, punctuated sentences (**NLP Layer**).
6. Converts finished sentences to spoken audio using an offline text-to-speech engine (**pyttsx3** via Windows SAPI5) whenever the signer pauses.
7. Logs conversation transcripts and session metadata into an embedded **SQLite database**.
8. Serves an interactive **Web Dashboard** (`Flask`) for browser-based demonstration and evaluation.

---

## System Architecture

```
[ Webcam Feed ]
       │
       ▼
[ MediaPipe Tasks API ] ──► Extracts 21 hand landmarks (x, y)
       │
       ▼
[ Normalization ] ────────► Translation (wrist @ 0) + Bounding-box diagonal scale
       │                    Produces invariant (42,) feature vector
       ▼
[ MLP Classifier ] ───────► (128 -> 64 -> 32) Dense Neural Network (Scikit-Learn)
       │
       ▼
[ Majority Vote Buffer ] ─► 10-frame temporal smoothing window
       │
       ▼
[ NLP SentenceBuffer ] ───► Temporal de-duplication, clause smoothing, punctuation
       │
       ├──► [ SQLite DB ] ──► Logs timestamp, sentence, tokens, confidence
       │
       ├──► [ pyttsx3 ] ───► Non-blocking background speech synthesis
       │
       └──► [ Web UI / HUD ] ─► Real-time browser dashboard & OpenCV video feed
```

---

## Project Structure

```
gesture-genix/
├── data/
│   ├── history.db                     # SQLite conversation history database (runtime)
│   ├── models/
│   │   ├── gesture_classifier.pkl     # Trained MLP classifier pipeline + label encoder
│   │   ├── label_map.json             # Index-to-gesture mapping
│   │   └── hand_landmarker.task       # MediaPipe Tasks model asset (auto-downloaded)
│   └── raw_landmarks/
│       └── landmarks.csv              # Normalized 42D landmark dataset
├── src/
│   ├── config.py                      # Shared constants, paths, gesture dictionary
│   ├── landmark_utils.py              # MediaPipe Tasks wrapper & coordinate normalization
│   ├── capture.py                     # Phase 1: Camera & landmark tracking sanity check
│   ├── data_collector.py              # Phase 2: Interactive webcam sample recorder
│   ├── generate_synthetic_data.py     # Option: 10-gesture synthetic baseline dataset generator
│   ├── import_external_dataset.py     # Option: Online/Kaggle MediaPipe dataset importer
│   ├── train_classifier.py            # Phase 3: Train MLP neural net & print metrics
│   ├── nlp_layer.py                   # Phase 4: Sentence building, de-duplication, & polish
│   ├── db_logger.py                   # SQLite history logger & query utility
│   ├── inference.py                   # Phase 5: Live OpenCV desktop inference & TTS
│   ├── diag.py                        # Environment diagnostic script
│   └── web/
│       ├── app.py                     # Flask live web server & MJPEG stream
│       └── templates/
│           └── index.html             # Modern web dashboard UI
├── tests/
│   └── test_all.py                    # Automated unit tests
├── requirements.txt                   # Pinned Python package dependencies
├── gesture_genix_presentation.pptx    # Project presentation slide deck
└── README.md
```

---

## Supported Gesture Vocabulary

| Key | Gesture Token | Spoken / Display Form | Typical Sign Description |
|:---:|:--------------|:----------------------|:-------------------------|
| `0` | `hello`       | *"Hello!"*            | Open palm, fingers spread upwards |
| `1` | `yes`         | *"Yes!"*              | Closed fist |
| `2` | `no`          | *"No!"*               | Index & middle finger tapping thumb |
| `3` | `please`      | *"Please"*            | Flat open hand across chest |
| `4` | `thank_you`   | *"Thank you"*         | Flat hand moving slightly forward |
| `5` | `i_love_you`  | *"I love you!"*       | Thumb, index, and pinky extended (ILY) |
| `6` | `peace`       | *"Peace!"*            | Index & middle finger extended in V-shape |
| `7` | `thumbs_up`   | *"Good"*              | Fist with thumb extended vertically up |
| `8` | `thumbs_down` | *"Not good"*          | Fist with thumb pointing vertically down |
| `9` | `stop`        | *"Stop!"*             | Flat palm facing outward directly to camera |

---

## Quickstart Guide

### 1. Activate Environment & Install Dependencies
```powershell
.\venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Verify Webcam & Skeleton Tracking (Phase 1)
```powershell
cd src
python capture.py
```
*Displays live camera feed with 21 green skeletal landmarks drawn on your hand. Press `q` to exit.*

### 3. Prepare Training Data (Phase 2)
Choose one of three options:
- **Record your own real hand signs (recommended for live accuracy):**
  ```powershell
  python data_collector.py
  ```
  Controls: `0`–`9` select gesture, `r` toggle recording, `s` summary, `q` quit.
- **Import online / Kaggle MediaPipe dataset (4 gestures):**
  ```powershell
  python import_external_dataset.py
  ```
- **Generate instant 10-gesture synthetic baseline (2,500 samples):**
  ```powershell
  python generate_synthetic_data.py
  ```

### 4. Train the Neural Classifier (Phase 3)
```powershell
python train_classifier.py
```
*Trains an `MLPClassifier(128, 64, 32)` on normalized 42D vectors, outputs classification report, confusion matrix, 5-fold CV score, and saves `data/models/gesture_classifier.pkl`.*

### 5. Run Live Inference (Phase 4 & 5)

#### Option A: Desktop OpenCV Application
```powershell
python inference.py
```
- Real-time HUD showing detected gesture, confidence %, and live sentence buffer.
- Auto-speaks via text-to-speech when you drop your hand for ~1.2 seconds.
- Press `s` to speak immediately, `c` to clear buffer, `q` to quit.

#### Option B: Modern Web Dashboard (Recommended for Presentations)
```powershell
python web\app.py
```
Open your browser at **[http://127.0.0.1:5000](http://127.0.0.1:5000)** for the live MJPEG video stream, confidence meter, sentence buffer, manual speech controls, vocabulary tags, and SQLite session history.

### 6. Run Automated Test Suite
```powershell
python -m unittest tests\test_all.py
```
