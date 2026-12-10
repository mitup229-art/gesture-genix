# Gesture Genix — AI-Based Hand Sign Interpreter
> **MCA Final Capstone Project**  
> Computer Vision • Machine Learning • Real-Time Offline Inference • Speech Synthesis

---

## Overview

**Gesture Genix** is an end-to-end AI system designed to bridge the communication gap between sign language users and non-signers. Using a standard laptop webcam, the system:
1. Detects and tracks 21 3D hand keypoints in real time using the **MediaPipe Tasks API**.
2. Normalizes landmark geometry into a 42-dimensional scale- and translation-invariant feature vector.
3. Classifies **15 hand signs** (left or right hand via mirror augmentation) using an **MLP Neural Network** (`scikit-learn`).
4. Prevents false triggers on random hand movement or resting hands using a **6-layer stabilization pipeline** (motion gate, `none`-class rejection, confidence threshold, top-2 probability margin, dual-hand OOD centroid check, consensus majority vote, and hold filter).
5. Assembles gestures into grammatically fluent, punctuated sentences (**NLP Layer**).
6. Converts finished sentences to spoken audio using an offline text-to-speech engine (**pyttsx3** via Windows SAPI5) whenever the signer pauses.
7. Logs conversation transcripts and real average confidence scores into an embedded **SQLite database**.
8. Serves an interactive **Emoji Web Dashboard** (`Flask`) for browser-based demonstration and evaluation.

---

## System Architecture

```
[ Webcam Feed ]
       │
       ▼
[ MediaPipe Tasks API ] ──► Extracts 21 hand landmarks (x, y) in single pass
       │
       ▼
[ Normalization ] ────────► Translation (wrist @ 0) + Bounding-box diagonal scale
       │                    Produces invariant (42,) feature vector
       ▼
[ GestureRecognizer ] ────► Motion gate + MLP(128->64->32) + Margin + Dual-Hand OOD + Consensus
       │
       ▼
[ NLP SentenceBuffer ] ───► HOLD_FRAMES filter, de-dup, clause smoothing, punctuation
       │
       ├──► [ SQLite DB ] ──► Logs timestamp, sentence, tokens, real avg confidence
       │
       ├──► [ pyttsx3 ] ───► Non-blocking background speech synthesis
       │
       └──► [ Web UI / HUD ] ─► Emoji browser dashboard & OpenCV video feed
```

---

## Project Structure

```
gesture-genix/
├── data/
│   ├── history.db                     # SQLite conversation history database (runtime)
│   ├── models/
│   │   ├── gesture_classifier.pkl     # Trained MLP pipeline + dual-hand OOD bounds
│   │   ├── label_map.json             # Index-to-gesture mapping
│   │   └── hand_landmarker.task       # MediaPipe Tasks model asset (auto-downloaded)
│   └── raw_landmarks/
│       └── landmarks.csv              # Normalized 42D landmark dataset
├── docs/
│   ├── confusion_matrix.png           # Held-out test confusion matrix
│   └── training_report.txt            # Original & mirrored hand evaluation metrics
├── src/
│   ├── config.py                      # Shared constants, paths, 15-sign dictionary & thresholds
│   ├── landmark_utils.py              # MediaPipe Tasks wrapper & coordinate normalization
│   ├── recognizer.py                  # Shared motion/OOD/consensus anti-false-positive recognizer
│   ├── capture.py                     # Phase 1: Camera & landmark tracking sanity check
│   ├── check_features.py              # Phase 2: Live 42-feature sanity checker
│   ├── data_collector.py              # Phase 2: Interactive webcam sample recorder (0–9, a–e, n)
│   ├── generate_synthetic_data.py     # Option: 15-gesture synthetic baseline + 'none' generator
│   ├── import_external_dataset.py     # Option: Online/Kaggle MediaPipe dataset importer
│   ├── train_classifier.py            # Phase 3: Chronological split + mirror aug + dual OOD training
│   ├── nlp_layer.py                   # Phase 4: Hold filter, de-duplication, & fluency polish
│   ├── db_logger.py                   # SQLite history logger & query utility
│   ├── inference.py                   # Phase 5: Live OpenCV desktop inference & TTS
│   ├── diag.py                        # Environment diagnostic script
│   └── web/
│       ├── app.py                     # Flask live web server & MJPEG stream
│       └── templates/
│           └── index.html             # Emoji web dashboard UI
├── tests/
│   └── test_all.py                    # Automated unit tests
├── requirements.txt                   # Pinned Python package dependencies
├── gesture_genix_presentation.pptx    # Project presentation slide deck
└── README.md
```

---

## Supported Gesture Vocabulary (15 Signs)

| Key | Gesture Token | Spoken / Display Form | Typical Sign Description |
|:---:|:--------------|:----------------------|:-------------------------|
| `0` | `hello`       | *"Hello!"*            | Open hand, fingers spread apart |
| `1` | `yes`         | *"Yes!"*              | Closed fist |
| `2` | `no`          | *"No!"*               | Only index finger up |
| `3` | `please`      | *"Please"*            | Flat hand, fingers together, sideways |
| `4` | `thank_you`   | *"Thank you"*         | All fingertips touching |
| `5` | `i_love_you`  | *"I love you!"*       | Thumb, index, and pinky out |
| `6` | `peace`       | *"Peace!"*            | Index and middle finger in a V |
| `7` | `thumbs_up`   | *"Good"*              | Fist with thumb up |
| `8` | `thumbs_down` | *"Not good"*          | Fist with thumb down |
| `9` | `stop`        | *"Stop!"*             | Open hand, fingers together, upright |
| `a` | `ok`          | *"Okay"*              | Thumb and index make a circle |
| `b` | `call_me`     | *"Call me"*           | Thumb and pinky out, others folded |
| `c` | `cool`        | *"Cool!"*             | Index and pinky up, thumb tucked |
| `d` | `go`          | *"Go"*                | Index finger pointing sideways |
| `e` | `good_luck`   | *"Good luck!"*        | Index and middle fingers crossed |
| `n` | `none`        | *(ignored)*           | Resting / relaxed / non-sign hand poses |

---

## Quickstart Guide

### 1. Activate Environment & Install Dependencies
```powershell
.\venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Verify Webcam & Feature Extraction
```powershell
.\venv\Scripts\python.exe src\capture.py
.\venv\Scripts\python.exe src\check_features.py
```

### 3. Record or Prepare Training Data
```powershell
.\venv\Scripts\python.exe src\data_collector.py
```
Controls: `0`–`9` and `a`–`e` select gesture, `n` selects `none` (non-sign/resting hand), `r` toggle recording, `s` summary, `q` quit.

### 4. Train & Evaluate Classifier
```powershell
.\venv\Scripts\python.exe src\train_classifier.py
```
Uses a chronological 80/20 split with left/right mirror augmentation, writes `docs/training_report.txt` and `docs/confusion_matrix.png`, and saves the final model with dual-hand OOD bounds to `data/models/gesture_classifier.pkl`.

### 5. Run Live Inference

#### Option A: Emoji Web Dashboard (Recommended)
```powershell
.\venv\Scripts\python.exe src\web\app.py
```
Open **[http://127.0.0.1:5000](http://127.0.0.1:5000)** in your browser.

#### Option B: Desktop OpenCV Window
```powershell
.\venv\Scripts\python.exe src\inference.py
```
Keys: `s` speak immediately, `c` clear buffer, `q` quit.

### 6. Run Automated Test Suite
```powershell
.\venv\Scripts\python.exe -m unittest tests\test_all.py -v
```
