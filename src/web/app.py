"""
app.py — Modern Web Dashboard & Live Inference Server for Gesture Genix.

Features:
- Live MJPEG video stream with real-time MediaPipe hand skeleton overlay.
- Real-time gesture prediction card with confidence meter.
- Live accumulating sentence transcript buffer.
- Automatic hand-pause speech synthesis + manual speak control.
- SQLite history logging and session review.
- Dynamic vocabulary reference.
"""

import sys
import os
import time
import threading
from collections import Counter, deque
from pathlib import Path

# Add src to sys.path
SRC_DIR = Path(__file__).resolve().parent.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import cv2
import joblib
import numpy as np
from flask import Flask, render_template, Response, jsonify

import config
from landmark_utils import get_hand_results, draw_landmarks, extract_landmarks
from nlp_layer import SentenceBuffer
import db_logger

# ── TTS ────────────────────────────────────────────────────────────────────────
try:
    import pyttsx3
    TTS_AVAILABLE = True
except Exception:
    TTS_AVAILABLE = False


def _speak_async(text: str) -> None:
    if not TTS_AVAILABLE or not text:
        return

    def _run():
        try:
            eng = pyttsx3.init()
            eng.setProperty("rate", 160)
            eng.say(text)
            eng.runAndWait()
        except Exception as e:
            print(f"[WARN] TTS speak error: {e}")

    threading.Thread(target=_run, daemon=True).start()


# ── Flask Application ──────────────────────────────────────────────────────────
template_folder = Path(__file__).resolve().parent / "templates"
app = Flask(__name__, template_folder=str(template_folder))


class PredictionBuffer:
    def __init__(self, size: int = config.PREDICTION_BUFFER_SIZE) -> None:
        self._buf: deque[str] = deque(maxlen=size)

    def push(self, label: str) -> None:
        self._buf.append(label)

    def majority(self) -> str | None:
        if not self._buf:
            return None
        return Counter(self._buf).most_common(1)[0][0]

    def clear(self) -> None:
        self._buf.clear()


# ── Global Inference State ────────────────────────────────────────────────────
class LiveState:
    def __init__(self):
        self.lock = threading.Lock()
        self.pipeline = None
        self.le = None
        self.pred_buf = PredictionBuffer()
        self.sentence_buf = SentenceBuffer(max_tokens=20)
        self.sentence_confs: list[float] = []
        self.current_gesture = None
        self.current_confidence = 0.0
        self.last_spoken = ""
        self.fps = 0.0
        self.hand_present = False
        self.hand_absent_since = None
        self.load_model()

    def load_model(self):
        if config.MODEL_PATH.exists():
            try:
                bundle = joblib.load(config.MODEL_PATH)
                self.pipeline = bundle["pipeline"]
                self.le = bundle["label_encoder"]
                print(f"[INFO] Web server loaded classifier ({len(self.le.classes_)} classes).")
            except Exception as e:
                print(f"[WARN] Could not load model: {e}")


state = LiveState()


def generate_frames():
    """Video streaming generator function."""
    cap = cv2.VideoCapture(0)
    has_camera = cap.isOpened()
    prev_time = time.time()

    if not has_camera:
        print("[WARN] Web server: Camera not found. Yielding fallback placeholder frames.")

    while True:
        if has_camera:
            ok, frame = cap.read()
            if not ok:
                time.sleep(0.03)
                continue
        else:
            # Generate simulated frame if camera is missing
            frame = np.zeros((480, 640, 3), dtype=np.uint8)
            cv2.putText(frame, "Webcam Standby / Demo Mode", (50, 240),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (120, 120, 120), 2)
            time.sleep(0.04)

        now = time.time()
        fps = 1.0 / max(now - prev_time, 1e-5)
        prev_time = now

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = get_hand_results(frame_rgb)
        features = None
        hand_detected = False

        if results.hand_landmarks:
            hand_detected = True
            with state.lock:
                state.hand_absent_since = None
            for hand_lm in results.hand_landmarks:
                draw_landmarks(frame, hand_lm)
            features = extract_landmarks(frame_rgb)

        with state.lock:
            state.fps = fps
            state.hand_present = hand_detected

            if features is not None and state.pipeline is not None:
                proba = state.pipeline.predict_proba([features])[0]
                idx = int(np.argmax(proba))
                conf = float(proba[idx])
                label = state.le.classes_[idx]

                if conf >= config.CONFIDENCE_THRESHOLD:
                    state.pred_buf.push(label)
                    stable = state.pred_buf.majority()
                    if stable:
                        state.current_gesture = stable
                        state.current_confidence = conf
                        if state.sentence_buf.push(stable):
                            state.sentence_confs.append(conf)
                else:
                    state.current_gesture = None
                    state.current_confidence = 0.0
            else:
                state.current_gesture = None
                state.current_confidence = 0.0

            # Hand pause auto-speak trigger
            if not hand_detected:
                if state.hand_absent_since is None:
                    state.hand_absent_since = now
                elif (now - state.hand_absent_since) >= config.PAUSE_TRIGGER_SECONDS:
                    if not state.sentence_buf.is_empty():
                        raw_tokens = state.sentence_buf.get_current_raw_tokens()
                        avg_conf = (
                            sum(state.sentence_confs) / len(state.sentence_confs)
                            if state.sentence_confs else 0.0
                        )
                        sentence = state.sentence_buf.flush(polish=True)
                        state.pred_buf.clear()
                        state.sentence_confs.clear()
                        state.last_spoken = sentence
                        state.hand_absent_since = None
                        db_logger.log_sentence(sentence, tokens=raw_tokens, avg_confidence=avg_conf)
                        print(f'[WEB SPEAK] "{sentence}"')
                        _speak_async(sentence)

        # Encode to JPEG for MJPEG stream
        ok, buffer = cv2.imencode('.jpg', frame)
        if not ok:
            continue
        frame_bytes = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

    if has_camera:
        cap.release()


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/video_feed")
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route("/api/status")
def api_status():
    with state.lock:
        return jsonify({
            "current_gesture": state.current_gesture,
            "confidence": round(state.current_confidence, 2),
            "buffer": state.sentence_buf.peek(polish=False),
            "last_spoken": state.last_spoken,
            "hand_present": state.hand_present,
            "fps": round(state.fps, 1),
        })


@app.route("/api/speak", methods=["POST"])
def api_speak():
    with state.lock:
        if not state.sentence_buf.is_empty():
            raw_tokens = state.sentence_buf.get_current_raw_tokens()
            avg_conf = (
                sum(state.sentence_confs) / len(state.sentence_confs)
                if state.sentence_confs else (state.current_confidence or 0.95)
            )
            sentence = state.sentence_buf.flush(polish=True)
            state.pred_buf.clear()
            state.sentence_confs.clear()
            state.last_spoken = sentence
            db_logger.log_sentence(sentence, tokens=raw_tokens, avg_confidence=avg_conf)
            _speak_async(sentence)
            return jsonify({"status": "spoken", "sentence": sentence})
    return jsonify({"status": "empty", "sentence": ""})


@app.route("/api/clear", methods=["POST"])
def api_clear():
    with state.lock:
        state.sentence_buf.flush()
        state.pred_buf.clear()
        state.sentence_confs.clear()
    return jsonify({"status": "cleared"})


@app.route("/api/history")
def api_history():
    history = db_logger.get_history(limit=25)
    return jsonify(history)


@app.route("/api/vocabulary")
def api_vocabulary():
    return jsonify(config.GESTURE_LABELS)


def main():
    db_logger.init_db()
    port = int(os.environ.get("PORT", 5000))
    print("\n=======================================================")
    print("  Gesture Genix — Web Dashboard & Live Inference")
    print(f"  Access in your browser at: http://127.0.0.1:{port}")
    print("=======================================================\n")
    app.run(host="127.0.0.1", port=port, debug=False, threaded=True)


if __name__ == "__main__":
    main()
