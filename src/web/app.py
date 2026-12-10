"""
app.py — Modern Web Dashboard & Live Inference Server for Gesture Genix.

Features:
- Live MJPEG video stream with real-time MediaPipe hand skeleton overlay.
- Real-time gesture prediction card with emoji & confidence meter.
- Motion, OOD, confidence-margin, consensus-vote, and hold-frame gates.
- Live accumulating sentence transcript buffer.
- Automatic hand-pause speech synthesis + manual speak control.
- SQLite history logging and session review.
- Dynamic vocabulary reference.
"""

import sys
import os
import time
import threading
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import cv2
import joblib
import numpy as np
from flask import Flask, render_template, Response, jsonify

import config
from landmark_utils import (
    get_hand_results,
    draw_landmarks,
    get_raw_coords,
    features_from_result,
)
from nlp_layer import SentenceBuffer
from recognizer import GestureRecognizer, PredictionBuffer  # noqa: F401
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


# ── Global Inference State ────────────────────────────────────────────────────
class LiveState:
    def __init__(self):
        self.lock = threading.Lock()
        self.recognizer = GestureRecognizer()
        self.sentence_buf = SentenceBuffer(max_tokens=20)
        self.current_gesture = None
        self.current_confidence = 0.0
        self.status = "none"
        self.last_spoken = ""
        self.fps = 0.0
        self.hand_present = False
        self.hand_absent_since = None
        self.load_model()

    def load_model(self):
        if config.MODEL_PATH.exists():
            try:
                bundle = joblib.load(config.MODEL_PATH)
                self.recognizer.load_bundle(bundle)
                print(
                    f"[INFO] Web server loaded classifier "
                    f"({len(self.recognizer.le.classes_)} classes)."
                )
            except Exception as e:
                print(f"[WARN] Could not load model: {e}")


state = LiveState()


def _flush_and_log() -> str:
    """Flush the sentence, log it with the real average confidence, and speak it.
    Call this only while holding state.lock."""
    raw_tokens = state.sentence_buf.get_current_raw_tokens()
    sentence = state.sentence_buf.flush(polish=True)
    state.recognizer.reset()
    state.last_spoken = sentence
    db_logger.log_sentence(
        sentence,
        tokens=raw_tokens,
        avg_confidence=state.sentence_buf.last_avg_confidence,
    )
    _speak_async(sentence)
    return sentence


def generate_frames():
    """Video streaming generator function."""
    cap = cv2.VideoCapture(0)
    has_camera = cap.isOpened()
    if has_camera:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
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
        raw_coords = None
        hand_detected = False

        if results.hand_landmarks:
            hand_detected = True
            with state.lock:
                state.hand_absent_since = None
            for hand_lm in results.hand_landmarks:
                draw_landmarks(frame, hand_lm)
            raw_coords = get_raw_coords(results.hand_landmarks[0])
            features = features_from_result(results)

        with state.lock:
            state.fps = fps
            state.hand_present = hand_detected

            rec = state.recognizer.process(features, raw_coords)
            state.status = rec.status
            if rec.gesture is not None:
                state.current_gesture = rec.gesture
                state.current_confidence = rec.confidence
                state.sentence_buf.update(rec.gesture, rec.confidence)
            else:
                state.current_gesture = None
                state.current_confidence = 0.0
                state.sentence_buf.reset_hold()

            # Hand pause auto-speak trigger
            if not hand_detected:
                if state.hand_absent_since is None:
                    state.hand_absent_since = now
                elif (now - state.hand_absent_since) >= config.PAUSE_TRIGGER_SECONDS:
                    if not state.sentence_buf.is_empty():
                        sentence = _flush_and_log()
                        state.hand_absent_since = None
                        print(f'[WEB SPEAK] "{sentence}"')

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
            "status": state.status,
            "buffer": state.sentence_buf.peek(polish=False),
            "last_spoken": state.last_spoken,
            "hand_present": state.hand_present,
            "fps": round(state.fps, 1),
        })


@app.route("/api/speak", methods=["POST"])
def api_speak():
    with state.lock:
        if not state.sentence_buf.is_empty():
            sentence = _flush_and_log()
            return jsonify({"status": "spoken", "sentence": sentence})
    return jsonify({"status": "empty", "sentence": ""})


@app.route("/api/clear", methods=["POST"])
def api_clear():
    with state.lock:
        state.sentence_buf.flush()
        state.recognizer.reset()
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
