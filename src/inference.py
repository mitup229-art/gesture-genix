"""
inference.py — Phase 4-5: Live gesture recognition + sentence + TTS.

Run:
    python inference.py

What happens
────────────
1. Loads the trained model from  data/models/gesture_classifier.pkl
2. Opens the webcam and runs MediaPipe hand tracking on every frame.
3. Extracts normalised landmarks  →  GestureRecognizer (motion, confidence,
   margin, OOD, and consensus-vote gates)  →  stable prediction.
4. Pushes confident predictions into a SentenceBuffer (NLP layer).
5. When the hand leaves the frame for PAUSE_TRIGGER_SECONDS:
       • the buffered sentence is displayed on screen
       • spoken aloud via pyttsx3 (text-to-speech)
       • logged to SQLite & buffer is cleared ready for the next sentence

Keys
────
  q     Quit
  c     Manually clear the sentence buffer (without speaking)
  s     Immediately speak + flush the current buffer
"""

import sys
import time

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass
import threading

import cv2
import joblib

import config
from landmark_utils import (
    get_hand_results,
    draw_landmarks,
    get_raw_coords,
    normalize_hand_landmarks,
)
from nlp_layer import SentenceBuffer
from recognizer import GestureRecognizer, PredictionBuffer  # noqa: F401
import db_logger

# ── TTS (non-blocking) ─────────────────────────────────────────────────────────
try:
    import pyttsx3
    _tts_engine = pyttsx3.init()
    _tts_engine.setProperty("rate", 160)   # words per minute
    TTS_AVAILABLE = True
except Exception as e:
    print(f"[WARN] TTS unavailable ({e}). Audio output disabled.")
    TTS_AVAILABLE = False


def _speak_async(text: str) -> None:
    """Run TTS in a background thread so the video loop never blocks."""
    if not TTS_AVAILABLE or not text:
        return

    def _run():
        eng = pyttsx3.init()
        eng.setProperty("rate", 160)
        eng.say(text)
        eng.runAndWait()

    threading.Thread(target=_run, daemon=True).start()


# ── Model loading ──────────────────────────────────────────────────────────────

def _load_model() -> dict:
    if not config.MODEL_PATH.exists():
        print(f"[ERROR] Model not found: {config.MODEL_PATH}")
        print("        Run  train_classifier.py  first.")
        sys.exit(1)
    bundle = joblib.load(config.MODEL_PATH)
    le = bundle["label_encoder"]
    print(f"[INFO] Model loaded — {len(le.classes_)} classes: {le.classes_.tolist()}")
    return bundle


# ── HUD drawing ────────────────────────────────────────────────────────────────

def _draw_hud(frame, prediction, confidence, sentence, hand_present, status, last_spoken):
    h, _w = frame.shape[:2]

    if prediction:
        conf_pct = int(confidence * 100)
        cv2.putText(frame, f"{prediction}  ({conf_pct}%)",
                    (10, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.1,
                    config.FONT_COLOR, 2, cv2.LINE_AA)
    elif hand_present:
        msg = "— stabilizing / moving —" if status in ("moving", "stabilizing") else "— no sign detected —"
        cv2.putText(frame, msg,
                    (10, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.75,
                    (0, 200, 255), 1, cv2.LINE_AA)
    else:
        cv2.putText(frame, "— waiting for hand —",
                    (10, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.75,
                    config.FONT_COLOR_DIM, 1, cv2.LINE_AA)

    cv2.putText(frame, f"Buffer: {sentence if sentence else '(empty)'}",
                (10, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                (255, 200, 0), 1, cv2.LINE_AA)

    if last_spoken:
        cv2.putText(frame, f"Spoken: {last_spoken}",
                    (10, 115), cv2.FONT_HERSHEY_SIMPLEX, 0.60,
                    (180, 180, 255), 1, cv2.LINE_AA)

    hint = "q: quit  |  s: speak now  |  c: clear buffer"
    cv2.putText(frame, hint, (10, h - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.50,
                config.FONT_COLOR_DIM, 1, cv2.LINE_AA)


# ── Main loop ──────────────────────────────────────────────────────────────────

def main() -> None:
    bundle = _load_model()
    recognizer = GestureRecognizer(bundle)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Cannot open webcam.")
        sys.exit(1)

    sentence_buf = SentenceBuffer(max_tokens=20)
    sentence_confs: list[float] = []

    hand_absent_since: float | None = None
    last_spoken: str = ""
    last_pred: str | None = None
    last_conf: float = 0.0
    last_status: str = "none"

    def _flush_and_speak() -> str:
        raw_tokens = sentence_buf.get_current_raw_tokens()
        avg_conf = (
            sum(sentence_confs) / len(sentence_confs)
            if sentence_confs else last_conf
        )
        sentence = sentence_buf.flush(polish=True)
        recognizer.reset()
        sentence_confs.clear()
        db_logger.log_sentence(sentence, tokens=raw_tokens, avg_confidence=avg_conf)
        print(f'[SPEAK] "{sentence}" (Logged to DB)')
        _speak_async(sentence)
        return sentence

    print("\n[INFO] Live inference running. Press  q  to quit.\n")

    while True:
        ok, frame = cap.read()
        if not ok:
            continue

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = get_hand_results(frame_rgb)
        features = None
        raw_coords = None
        hand_present = False

        if results.hand_landmarks:
            hand_present = True
            hand_absent_since = None
            for hand_lm in results.hand_landmarks:
                draw_landmarks(frame, hand_lm)
            first_hand = results.hand_landmarks[0]
            raw_coords = get_raw_coords(first_hand)
            features = normalize_hand_landmarks(first_hand)

        # ── Predict with motion, OOD & consensus gates ────────────────────
        rec = recognizer.process(features, raw_coords)
        last_status = rec.status
        if rec.gesture is not None:
            last_pred = rec.gesture
            last_conf = rec.confidence
            if sentence_buf.push(rec.gesture):
                sentence_confs.append(rec.confidence)
        else:
            last_pred = None

        # ── Pause detection → speak ───────────────────────────────────────
        if not hand_present:
            now = time.time()
            if hand_absent_since is None:
                hand_absent_since = now
            elif (now - hand_absent_since) >= config.PAUSE_TRIGGER_SECONDS:
                if not sentence_buf.is_empty():
                    last_spoken = _flush_and_speak()
                    hand_absent_since = None

        # ── Draw HUD ──────────────────────────────────────────────────────
        _draw_hud(
            frame,
            prediction   = last_pred,
            confidence   = last_conf,
            sentence     = sentence_buf.peek(polish=False),
            hand_present = hand_present,
            status       = last_status,
            last_spoken  = last_spoken,
        )

        cv2.imshow(config.WINDOW_TITLE + " — Live Inference", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("c"):
            sentence_buf.flush()
            recognizer.reset()
            sentence_confs.clear()
            print("[INFO] Buffer cleared.")
        elif key == ord("s"):
            if not sentence_buf.is_empty():
                last_spoken = _flush_and_speak()

    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] Inference stopped.")


if __name__ == "__main__":
    main()
