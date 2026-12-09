"""
data_collector.py — Phase 2: Interactive labeled data collection tool.

Run:
    python data_collector.py

Controls
────────
  0–9   Select the gesture you want to record (maps to GESTURE_LABELS).
  n     Select the 'none' (resting / no-sign) negative class.
  r     Toggle recording ON / OFF for the selected gesture.
  s     Print a per-gesture sample count summary to the terminal.
  q     Quit (data is already saved to disk after every sample).

Output
──────
  Appends rows to  data/raw_landmarks/landmarks.csv
  Columns: label, x0, y0, x1, y1, … x20, y20   (1 + 42 = 43 cols)
"""

import sys
import csv

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass
import cv2
import numpy as np
import pandas as pd

import config
from landmark_utils import get_hand_results, draw_landmarks, normalize_hand_landmarks


# ── Helpers ────────────────────────────────────────────────────────────────────

def _all_label_keys() -> dict[str, str]:
    """Return {'0': 'hello', ..., '9': 'stop', 'n': 'none'}."""
    mapping = {str(k): v for k, v in config.GESTURE_LABELS.items()}
    mapping["n"] = config.NONE_LABEL
    return mapping


def _load_sample_counts() -> dict[str, int]:
    """Return {key_char: sample_count} from the existing CSV (if any)."""
    label_map = _all_label_keys()
    counts = {k: 0 for k in label_map}
    if config.LANDMARKS_CSV.exists():
        df = pd.read_csv(config.LANDMARKS_CSV)
        for label_str, grp in df.groupby("label"):
            for k, v in label_map.items():
                if v == label_str:
                    counts[k] = len(grp)
    return counts


def _append_row(label: str, features: np.ndarray) -> None:
    """Append one sample row to the CSV (create with header if new)."""
    write_header = not config.LANDMARKS_CSV.exists()
    with open(config.LANDMARKS_CSV, "a", newline="") as f:
        writer = csv.writer(f)
        if write_header:
            coord_cols = [f"{axis}{i}" for i in range(config.NUM_LANDMARKS)
                          for axis in ("x", "y")]
            writer.writerow(["label"] + coord_cols)
        writer.writerow([label] + features.tolist())


def _draw_hud(frame, selected_key, selected_label, recording, counts):
    """Overlay the HUD on the frame (mutates frame in-place)."""
    h, w = frame.shape[:2]

    rec_text = "● REC" if recording else "○ READY"
    rec_color = (0, 0, 220) if recording else (160, 160, 160)
    cv2.putText(frame, rec_text, (w - 120, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, rec_color, 2, cv2.LINE_AA)

    cv2.putText(frame, f"Gesture [{selected_key}]: {selected_label}",
                (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.85,
                config.FONT_COLOR, 2, cv2.LINE_AA)

    n = counts[selected_key]
    bar_pct = min(n / config.SAMPLES_PER_GESTURE, 1.0)
    cv2.putText(frame, f"Samples: {n} / {config.SAMPLES_PER_GESTURE}",
                (10, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                config.FONT_COLOR, 1, cv2.LINE_AA)
    bar_x, bar_y, bar_w, bar_h = 10, 88, 260, 12
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h),
                  (60, 60, 60), -1)
    cv2.rectangle(frame, (bar_x, bar_y),
                  (bar_x + int(bar_w * bar_pct), bar_y + bar_h),
                  config.FONT_COLOR, -1)

    hint = "0-9 / n(none): select  |  r: record  |  s: summary  |  q: quit"
    cv2.putText(frame, hint, (10, h - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.50,
                config.FONT_COLOR_DIM, 1, cv2.LINE_AA)


# ── Main ───────────────────────────────────────────────────────────────────────

def main() -> None:
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Cannot open webcam.")
        sys.exit(1)

    label_map = _all_label_keys()
    counts = _load_sample_counts()
    selected_key = "0"
    recording = False

    print("\n[INFO] Data collector ready.")
    print(f"       Target: {config.SAMPLES_PER_GESTURE} samples/gesture")
    print(f"       Output: {config.LANDMARKS_CSV}\n")
    for k, v in label_map.items():
        print(f"  [{k}] {v:20s}  — {counts[k]} samples collected")
    print()

    while True:
        ok, frame = cap.read()
        if not ok:
            continue

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = get_hand_results(frame_rgb)
        features = None

        if results.hand_landmarks:
            for hand_lm in results.hand_landmarks:
                draw_landmarks(frame, hand_lm)
            features = normalize_hand_landmarks(results.hand_landmarks[0])

        selected_label = label_map[selected_key]

        if recording and features is not None:
            _append_row(selected_label, features)
            counts[selected_key] += 1

        _draw_hud(frame, selected_key, selected_label, recording, counts)

        cv2.imshow(config.WINDOW_TITLE + " — Data Collector", frame)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break
        elif key == ord("r"):
            recording = not recording
            state = "STARTED" if recording else "STOPPED"
            print(f"[REC {state}] gesture={selected_label}  "
                  f"samples={counts[selected_key]}")
        elif key == ord("s"):
            print("\n── Sample summary ──────────────────────────────")
            for k, v in label_map.items():
                bar = "█" * (counts[k] // 10)
                print(f"  [{k}] {v:20s}  {counts[k]:4d}  {bar}")
            print()
        elif key == ord("n"):
            selected_key = "n"
            recording = False
            print(f"[SELECT] gesture={label_map[selected_key]}  "
                  f"samples={counts[selected_key]}")
        elif ord("0") <= key <= ord("9"):
            new_key = chr(key)
            if new_key in label_map:
                selected_key = new_key
                recording = False
                print(f"[SELECT] gesture={label_map[selected_key]}  "
                      f"samples={counts[selected_key]}")

    cap.release()
    cv2.destroyAllWindows()
    print("\n[INFO] Data collection finished.")
    print(f"       CSV saved to: {config.LANDMARKS_CSV}")


if __name__ == "__main__":
    main()
