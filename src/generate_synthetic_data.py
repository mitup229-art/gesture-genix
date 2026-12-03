"""
generate_synthetic_data.py — Baseline synthetic landmark dataset generator.

Generates realistic 42-feature landmark samples with geometric noise,
rotational jitter, and scale variation for all 10 configured gestures.
This allows the ML classifier to be trained and tested immediately,
while real webcam samples from data_collector.py can be appended or used anytime.
"""

import csv
import math
import numpy as np
import config


# Standard hand template (normalized relative to wrist at 0,0)
# (x, y) coordinates for a standard relaxed open palm
def get_base_landmarks():
    """Return a template hand skeleton (21, 2) with wrist at (0, 0)."""
    # [wrist, thumb 1-4, index 5-8, middle 9-12, ring 13-16, pinky 17-20]
    pts = np.zeros((21, 2), dtype=np.float32)
    pts[0] = [0.0, 0.0]  # wrist

    # Thumb
    pts[1] = [-0.15, -0.15]
    pts[2] = [-0.25, -0.30]
    pts[3] = [-0.30, -0.45]
    pts[4] = [-0.32, -0.58]

    # Index
    pts[5] = [-0.15, -0.45]
    pts[6] = [-0.17, -0.65]
    pts[7] = [-0.18, -0.80]
    pts[8] = [-0.18, -0.95]

    # Middle
    pts[9] = [0.0, -0.48]
    pts[10] = [0.0, -0.70]
    pts[11] = [0.0, -0.88]
    pts[12] = [0.0, -1.02]

    # Ring
    pts[13] = [0.14, -0.45]
    pts[14] = [0.16, -0.65]
    pts[15] = [0.17, -0.80]
    pts[16] = [0.17, -0.93]

    # Pinky
    pts[17] = [0.26, -0.40]
    pts[18] = [0.30, -0.55]
    pts[19] = [0.32, -0.68]
    pts[20] = [0.34, -0.80]

    return pts


def curl_finger(pts, base_idx, tip_idx, curl_factor=1.0):
    """Curl a finger (PIP, DIP, TIP) towards the palm."""
    mcp = pts[base_idx]
    for i in range(base_idx + 1, tip_idx + 1):
        step = (i - base_idx) / 3.0
        pts[i] = mcp + np.array([0.02 * step, 0.12 * step * curl_factor], dtype=np.float32)


def curl_thumb(pts, direction="in"):
    """Curl or tuck thumb against the palm."""
    if direction == "in":
        pts[2] = [-0.10, -0.25]
        pts[3] = [-0.05, -0.32]
        pts[4] = [0.02, -0.35]
    elif direction == "down":
        pts[2] = [-0.15, -0.10]
        pts[3] = [-0.18, 0.15]
        pts[4] = [-0.20, 0.35]


def create_gesture_template(label: str) -> np.ndarray:
    """Create a 21x2 landmark template for a specific gesture label."""
    pts = get_base_landmarks()

    if label == "hello" or label == "stop":
        if label == "stop":
            pts[5:9, 0] += 0.05
            pts[13:17, 0] -= 0.05
            pts[17:21, 0] -= 0.10

    elif label == "yes":
        curl_thumb(pts, "in")
        curl_finger(pts, 5, 8, 1.0)
        curl_finger(pts, 9, 12, 1.0)
        curl_finger(pts, 13, 16, 1.0)
        curl_finger(pts, 17, 20, 1.0)

    elif label == "no":
        pts[4] = [-0.10, -0.50]
        pts[8] = [-0.10, -0.55]
        pts[12] = [-0.08, -0.55]
        curl_finger(pts, 13, 16, 1.0)
        curl_finger(pts, 17, 20, 1.0)

    elif label == "please":
        pts[5:9, 0] += 0.04
        pts[13:17, 0] -= 0.04
        pts[17:21, 0] -= 0.08
        pts[:, 0] -= 0.15

    elif label == "thank_you":
        pts[:, 1] *= 0.8
        pts[5:9, 0] += 0.03
        pts[13:17, 0] -= 0.03
        pts[17:21, 0] -= 0.07

    elif label == "i_love_you":
        curl_finger(pts, 9, 12, 1.0)
        curl_finger(pts, 13, 16, 1.0)
        pts[3] = [-0.35, -0.45]
        pts[4] = [-0.45, -0.55]

    elif label == "peace":
        curl_thumb(pts, "in")
        pts[7:9, 0] -= 0.10
        pts[11:13, 0] += 0.10
        curl_finger(pts, 13, 16, 1.0)
        curl_finger(pts, 17, 20, 1.0)

    elif label == "thumbs_up":
        curl_finger(pts, 5, 8, 1.0)
        curl_finger(pts, 9, 12, 1.0)
        curl_finger(pts, 13, 16, 1.0)
        curl_finger(pts, 17, 20, 1.0)
        pts[1] = [-0.08, -0.20]
        pts[2] = [-0.10, -0.45]
        pts[3] = [-0.10, -0.70]
        pts[4] = [-0.10, -0.95]

    elif label == "thumbs_down":
        curl_finger(pts, 5, 8, 1.0)
        curl_finger(pts, 9, 12, 1.0)
        curl_finger(pts, 13, 16, 1.0)
        curl_finger(pts, 17, 20, 1.0)
        pts[1] = [-0.08, 0.10]
        pts[2] = [-0.10, 0.35]
        pts[3] = [-0.10, 0.60]
        pts[4] = [-0.10, 0.85]

    return pts


def normalize_landmarks(raw: np.ndarray) -> np.ndarray:
    """Apply exact same normalization as landmark_utils.py."""
    pts = raw.copy()
    pts -= pts[0]
    x_min, y_min = pts.min(axis=0)
    x_max, y_max = pts.max(axis=0)
    diag = np.sqrt((x_max - x_min) ** 2 + (y_max - y_min) ** 2)
    if diag > 1e-6:
        pts /= diag
    return pts.flatten()


def generate_samples(num_per_gesture: int = 250):
    """Generate normalized landmark CSV for all configured gestures."""
    rows = []
    coord_cols = [f"{axis}{i}" for i in range(config.NUM_LANDMARKS) for axis in ("x", "y")]
    header = ["label"] + coord_cols

    np.random.seed(42)

    for _gesture_id, label in config.GESTURE_LABELS.items():
        base_pts = create_gesture_template(label)

        for _ in range(num_per_gesture):
            sample = base_pts.copy()

            # 1. Subtle random noise per joint
            noise = np.random.normal(0, 0.015, size=sample.shape)
            sample += noise

            # 2. Random rotation (-15 to +15 degrees)
            angle = np.random.uniform(-math.radians(15), math.radians(15))
            c, s = math.cos(angle), math.sin(angle)
            rot_mat = np.array([[c, -s], [s, c]], dtype=np.float32)
            sample = sample @ rot_mat

            # 3. Random scale jitter (0.85 to 1.15)
            scale = np.random.uniform(0.85, 1.15)
            sample *= scale

            # 4. Normalize
            features = normalize_landmarks(sample)
            rows.append([label] + features.tolist())

    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    with open(config.LANDMARKS_CSV, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)

    print(f"[SUCCESS] Generated {len(rows)} samples across {len(config.GESTURE_LABELS)} gestures.")
    print(f"          Saved to: {config.LANDMARKS_CSV}")


if __name__ == "__main__":
    generate_samples()
