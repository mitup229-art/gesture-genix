"""
generate_synthetic_data.py — Baseline synthetic landmark dataset generator.

Generates realistic 42-feature landmark samples with geometric noise,
rotational jitter, scale variation, and left/right hand mirror augmentation
for all 15 configured gestures plus an explicit `none` (no-sign/neutral) class.
"""

import csv
import math
import numpy as np
import config


def get_base_landmarks() -> np.ndarray:
    """Return a template hand skeleton (21, 2) with wrist at (0, 0)."""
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


def curl_finger(pts: np.ndarray, base_idx: int, tip_idx: int, curl_factor: float = 1.0) -> None:
    """Curl a finger (PIP, DIP, TIP) towards the palm."""
    mcp = pts[base_idx]
    for i in range(base_idx + 1, tip_idx + 1):
        step = (i - base_idx) / 3.0
        pts[i] = mcp + np.array([0.02 * step, 0.12 * step * curl_factor], dtype=np.float32)


def curl_thumb(pts: np.ndarray, direction: str = "in") -> None:
    """Curl or tuck thumb against the palm."""
    if direction == "in":
        pts[2] = [-0.10, -0.25]
        pts[3] = [-0.05, -0.32]
        pts[4] = [0.02, -0.35]
    elif direction == "down":
        pts[2] = [-0.15, -0.10]
        pts[3] = [-0.18, 0.15]
        pts[4] = [-0.20, 0.35]


def rotate_points(pts: np.ndarray, degrees: float) -> np.ndarray:
    """Rotate 2D points around the origin by `degrees`."""
    angle = math.radians(degrees)
    c, s = math.cos(angle), math.sin(angle)
    rot_mat = np.array([[c, -s], [s, c]], dtype=np.float32)
    return pts @ rot_mat


def create_gesture_template(label: str) -> np.ndarray:
    """Create a distinct 21x2 landmark template for a specific gesture label."""
    pts = get_base_landmarks()

    if label == "hello":
        pts[7:9, 0] -= 0.06
        pts[15:17, 0] += 0.04
        pts[19:21, 0] += 0.08
        pts[4] = [-0.40, -0.55]

    elif label == "stop":
        pts[5:9, 0] += 0.05
        pts[13:17, 0] -= 0.05
        pts[17:21, 0] -= 0.10
        pts[3:5, 0] += 0.08

    elif label == "yes":
        curl_thumb(pts, "in")
        curl_finger(pts, 5, 8, 1.0)
        curl_finger(pts, 9, 12, 1.0)
        curl_finger(pts, 13, 16, 1.0)
        curl_finger(pts, 17, 20, 1.0)

    elif label == "no":
        # Only index finger up
        curl_thumb(pts, "in")
        curl_finger(pts, 9, 12, 1.0)
        curl_finger(pts, 13, 16, 1.0)
        curl_finger(pts, 17, 20, 1.0)

    elif label == "please":
        pts[5:9, 0] += 0.04
        pts[13:17, 0] -= 0.04
        pts[17:21, 0] -= 0.08
        curl_thumb(pts, "in")
        pts = rotate_points(pts, 40.0)

    elif label == "thank_you":
        # All fingertips pinched/touching upward
        pts[4] = [-0.04, -0.78]
        pts[8] = [-0.02, -0.80]
        pts[12] = [0.0, -0.80]
        pts[16] = [0.02, -0.79]
        pts[20] = [0.04, -0.76]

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

    elif label == "ok":
        # Thumb and index tips touching in a circle; middle, ring, pinky upright
        pts[3] = [-0.22, -0.55]
        pts[4] = [-0.18, -0.66]
        pts[7] = [-0.19, -0.69]
        pts[8] = [-0.18, -0.66]

    elif label == "call_me":
        # Thumb and pinky out, index/middle/ring curled
        pts[3] = [-0.36, -0.35]
        pts[4] = [-0.48, -0.45]
        curl_finger(pts, 5, 8, 1.0)
        curl_finger(pts, 9, 12, 1.0)
        curl_finger(pts, 13, 16, 1.0)
        pts[19] = [0.40, -0.58]
        pts[20] = [0.50, -0.65]

    elif label == "cool":
        # Index and pinky up, thumb tucked, middle and ring curled
        curl_thumb(pts, "in")
        curl_finger(pts, 9, 12, 1.0)
        curl_finger(pts, 13, 16, 1.0)

    elif label == "go":
        # Index pointing sideways (~90 degrees)
        curl_thumb(pts, "in")
        curl_finger(pts, 9, 12, 1.0)
        curl_finger(pts, 13, 16, 1.0)
        curl_finger(pts, 17, 20, 1.0)
        pts = rotate_points(pts, 85.0)

    elif label == "good_luck":
        # Index and middle crossed
        curl_thumb(pts, "in")
        pts[7] = [-0.05, -0.80]
        pts[8] = [0.02, -0.92]
        pts[11] = [-0.08, -0.86]
        pts[12] = [-0.12, -0.96]
        curl_finger(pts, 13, 16, 1.0)
        curl_finger(pts, 17, 20, 1.0)

    return pts


def create_none_sample(rng: np.random.Generator) -> np.ndarray:
    """Create a random resting / neutral / non-sign hand pose."""
    pts = get_base_landmarks()
    mode = int(rng.integers(0, 3))

    if mode == 0:
        for base, tip in ((5, 8), (9, 12), (13, 16), (17, 20)):
            curl_finger(pts, base, tip, float(rng.uniform(0.35, 0.70)))
        pts[3:5, 0] += rng.uniform(0.05, 0.15)
        pts[3:5, 1] += rng.uniform(0.05, 0.20)
    elif mode == 1:
        curls = rng.uniform(0.2, 1.0, size=4)
        for (base, tip), c in zip(((5, 8), (9, 12), (13, 16), (17, 20)), curls):
            if c > 0.5:
                curl_finger(pts, base, tip, float(rng.uniform(0.4, 0.9)))
        if rng.random() < 0.5:
            curl_thumb(pts, "in")
    else:
        pts[:, 1] *= rng.uniform(0.25, 0.6)
        for base, tip in ((5, 8), (9, 12), (13, 16), (17, 20)):
            if rng.random() < 0.7:
                curl_finger(pts, base, tip, float(rng.uniform(0.25, 0.65)))
        pts = rotate_points(pts, float(rng.uniform(-120, 120)))

    pts += rng.normal(0, 0.03, size=pts.shape).astype(np.float32)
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


def generate_samples(num_per_gesture: int = 250, num_none_samples: int = 400) -> None:
    """Generate normalized landmark CSV for all configured gestures + `none` class."""
    rows = []
    coord_cols = [f"{axis}{i}" for i in range(config.NUM_LANDMARKS) for axis in ("x", "y")]
    header = ["label"] + coord_cols

    rng = np.random.default_rng(42)

    for _gesture_id, label in config.GESTURE_LABELS.items():
        base_pts = create_gesture_template(label)

        for i in range(num_per_gesture):
            sample = base_pts.copy()
            if i % 2 == 1:
                sample[:, 0] *= -1.0
            sample += rng.normal(0, 0.015, size=sample.shape).astype(np.float32)
            sample = rotate_points(sample, float(rng.uniform(-12.0, 12.0)))
            sample *= float(rng.uniform(0.85, 1.15))
            features = normalize_landmarks(sample)
            rows.append([label] + features.tolist())

    for i in range(num_none_samples):
        sample = create_none_sample(rng)
        if i % 2 == 1:
            sample[:, 0] *= -1.0
        features = normalize_landmarks(sample)
        rows.append([config.NONE_LABEL] + features.tolist())

    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    with open(config.LANDMARKS_CSV, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)

    print(
        f"[SUCCESS] Generated {len(rows)} samples across "
        f"{len(config.GESTURE_LABELS)} gestures + '{config.NONE_LABEL}' class."
    )
    print(f"          Saved to: {config.LANDMARKS_CSV}")


if __name__ == "__main__":
    generate_samples()
