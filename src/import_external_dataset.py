"""
import_external_dataset.py — Downloads or converts external MediaPipe / ASL datasets 
into Gesture Genix format (data/raw_landmarks/landmarks.csv).

Supported sources:
1. Online repository open-source keypoint dataset (Kinivi MediaPipe gestures)
2. Kaggle/local ASL image folder extraction using MediaPipe Tasks API
"""

import sys
import urllib.request
import csv
from pathlib import Path
import numpy as np

# Ensure src/ is in path
SRC_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC_DIR))

from config import LANDMARKS_CSV, RAW_DIR, GESTURE_LABELS

# URL for open MediaPipe gesture keypoint dataset
ONLINE_KEYPOINTS_URL = (
    "https://raw.githubusercontent.com/kinivi/hand-gesture-recognition-mediapipe/"
    "main/model/keypoint_classifier/keypoint.csv"
)

# Kinivi dataset labels:
# 0: Open palm -> hello
# 1: Close fist -> yes
# 2: Pointer finger -> stop
# 3: OK sign -> peace (or custom)
KINIVI_LABEL_MAPPING = {
    0: "hello",
    1: "yes",
    2: "stop",
    3: "peace"
}

def download_online_dataset():
    """
    Downloads open-source 21-point MediaPipe keypoint dataset and 
    formats it to match Gesture Genix landmarks.csv schema.
    """
    print("[INFO] Fetching online MediaPipe landmark dataset...")
    temp_file = RAW_DIR / "temp_keypoint.csv"
    
    try:
        urllib.request.urlretrieve(ONLINE_KEYPOINTS_URL, temp_file)
        print("[INFO] Download complete. Converting to Gesture Genix format...")
    except Exception as e:
        print(f"[ERROR] Failed to download online dataset: {e}")
        return False

    records = []
    # Columns expected by Gesture Genix
    feature_cols = [f"{axis}_{i}" for i in range(21) for axis in ("x", "y")]

    with open(temp_file, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        for row in reader:
            if not row:
                continue
            try:
                class_id = int(row[0])
                if class_id not in KINIVI_LABEL_MAPPING:
                    continue
                label = KINIVI_LABEL_MAPPING[class_id]
                coords = [float(x) for x in row[1:43]]
                if len(coords) == 42:
                    records.append([label] + coords)
            except ValueError:
                continue

    if temp_file.exists():
        temp_file.unlink()

    if not records:
        print("[ERROR] No valid records extracted.")
        return False

    # Write to landmarks.csv
    write_header = not LANDMARKS_CSV.exists() or LANDMARKS_CSV.stat().st_size == 0
    with open(LANDMARKS_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["label"] + feature_cols)
        writer.writerows(records)

    print(f"✅ Successfully created: {LANDMARKS_CSV}")
    print(f"   Total samples imported: {len(records)}")
    
    # Print distribution
    from collections import Counter
    counts = Counter(r[0] for r in records)
    for g, count in counts.items():
        print(f"   - {g:12s}: {count} samples")
    
    return True


def extract_from_kaggle_images(image_root_dir: str):
    """
    Extracts 21 landmarks from a directory of gesture images (e.g., Kaggle ASL Alphabet).
    Folder structure expected:
        image_root_dir/
            hello/
                img1.jpg, img2.jpg...
            thumbs_up/
                img1.jpg...
    """
    import cv2
    from landmark_utils import extract_landmarks

    root = Path(image_root_dir)
    if not root.exists():
        print(f"[ERROR] Directory not found: {image_root_dir}")
        return False

    records = []
    feature_cols = [f"{axis}_{i}" for i in range(21) for axis in ("x", "y")]

    print(f"[INFO] Scanning subdirectories in {root}...")
    for label_dir in root.iterdir():
        if not label_dir.is_dir():
            continue
        label = label_dir.name.lower().replace(" ", "_")
        img_files = list(label_dir.glob("*.jpg")) + list(label_dir.glob("*.png"))
        print(f"   Processing '{label}' ({len(img_files)} images)...")

        for img_path in img_files:
            bgr = cv2.imread(str(img_path))
            if bgr is None:
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            feats = extract_landmarks(rgb)
            if feats is not None:
                records.append([label] + feats.tolist())

    if not records:
        print("[ERROR] No landmarks detected in images.")
        return False

    with open(LANDMARKS_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["label"] + feature_cols)
        writer.writerows(records)

    print(f"✅ Successfully extracted and wrote {len(records)} samples to {LANDMARKS_CSV}")
    return True


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--images":
        if len(sys.argv) < 3:
            print("Usage: python import_external_dataset.py --images <path_to_images_dir>")
            sys.exit(1)
        extract_from_kaggle_images(sys.argv[2])
    else:
        # Default: download pre-extracted MediaPipe dataset
        download_online_dataset()
