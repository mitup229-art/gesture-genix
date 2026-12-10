"""
recognizer.py — Shared gesture prediction & anti-false-positive stabilization.

Provides `PredictionBuffer` and `GestureRecognizer`, used by both the desktop
OpenCV loop (`inference.py`) and the Flask Web Dashboard (`web/app.py`).

Anti-false-positive layers:
1. Motion gate      — ignores frames while the hand is moving rapidly.
2. None-class gate  — drops predictions classified as `config.NONE_LABEL`.
3. Confidence gate  — requires top probability >= `CONFIDENCE_THRESHOLD`.
4. Margin gate      — requires (top1 - top2) >= `CONFIDENCE_MARGIN`.
5. OOD distance gate— rejects feature vectors far outside both original and
                      mirrored class clusters in scaled feature space.
6. Consensus vote   — requires >= `MIN_STABLE_FRAMES` & >= `MIN_CONSENSUS_RATIO`.
"""

from collections import Counter, deque
from dataclasses import dataclass
import numpy as np

import config


@dataclass
class RecognitionResult:
    """Outcome of processing a single frame's hand landmarks."""
    gesture: str | None
    confidence: float
    status: str   # "recognized" | "moving" | "uncertain" | "none" | "stabilizing"


class PredictionBuffer:
    """Smooths predictions with a consensus majority-vote over a sliding window."""

    def __init__(
        self,
        size: int = config.PREDICTION_BUFFER_SIZE,
        min_frames: int = config.MIN_STABLE_FRAMES,
        min_ratio: float = config.MIN_CONSENSUS_RATIO,
    ) -> None:
        self._buf: deque[str] = deque(maxlen=size)
        self._min_frames = min_frames
        self._min_ratio = min_ratio

    def push(self, label: str) -> None:
        self._buf.append(label)

    def majority(self) -> str | None:
        """Return winning label only if enough frames agree; otherwise None."""
        n = len(self._buf)
        if n < self._min_frames:
            return None
        label, count = Counter(self._buf).most_common(1)[0]
        if (count / n) < self._min_ratio:
            return None
        return label

    def clear(self) -> None:
        self._buf.clear()


class GestureRecognizer:
    """Stateful classifier wrapper with motion, OOD, confidence, and consensus gates."""

    def __init__(self, bundle: dict | None = None) -> None:
        self.pipeline = None
        self.le = None
        # Each entry may be a single centroid/radius OR a list of (centroid, radius)
        # sub-clusters (e.g. original-hand cluster + mirrored-hand cluster).
        self.centroids: dict = {}
        self.radii: dict = {}
        self.pred_buf = PredictionBuffer()
        self._prev_coords: np.ndarray | None = None
        self._miss_streak: int = 0
        if bundle is not None:
            self.load_bundle(bundle)

    def load_bundle(self, bundle: dict) -> None:
        self.pipeline = bundle["pipeline"]
        self.le = bundle["label_encoder"]
        self.centroids = bundle.get("centroids", {})
        self.radii = bundle.get("radii", {})
        self.reset()

    def reset(self) -> None:
        """Clear temporal buffers (call when hand leaves frame or sentence flushes)."""
        self.pred_buf.clear()
        self._prev_coords = None
        self._miss_streak = 0

    def _register_miss(self) -> None:
        """Only clear consensus buffer after multiple consecutive misses."""
        self._miss_streak += 1
        if self._miss_streak >= 3:
            self.pred_buf.clear()

    def _check_motion(self, raw_coords: np.ndarray | None) -> float:
        """Return mean per-landmark displacement from previous frame."""
        if raw_coords is None:
            self._prev_coords = None
            return 0.0
        if self._prev_coords is None or self._prev_coords.shape != raw_coords.shape:
            self._prev_coords = raw_coords.copy()
            return 0.0
        motion = float(np.mean(np.linalg.norm(raw_coords - self._prev_coords, axis=1)))
        self._prev_coords = raw_coords.copy()
        return motion

    def _is_within_class_radius(self, features: np.ndarray, label: str) -> bool:
        """Reject out-of-distribution hands far outside original & mirrored clusters."""
        if config.OOD_RADIUS_MULTIPLIER <= 0:
            return True
        if label not in self.centroids or label not in self.radii:
            return True
        scaler = self.pipeline.named_steps.get("scaler")
        if scaler is None:
            return True
        scaled = scaler.transform([features])[0]

        cls_centroids = self.centroids[label]
        cls_radii = self.radii[label]
        if not isinstance(cls_centroids, (list, tuple)):
            cls_centroids = [cls_centroids]
            cls_radii = [cls_radii]

        for centroid, radius in zip(cls_centroids, cls_radii):
            dist = float(np.linalg.norm(scaled - centroid))
            if dist <= float(radius) * config.OOD_RADIUS_MULTIPLIER:
                return True
        return False

    def process(
        self,
        features: np.ndarray | None,
        raw_coords: np.ndarray | None = None,
    ) -> RecognitionResult:
        """
        Evaluate one frame's normalized (42,) feature vector and raw (21, 2) coords.
        Returns a `RecognitionResult` with `gesture=None` unless all gates pass.
        """
        if features is None or self.pipeline is None or self.le is None:
            self.reset()
            return RecognitionResult(None, 0.0, "none")

        # 1. Motion / transition gate
        motion = self._check_motion(raw_coords)
        if motion > config.MAX_LANDMARK_MOTION:
            self._register_miss()
            return RecognitionResult(None, 0.0, "moving")

        # 2. Classifier probabilities
        proba = self.pipeline.predict_proba([features])[0]
        sorted_idx = np.argsort(proba)[::-1]
        top_idx = int(sorted_idx[0])
        top_conf = float(proba[top_idx])
        second_conf = float(proba[int(sorted_idx[1])]) if len(sorted_idx) > 1 else 0.0
        label = str(self.le.classes_[top_idx])

        # 3. Explicit "none" (resting/neutral hand) rejection
        if label == config.NONE_LABEL:
            self._register_miss()
            return RecognitionResult(None, 0.0, "none")

        # 4. Confidence & margin gates
        if top_conf < config.CONFIDENCE_THRESHOLD or (top_conf - second_conf) < config.CONFIDENCE_MARGIN:
            self._register_miss()
            return RecognitionResult(None, 0.0, "uncertain")

        # 5. Out-of-distribution centroid distance gate
        if not self._is_within_class_radius(features, label):
            self._register_miss()
            return RecognitionResult(None, 0.0, "uncertain")

        # 6. Consensus majority vote across consecutive calm frames
        self._miss_streak = 0
        self.pred_buf.push(label)
        stable = self.pred_buf.majority()
        if stable is None:
            return RecognitionResult(None, top_conf, "stabilizing")

        return RecognitionResult(stable, top_conf, "recognized")
