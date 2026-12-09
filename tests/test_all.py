"""
test_all.py — Comprehensive unit tests for Gesture Genix MCA Capstone.
"""

import sys
import unittest
from pathlib import Path
import numpy as np

# Add src to path
SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import config
import landmark_utils
from nlp_layer import SentenceBuffer, polish_sentence, token_to_word
from recognizer import GestureRecognizer, PredictionBuffer
import db_logger


class TestLandmarkUtils(unittest.TestCase):
    def test_empty_frame_returns_none(self):
        blank = np.zeros((480, 640, 3), dtype=np.uint8)
        feats = landmark_utils.extract_landmarks(blank)
        self.assertIsNone(feats)

    def test_feature_dimensions(self):
        self.assertEqual(config.NUM_LANDMARKS, 21)
        self.assertEqual(config.NUM_FEATURES, 42)


class TestNLPLayer(unittest.TestCase):
    def test_token_to_word(self):
        self.assertEqual(token_to_word("thank_you"), "thank you")
        self.assertEqual(token_to_word("i_love_you"), "I love you")
        self.assertEqual(token_to_word("thumbs_up"), "good")

    def test_sentence_deduplication(self):
        buf = SentenceBuffer(max_tokens=10)
        added1 = buf.push("hello")
        added2 = buf.push("hello")  # duplicate
        added3 = buf.push("thank_you")

        self.assertTrue(added1)
        self.assertFalse(added2)
        self.assertTrue(added3)
        self.assertEqual(len(buf), 2)

    def test_polish_sentence(self):
        res1 = polish_sentence(["hello", "thank you"])
        self.assertTrue(res1.startswith("Hello, thank you"))

        res2 = polish_sentence(["stop"])
        self.assertEqual(res2, "Stop!")

        res3 = polish_sentence(["yes"])
        self.assertEqual(res3, "Yes!")


class TestRecognizer(unittest.TestCase):
    def _mock_bundle(self, classes, probs, scaled_vec=None):
        class _Scaler:
            def transform(self, X):
                return np.array(X) if scaled_vec is None else np.array([scaled_vec])

        class _Pipe:
            def __init__(self):
                self.named_steps = {"scaler": _Scaler()}

            def predict_proba(self, _X):
                return np.array([probs], dtype=np.float32)

        class _LE:
            def __init__(self):
                self.classes_ = np.array(classes)

        return {
            "pipeline": _Pipe(),
            "label_encoder": _LE(),
            "centroids": {"hello": np.zeros(42, dtype=np.float32)},
            "radii": {"hello": 1.0},
        }

    def test_consensus_requires_min_frames(self):
        pb = PredictionBuffer(size=10, min_frames=4, min_ratio=0.75)
        for _ in range(3):
            pb.push("hello")
        self.assertIsNone(pb.majority())
        pb.push("hello")
        self.assertEqual(pb.majority(), "hello")

    def test_motion_gate_rejects_moving_hand(self):
        bundle = self._mock_bundle(["hello", "none"], [0.98, 0.02])
        rec = GestureRecognizer(bundle)
        feat = np.zeros(42, dtype=np.float32)
        c1 = np.zeros((21, 2), dtype=np.float32)
        c2 = np.ones((21, 2), dtype=np.float32) * 0.25  # big movement

        rec.process(feat, c1)
        res = rec.process(feat, c2)
        self.assertIsNone(res.gesture)
        self.assertEqual(res.status, "moving")

    def test_none_class_and_ood_rejected(self):
        # 1. Explicit 'none' class is rejected
        bundle_none = self._mock_bundle(["hello", "none"], [0.05, 0.95])
        rec = GestureRecognizer(bundle_none)
        feat = np.zeros(42, dtype=np.float32)
        res_none = rec.process(feat, np.zeros((21, 2), dtype=np.float32))
        self.assertIsNone(res_none.gesture)
        self.assertEqual(res_none.status, "none")

        # 2. Out-of-distribution vector far from centroid is rejected
        bundle_ood = self._mock_bundle(
            ["hello", "stop"],
            [0.95, 0.05],
            scaled_vec=np.ones(42, dtype=np.float32) * 10.0,
        )
        rec_ood = GestureRecognizer(bundle_ood)
        res_ood = rec_ood.process(feat, np.zeros((21, 2), dtype=np.float32))
        self.assertIsNone(res_ood.gesture)
        self.assertEqual(res_ood.status, "uncertain")


class TestDBLogger(unittest.TestCase):
    def test_log_and_retrieve(self):
        db_logger.init_db()
        test_msg = "Automated Test Sentence"
        row_id = db_logger.log_sentence(test_msg, tokens=["test1", "test2"], avg_confidence=0.98)
        self.assertGreater(row_id, 0)

        history = db_logger.get_history(limit=5)
        self.assertTrue(any(item["sentence"] == test_msg for item in history))


class TestModelLoading(unittest.TestCase):
    def test_model_exists_and_predicts(self):
        self.assertTrue(config.MODEL_PATH.exists(), "Model file should exist.")
        import joblib
        bundle = joblib.load(config.MODEL_PATH)
        self.assertIn("pipeline", bundle)
        self.assertIn("label_encoder", bundle)
        le = bundle["label_encoder"]
        self.assertGreaterEqual(len(le.classes_), 1)

        # Test dummy vector inference shape
        dummy_feat = np.zeros(42, dtype=np.float32)
        prob = bundle["pipeline"].predict_proba([dummy_feat])[0]
        self.assertEqual(len(prob), len(le.classes_))


if __name__ == "__main__":
    unittest.main()
