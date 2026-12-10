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
from nlp_layer import HOLD_FRAMES, SentenceBuffer, polish_sentence, token_to_word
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
        self.assertEqual(token_to_word("ok"), "okay")
        self.assertEqual(token_to_word("good_luck"), "good luck")

    def test_sentence_deduplication_and_hold_filter(self):
        buf = SentenceBuffer(max_tokens=10)
        # Hold filter waits HOLD_FRAMES consecutive frames
        for _ in range(HOLD_FRAMES - 1):
            self.assertFalse(buf.update("hello", 0.95))
        self.assertTrue(buf.update("hello", 0.95))
        # Subsequent duplicate is ignored
        self.assertFalse(buf.update("hello", 0.96))

        for _ in range(HOLD_FRAMES - 1):
            self.assertFalse(buf.update("thank_you", 0.91))
        self.assertTrue(buf.update("thank_you", 0.91))

        self.assertEqual(len(buf), 2)
        sentence = buf.flush()
        self.assertEqual(sentence, "Hello, thank you.")
        self.assertAlmostEqual(buf.last_avg_confidence, 0.93, places=2)

    def test_polish_sentence(self):
        self.assertEqual(polish_sentence(["hello", "thank you"]), "Hello, thank you.")
        self.assertEqual(polish_sentence(["stop"]), "Stop!")
        self.assertEqual(polish_sentence(["yes"]), "Yes!")
        self.assertEqual(polish_sentence(["okay", "good luck"]), "Okay, good luck!")


class TestRecognizer(unittest.TestCase):
    def _mock_bundle(self, classes, probs, scaled_vec=None, centroids=None, radii=None):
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
            "centroids": centroids if centroids is not None else {"hello": np.zeros(42, dtype=np.float32)},
            "radii": radii if radii is not None else {"hello": 1.0},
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
        c2 = np.ones((21, 2), dtype=np.float32) * 0.25

        rec.process(feat, c1)
        res = rec.process(feat, c2)
        self.assertIsNone(res.gesture)
        self.assertEqual(res.status, "moving")

    def test_none_class_and_dual_ood_clusters(self):
        bundle_none = self._mock_bundle(["hello", "none"], [0.05, 0.95])
        rec = GestureRecognizer(bundle_none)
        feat = np.zeros(42, dtype=np.float32)
        res_none = rec.process(feat, np.zeros((21, 2), dtype=np.float32))
        self.assertIsNone(res_none.gesture)
        self.assertEqual(res_none.status, "none")

        # Dual centroids: orig at +5, mirrored at -5; sample near -5 should pass
        c_orig = np.ones(42, dtype=np.float32) * 5.0
        c_mirr = np.ones(42, dtype=np.float32) * -5.0
        bundle_dual = self._mock_bundle(
            ["hello", "stop"],
            [0.95, 0.05],
            scaled_vec=np.ones(42, dtype=np.float32) * -4.9,
            centroids={"hello": [c_orig, c_mirr]},
            radii={"hello": [1.0, 1.0]},
        )
        rec_dual = GestureRecognizer(bundle_dual)
        res_mirr = rec_dual.process(feat, np.zeros((21, 2), dtype=np.float32))
        self.assertIn(res_mirr.status, ("stabilizing", "recognized"))

        # Sample at 0.0 (far from both +5 and -5) must be rejected as OOD
        bundle_far = self._mock_bundle(
            ["hello", "stop"],
            [0.95, 0.05],
            scaled_vec=np.zeros(42, dtype=np.float32),
            centroids={"hello": [c_orig, c_mirr]},
            radii={"hello": [1.0, 1.0]},
        )
        rec_far = GestureRecognizer(bundle_far)
        res_far = rec_far.process(feat, np.zeros((21, 2), dtype=np.float32))
        self.assertIsNone(res_far.gesture)
        self.assertEqual(res_far.status, "uncertain")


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

        dummy_feat = np.zeros(42, dtype=np.float32)
        prob = bundle["pipeline"].predict_proba([dummy_feat])[0]
        self.assertEqual(len(prob), len(le.classes_))


if __name__ == "__main__":
    unittest.main()
