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
