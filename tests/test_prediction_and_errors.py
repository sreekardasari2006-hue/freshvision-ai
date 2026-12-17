"""Unit tests for prediction probability analysis and missing-model error handling."""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.prediction import ModelNotFoundError, analyze_probabilities, load_trained_model

SAMPLE_CLASSES = [
    "fresh_apple",
    "rotten_apple",
    "fresh_banana",
    "rotten_banana",
    "fresh_tomato",
    "rotten_tomato",
]


class TestPredictionAndErrors(unittest.TestCase):
    def test_confident_fresh_prediction(self) -> None:
        probs = np.array([0.91, 0.03, 0.02, 0.01, 0.02, 0.01])
        res = analyze_probabilities(probs, SAMPLE_CLASSES)
        self.assertEqual(res.food_category, "Apple")
        self.assertEqual(res.freshness, "FRESH")
        self.assertFalse(res.is_uncertain)
        self.assertEqual(res.inspection_status, "PASSED - FRESH")
        self.assertAlmostEqual(res.confidence_pct, 91.0, places=2)

    def test_confident_rotten_prediction(self) -> None:
        probs = np.array([0.02, 0.02, 0.03, 0.89, 0.02, 0.02])
        res = analyze_probabilities(probs, SAMPLE_CLASSES)
        self.assertEqual(res.food_category, "Banana")
        self.assertEqual(res.freshness, "ROTTEN")
        self.assertFalse(res.is_uncertain)
        self.assertEqual(res.inspection_status, "FLAGGED - ROTTEN")

    def test_low_confidence_triggers_uncertain_warning(self) -> None:
        probs = np.array([0.30, 0.25, 0.15, 0.10, 0.10, 0.10])
        res = analyze_probabilities(probs, SAMPLE_CLASSES)
        self.assertEqual(res.freshness, "UNCERTAIN")
        self.assertTrue(res.is_uncertain)
        self.assertTrue(len(res.warnings) >= 1)

    def test_ambiguous_margin_triggers_warning(self) -> None:
        probs = np.array([0.48, 0.44, 0.02, 0.02, 0.02, 0.02])
        res = analyze_probabilities(probs, SAMPLE_CLASSES)
        self.assertTrue(res.is_uncertain)
        self.assertEqual(res.freshness, "UNCERTAIN")

    def test_missing_model_raises_model_not_found(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            with self.assertRaises(ModelNotFoundError):
                load_trained_model(
                    model_path=tmp / "missing_model.keras",
                    class_names_path=tmp / "missing_classes.json",
                )


if __name__ == "__main__":
    unittest.main()
