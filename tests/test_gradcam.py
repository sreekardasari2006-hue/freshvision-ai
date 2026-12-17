"""Unit tests for Grad-CAM overlay and plain-language region explanation."""

import sys
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.gradcam import apply_jet_colormap, build_overlay_from_heatmap


class TestGradCAM(unittest.TestCase):
    def test_build_overlay_and_explanation(self) -> None:
        original_rgb = np.full((224, 224, 3), 120, dtype=np.uint8)
        heatmap = np.zeros((7, 7), dtype=np.float32)
        heatmap[2:5, 2:5] = 0.95  # Peak focus in center

        colored = apply_jet_colormap(heatmap)
        self.assertEqual(colored.shape, (7, 7, 3))
        self.assertEqual(colored.dtype, np.uint8)

        result = build_overlay_from_heatmap(
            heatmap=heatmap,
            original_rgb=original_rgb,
            layer_name="out_relu",
            food_category="Apple",
            freshness="ROTTEN",
        )
        self.assertEqual(result.overlay_rgb.shape, (224, 224, 3))
        self.assertEqual(result.overlay_rgb.dtype, np.uint8)
        self.assertEqual(result.focus_region, "central surface area")
        self.assertIn("Apple", result.explanation)
        self.assertGreater(result.high_attention_pct, 0.0)


if __name__ == "__main__":
    unittest.main()
