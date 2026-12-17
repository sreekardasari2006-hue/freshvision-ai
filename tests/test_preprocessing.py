"""Unit tests for image validation, preprocessing, and label parsing."""

import io
import sys
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.preprocessing import InvalidImageError, preprocess_for_model
from utils.helpers import parse_class_label


def make_image_bytes(fmt: str = "PNG", size: tuple[int, int] = (160, 160), mode: str = "RGB") -> bytes:
    arr = np.full((size[1], size[0], 3), 140, dtype=np.uint8)
    img = Image.fromarray(arr, mode="RGB")
    if mode != "RGB":
        img = img.convert(mode)
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


class TestPreprocessing(unittest.TestCase):
    def test_valid_png_and_jpg_preprocessing(self) -> None:
        for fmt, name in [("PNG", "apple.png"), ("JPEG", "banana.jpg")]:
            raw = make_image_bytes(fmt=fmt)
            result = preprocess_for_model(raw, filename=name)
            self.assertEqual(result.model_input.shape, (1, 224, 224, 3))
            self.assertEqual(result.model_input.dtype, np.float32)
            self.assertGreaterEqual(float(result.model_input.min()), -1.0)
            self.assertLessEqual(float(result.model_input.max()), 1.0)

    def test_rgba_image_converted_to_rgb(self) -> None:
        raw = make_image_bytes(fmt="PNG", mode="RGBA")
        result = preprocess_for_model(raw, filename="mango.png")
        self.assertEqual(result.original_rgb.shape[2], 3)

    def test_invalid_extension_rejected(self) -> None:
        with self.assertRaises(InvalidImageError):
            preprocess_for_model(b"hello", filename="notes.txt")

    def test_empty_bytes_rejected(self) -> None:
        with self.assertRaises(InvalidImageError):
            preprocess_for_model(b"", filename="empty.jpg")

    def test_corrupted_bytes_rejected(self) -> None:
        with self.assertRaises(InvalidImageError):
            preprocess_for_model(b"not_a_real_image_payload", filename="bad.jpg")

    def test_tiny_image_rejected(self) -> None:
        raw = make_image_bytes(fmt="PNG", size=(16, 16))
        with self.assertRaises(InvalidImageError):
            preprocess_for_model(raw, filename="tiny.png")

    def test_parse_class_label_variants(self) -> None:
        self.assertEqual(parse_class_label("freshapples"), ("Apple", "FRESH"))
        self.assertEqual(parse_class_label("rotten_banana"), ("Banana", "ROTTEN"))
        self.assertEqual(parse_class_label("Fresh Tomato"), ("Tomato", "FRESH"))
        self.assertEqual(parse_class_label("stale_potatoes"), ("Potato", "ROTTEN"))
        self.assertEqual(parse_class_label("fresh_cucumber"), ("Cucumber", "FRESH"))


if __name__ == "__main__":
    unittest.main()
