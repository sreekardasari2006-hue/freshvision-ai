"""Unit tests for dataset preparation and splitting."""

import os
import stat
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from prepare_dataset import prepare_dataset


class TestPrepareDataset(unittest.TestCase):
    def test_split_and_skip_corrupted_images(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            raw = tmp / "raw"
            dest = tmp / "dataset"

            for cls_name in ("fresh_apple", "rotten_apple"):
                cls_dir = raw / cls_name
                cls_dir.mkdir(parents=True)
                for idx in range(10):
                    img = Image.new("RGB", (64, 64), color=(100 + idx, 150, 80))
                    img.save(cls_dir / f"sample_{idx}.jpg")
                # Add one corrupted file that should be skipped cleanly
                (cls_dir / "corrupted.jpg").write_bytes(b"invalid_jpeg")

            summary = prepare_dataset(
                source_dir=raw,
                dest_dir=dest,
                val_ratio=0.2,
                test_ratio=0.2,
                clear_existing=True,
            )

            self.assertEqual(summary["fresh_apple"]["train"], 6)
            self.assertEqual(summary["fresh_apple"]["validation"], 2)
            self.assertEqual(summary["fresh_apple"]["test"], 2)
            self.assertTrue((dest / "train" / "rotten_apple").is_dir())

    def test_empty_source_raises_runtime_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            empty_raw = tmp / "empty_raw"
            empty_raw.mkdir()
            with self.assertRaises(RuntimeError):
                prepare_dataset(source_dir=empty_raw, dest_dir=tmp / "dataset")

    def test_clear_existing_handles_readonly_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            raw = tmp / "raw"
            dest = tmp / "dataset"

            for cls_name in ("fresh_apple", "rotten_apple"):
                cls_dir = raw / cls_name
                cls_dir.mkdir(parents=True)
                for idx in range(5):
                    img = Image.new("RGB", (48, 48), color=(90 + idx, 160, 70))
                    img.save(cls_dir / f"sample_{idx}.jpg")

            stale_dir = dest / "train" / "stale_class"
            stale_dir.mkdir(parents=True)
            stale_file = stale_dir / "old.txt"
            stale_file.write_text("old", encoding="utf-8")
            os.chmod(stale_file, stat.S_IREAD)
            os.chmod(stale_dir, stat.S_IREAD)

            summary = prepare_dataset(
                source_dir=raw,
                dest_dir=dest,
                val_ratio=0.2,
                test_ratio=0.2,
                clear_existing=True,
            )
            self.assertFalse(stale_dir.exists())
            self.assertIn("fresh_apple", summary)


if __name__ == "__main__":
    unittest.main()
