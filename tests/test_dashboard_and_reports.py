"""Unit tests for dashboard logging/analytics and PDF/CSV report generation."""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.dashboard import (
    clear_inspection_history,
    compute_dashboard_metrics,
    load_inspection_history,
    record_inspection,
)
from modules.report_generator import generate_csv_report_bytes, generate_pdf_report_bytes


class TestDashboardAndReports(unittest.TestCase):
    def test_dashboard_logging_and_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            log_path = Path(tmpdir) / "inspection_history.csv"
            empty_df = load_inspection_history(log_path)
            self.assertTrue(empty_df.empty)

            record_inspection(
                inspection_id="FV-TEST-001",
                image_name="apple1.jpg",
                food_category="Apple",
                freshness="FRESH",
                confidence_pct=94.5,
                inspection_status="PASSED - FRESH",
                focus_region="central surface area",
                log_path=log_path,
            )
            df = record_inspection(
                inspection_id="FV-TEST-002",
                image_name="tomato1.jpg",
                food_category="Tomato",
                freshness="ROTTEN",
                confidence_pct=88.2,
                inspection_status="FLAGGED - ROTTEN",
                focus_region="upper-left region",
                log_path=log_path,
            )

            metrics = compute_dashboard_metrics(df)
            self.assertEqual(metrics["total_inspected"], 2)
            self.assertEqual(metrics["fresh_count"], 1)
            self.assertEqual(metrics["rotten_count"], 1)
            self.assertAlmostEqual(metrics["freshness_pct"], 50.0, places=2)

            clear_inspection_history(log_path)
            self.assertFalse(log_path.exists())

    def test_csv_and_pdf_report_generation(self) -> None:
        records = [
            {
                "inspection_id": "FV-TEST-003",
                "timestamp": "2026-12-16 10:30:00",
                "food_category": "Mango",
                "freshness": "FRESH",
                "confidence_pct": 92.15,
                "inspection_status": "PASSED - FRESH",
            }
        ]
        csv_bytes = generate_csv_report_bytes(records)
        csv_text = csv_bytes.decode("utf-8")
        self.assertIn("Inspection ID", csv_text)
        self.assertIn("FV-TEST-003", csv_text)
        self.assertIn("Mango", csv_text)

        orig = np.full((224, 224, 3), 180, dtype=np.uint8)
        overlay = np.full((224, 224, 3), 120, dtype=np.uint8)
        pdf_bytes = generate_pdf_report_bytes(
            inspection_id="FV-TEST-003",
            timestamp="2026-12-16 10:30:00",
            image_name="mango.png",
            food_category="Mango",
            freshness="FRESH",
            confidence_pct=92.15,
            inspection_status="PASSED - FRESH",
            original_rgb=orig,
            gradcam_overlay_rgb=overlay,
            gradcam_explanation="Model focused on smooth golden-yellow skin.",
            warnings=[],
        )
        self.assertTrue(pdf_bytes.startswith(b"%PDF-"))
        self.assertGreater(len(pdf_bytes), 2000)


if __name__ == "__main__":
    unittest.main()
