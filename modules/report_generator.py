"""PDF (ReportLab) and CSV (Pandas) inspection report generation for FreshVision AI."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Image as RLImage
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from utils.helpers import FOOD_SAFETY_DISCLAIMER, LOGO_PATH, REPORTS_DIR


class ReportGenerationError(RuntimeError):
    """Raised when PDF or CSV report creation fails."""


def _rgb_array_to_png_buffer(rgb_array: np.ndarray, max_dim: int = 512) -> io.BytesIO:
    """Convert a NumPy RGB array into an in-memory PNG stream for ReportLab."""
    pil_img = Image.fromarray(np.uint8(rgb_array))
    pil_img.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    buf.seek(0)
    return buf


def generate_csv_report_bytes(records: list[dict[str, Any]] | pd.DataFrame) -> bytes:
    """Create a downloadable UTF-8 CSV report with standardized inspection columns."""
    try:
        df = records.copy() if isinstance(records, pd.DataFrame) else pd.DataFrame(records)
        if df.empty:
            df = pd.DataFrame(
                columns=[
                    "Inspection ID",
                    "Date and Time",
                    "Food Category",
                    "Freshness Classification",
                    "Confidence Score (%)",
                    "Inspection Status",
                ]
            )
        else:
            rename_map = {
                "inspection_id": "Inspection ID",
                "timestamp": "Date and Time",
                "food_category": "Food Category",
                "freshness": "Freshness Classification",
                "confidence_pct": "Confidence Score (%)",
                "inspection_status": "Inspection Status",
            }
            ordered_src = [c for c in rename_map if c in df.columns]
            if ordered_src:
                df = df[ordered_src].rename(columns=rename_map)

        return df.to_csv(index=False).encode("utf-8")
    except Exception as exc:
        raise ReportGenerationError(f"Failed to generate CSV report: {exc}") from exc


def generate_pdf_report_bytes(
    inspection_id: str,
    timestamp: str,
    image_name: str,
    food_category: str,
    freshness: str,
    confidence_pct: float,
    inspection_status: str,
    original_rgb: np.ndarray,
    gradcam_overlay_rgb: np.ndarray | None,
    gradcam_explanation: str,
    warnings: list[str] | None = None,
    logo_path: Path = LOGO_PATH,
) -> bytes:
    """Build a styled ReportLab PDF inspection report and return it as bytes."""
    try:
        buffer = io.BytesIO()
        doc = SimpleDocTemplate(
            buffer,
            pagesize=A4,
            rightMargin=36,
            leftMargin=36,
            topMargin=32,
            bottomMargin=32,
            title=f"FreshVision AI Report - {inspection_id}",
        )

        styles = getSampleStyleSheet()
        teal_dark = colors.HexColor("#0F4C5C")
        green_primary = colors.HexColor("#2E7D32")
        green_soft = colors.HexColor("#E8F5E9")
        slate_text = colors.HexColor("#1F2937")
        border_gray = colors.HexColor("#CBD5E1")

        title_style = ParagraphStyle(
            "FVTitle",
            parent=styles["Heading1"],
            fontSize=20,
            leading=24,
            textColor=teal_dark,
            spaceAfter=2,
        )
        subtitle_style = ParagraphStyle(
            "FVSubtitle",
            parent=styles["Normal"],
            fontSize=10,
            textColor=green_primary,
            spaceAfter=6,
        )
        section_style = ParagraphStyle(
            "FVSection",
            parent=styles["Heading2"],
            fontSize=13,
            leading=16,
            textColor=teal_dark,
            spaceBefore=10,
            spaceAfter=6,
        )
        body_style = ParagraphStyle(
            "FVBody",
            parent=styles["Normal"],
            fontSize=10,
            leading=14,
            textColor=slate_text,
        )
        disclaimer_style = ParagraphStyle(
            "FVDisclaimer",
            parent=styles["Normal"],
            fontSize=8.5,
            leading=12,
            textColor=colors.HexColor("#7F1D1D"),
        )

        elements: list[Any] = []

        # Header with logo and branding
        logo_cell: Any = ""
        if Path(logo_path).is_file():
            logo_cell = RLImage(str(logo_path), width=0.72 * inch, height=0.72 * inch)

        header_text = [
            Paragraph("<b>FreshVision AI</b>", title_style),
            Paragraph("Check Freshness. Ensure Quality. — Visual Quality Inspection Report", subtitle_style),
        ]
        header_table = Table([[logo_cell, header_text]], colWidths=[0.9 * inch, 6.2 * inch])
        header_table.setStyle(
            TableStyle(
                [
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ("LINEBELOW", (0, 0), (-1, 0), 2, teal_dark),
                    ("BOTTOMPADDING", (0, 0), (-1, 0), 8),
                ]
            )
        )
        elements.append(header_table)
        elements.append(Spacer(1, 12))

        # Inspection Metadata & Prediction Summary Table
        elements.append(Paragraph("Inspection Summary", section_style))
        status_color = (
            green_primary
            if freshness == "FRESH"
            else (colors.HexColor("#C62828") if freshness == "ROTTEN" else colors.HexColor("#B45309"))
        )

        summary_rows = [
            ["Inspection ID", inspection_id, "Date & Time", timestamp],
            ["Uploaded Image", image_name, "Identified Food", food_category],
            ["Freshness Prediction", freshness, "Model Confidence", f"{confidence_pct:.2f}%"],
            ["Inspection Status", inspection_status, "Explainability", "Grad-CAM (MobileNetV2)"],
        ]
        summary_table = Table(
            summary_rows,
            colWidths=[1.45 * inch, 2.1 * inch, 1.45 * inch, 2.1 * inch],
        )
        summary_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (0, -1), green_soft),
                    ("BACKGROUND", (2, 0), (2, -1), green_soft),
                    ("TEXTCOLOR", (0, 0), (0, -1), teal_dark),
                    ("TEXTCOLOR", (2, 0), (2, -1), teal_dark),
                    ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                    ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
                    ("TEXTCOLOR", (1, 2), (1, 2), status_color),
                    ("FONTNAME", (1, 2), (1, 2), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 9.5),
                    ("GRID", (0, 0), (-1, -1), 0.6, border_gray),
                    ("PADDING", (0, 0), (-1, -1), 7),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ]
            )
        )
        elements.append(summary_table)
        elements.append(Spacer(1, 14))

        # Side-by-side Original Image and Grad-CAM Heatmap
        elements.append(Paragraph("Visual Inspection & Grad-CAM Explainability", section_style))
        orig_buf = _rgb_array_to_png_buffer(original_rgb)
        orig_rl = RLImage(orig_buf, width=2.85 * inch, height=2.85 * inch)

        if gradcam_overlay_rgb is not None:
            cam_buf = _rgb_array_to_png_buffer(gradcam_overlay_rgb)
            cam_rl: Any = RLImage(cam_buf, width=2.85 * inch, height=2.85 * inch)
        else:
            cam_rl = Paragraph("Grad-CAM unavailable for this sample.", body_style)

        img_table = Table(
            [
                [Paragraph("<b>Original Uploaded Image</b>", body_style), Paragraph("<b>Grad-CAM Attention Heatmap</b>", body_style)],
                [orig_rl, cam_rl],
            ],
            colWidths=[3.55 * inch, 3.55 * inch],
        )
        img_table.setStyle(
            TableStyle(
                [
                    ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ("BOX", (0, 0), (-1, -1), 0.7, border_gray),
                    ("BACKGROUND", (0, 0), (-1, 0), green_soft),
                    ("PADDING", (0, 0), (-1, -1), 8),
                ]
            )
        )
        elements.append(img_table)
        elements.append(Spacer(1, 10))

        elements.append(Paragraph(f"<b>AI Explanation:</b> {gradcam_explanation}", body_style))

        if warnings:
            elements.append(Spacer(1, 8))
            joined_warnings = "<br/>".join(f"• {w}" for w in warnings)
            elements.append(Paragraph(f"<b>Warnings / Notes:</b><br/>{joined_warnings}", body_style))

        elements.append(Spacer(1, 14))
        disclaimer_table = Table(
            [[Paragraph(FOOD_SAFETY_DISCLAIMER, disclaimer_style)]],
            colWidths=[7.1 * inch],
        )
        disclaimer_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#FEF2F2")),
                    ("BOX", (0, 0), (-1, -1), 0.8, colors.HexColor("#FCA5A5")),
                    ("PADDING", (0, 0), (-1, -1), 9),
                ]
            )
        )
        elements.append(disclaimer_table)

        doc.build(elements)
        pdf_bytes = buffer.getvalue()
        buffer.close()
        return pdf_bytes
    except Exception as exc:
        raise ReportGenerationError(f"Failed to generate PDF report: {exc}") from exc


def save_report_to_disk(filename: str, content: bytes, reports_dir: Path = REPORTS_DIR) -> Path:
    """Persist generated report bytes inside the reports/ directory."""
    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    target = reports_dir / filename
    target.write_bytes(content)
    return target
