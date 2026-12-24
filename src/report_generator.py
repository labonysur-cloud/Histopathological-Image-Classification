"""PDF and CSV screening report generator using ReportLab."""

from __future__ import annotations

import io
from datetime import datetime
from typing import Dict, List

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from .config import MEDICAL_DISCLAIMER


def records_to_csv_bytes(records: List[Dict]) -> bytes:
    """Serialize screening records to UTF-8 CSV bytes."""
    df = pd.DataFrame(records)
    return df.to_csv(index=False).encode("utf-8")


def generate_pdf_report(records: List[Dict], mode_label: str) -> bytes:
    """Generate a clean downloadable PDF screening report."""
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=1.6 * cm,
        rightMargin=1.6 * cm,
        topMargin=1.6 * cm,
        bottomMargin=1.6 * cm,
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Heading1"],
        fontSize=16,
        textColor=colors.HexColor("#0F2C59"),
        spaceAfter=6,
    )
    meta_style = ParagraphStyle(
        "ReportMeta",
        parent=styles["Normal"],
        fontSize=9,
        textColor=colors.HexColor("#4B5563"),
        spaceAfter=10,
    )
    disclaimer_style = ParagraphStyle(
        "Disclaimer",
        parent=styles["Normal"],
        fontSize=8.5,
        textColor=colors.HexColor("#991B1B"),
        backColor=colors.HexColor("#FEF2F2"),
        borderPadding=8,
        spaceBefore=12,
    )

    story = [
        Paragraph("Histopathological Image Screening Report", title_style),
        Paragraph(
            f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} &nbsp;|&nbsp; "
            f"Mode: {mode_label} &nbsp;|&nbsp; Total Images: {len(records)}",
            meta_style,
        ),
        Spacer(1, 0.3 * cm),
    ]

    if not records:
        story.append(Paragraph("No records provided.", styles["Normal"]))
    else:
        headers = [
            "Image",
            "Prediction",
            "Confidence",
            "Otsu Thr.",
            "MSE (f64)",
            "RMSE",
            "PSNR (dB)",
            "SSIM",
        ]
        table_data = [headers]
        for rec in records:
            conf = rec.get("Confidence")
            conf_str = f"{conf * 100:.1f}%" if isinstance(conf, (int, float)) else "N/A"
            psnr = rec.get("PSNR")
            psnr_str = f"{psnr:.2f}" if isinstance(psnr, (int, float)) else "N/A"
            table_data.append(
                [
                    str(rec.get("Image", ""))[:24],
                    str(rec.get("Prediction", "N/A")),
                    conf_str,
                    f"{rec.get('Otsu_Threshold', 0.0):.0f}",
                    f"{rec.get('MSE', 0.0):.1f}",
                    f"{rec.get('RMSE', 0.0):.1f}",
                    psnr_str,
                    f"{rec.get('SSIM', 0.0):.3f}",
                ]
            )

        table = Table(
            table_data,
            colWidths=[3.8 * cm, 2.7 * cm, 1.9 * cm, 1.6 * cm, 2.0 * cm, 1.5 * cm, 1.8 * cm, 1.5 * cm],
            repeatRows=1,
        )
        table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F2C59")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, 0), 8.5),
                    ("FONTSIZE", (0, 1), (-1, -1), 8),
                    ("ALIGN", (1, 0), (-1, -1), "CENTER"),
                    ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                    ("TOPPADDING", (0, 0), (-1, -1), 5),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ]
            )
        )
        story.append(table)

    story.append(Paragraph(MEDICAL_DISCLAIMER, disclaimer_style))
    doc.build(story)
    return buffer.getvalue()
