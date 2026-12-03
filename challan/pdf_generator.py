"""Generates provisional academic DEMO e-Challan PDFs (never official government challans)."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from src.utils import resolve_path

DEMO_BANNER = "DEMO / PROVISIONAL — NOT AN OFFICIAL GOVERNMENT CHALLAN"


def generate_provisional_challan_pdf(
    *,
    reference_id: str,
    violation: dict[str, Any],
    output_path: str | Path,
    source_location: str = "",
    speed_limit_kmh: float | None = None,
    operator_contact: str = "",
    disclaimer: str = "",
    confirmed_plate: str | None = None,
) -> Path:
    """Create a clearly marked provisional DEMO e-Challan PDF with evidence snapshot."""
    out = resolve_path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    issue_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    plate_value = confirmed_plate or violation.get("plate_text") or "Unverified / Not Confirmed"
    is_calibrated = violation.get("calibration_status") == "calibrated" and violation.get("speed_kmh") is not None
    speed_line = (
        f"{violation['speed_kmh']} km/h (Configured Limit: {speed_limit_kmh} km/h)"
        if is_calibrated
        else "Uncalibrated (speed not asserted)"
    )

    lines = [
        ("Provisional Reference ID", reference_id),
        ("Issue Date / Time", issue_time),
        ("Violation Category", str(violation.get("violation_type", "UNKNOWN"))),
        ("Vehicle Registration", str(plate_value)),
        ("Location / Source", source_location or str(violation.get("source_name", "Demo Source"))),
        ("Speed Status", speed_line),
        ("Review Status", str(violation.get("review_status", "PENDING_REVIEW"))),
        ("Reviewed By", str(violation.get("reviewed_by") or "Operator")),
        ("Reviewer Notes", str(violation.get("notes") or "None")),
        ("Operator Contact", operator_contact or "Academic Demo Operator"),
    ]
    footer_disclaimer = disclaimer or (
        "ACADEMIC PROTOTYPE NOTICE: This document is a provisional demonstration produced by "
        "Smart Traffic AI for academic evaluation only. It is NOT an official government e-Challan, "
        "carries no legal validity, and imposes no fine or payment obligation."
    )

    try:
        from reportlab.lib import colors  # type: ignore
        from reportlab.lib.pagesizes import A4  # type: ignore
        from reportlab.lib.units import mm  # type: ignore
        from reportlab.pdfgen import canvas  # type: ignore

        c = canvas.Canvas(str(out), pagesize=A4, pageCompression=0)
        c.setTitle(DEMO_BANNER)
        c.setSubject("Academic Decision-Support Prototype — Not Official")
        page_w, page_h = A4

        # Prominent red/amber DEMO banner
        c.setFillColor(colors.HexColor("#B91C1C"))
        c.rect(0, page_h - 30 * mm, page_w, 30 * mm, fill=1, stroke=0)
        c.setFillColor(colors.white)
        c.setFont("Helvetica-Bold", 14)
        c.drawCentredString(page_w / 2.0, page_h - 14 * mm, DEMO_BANNER)
        c.setFont("Helvetica", 9.5)
        c.drawCentredString(
            page_w / 2.0,
            page_h - 22 * mm,
            "Academic Decision-Support Prototype — No Legal Validity & No Payment Demand",
        )

        # Metadata table
        y = page_h - 44 * mm
        c.setFillColor(colors.black)
        for label, value in lines:
            c.setFont("Helvetica-Bold", 10)
            c.drawString(20 * mm, y, f"{label}:")
            c.setFont("Helvetica", 10)
            c.drawString(72 * mm, y, str(value)[:85])
            y -= 8 * mm

        # Evidence image
        ev_path = violation.get("evidence_path")
        if ev_path and Path(ev_path).exists():
            y -= 4 * mm
            c.setFont("Helvetica-Bold", 10)
            c.drawString(20 * mm, y, "Reviewed Evidence Snapshot:")
            y -= 78 * mm
            c.drawImage(str(ev_path), 20 * mm, max(35 * mm, y), width=130 * mm, height=72 * mm, preserveAspectRatio=True)

        # Disclaimer footer
        c.setFillColor(colors.HexColor("#374151"))
        c.setFont("Helvetica-Oblique", 8.5)
        text_obj = c.beginText(20 * mm, 24 * mm)
        for chunk_start in range(0, len(footer_disclaimer), 100):
            text_obj.textLine(footer_disclaimer[chunk_start : chunk_start + 100])
        c.drawText(text_obj)
        c.showPage()
        c.save()
        return out
    except ImportError:
        # Pure-Pillow PDF fallback if reportlab is absent
        img = Image.new("RGB", (1240, 1754), (255, 255, 255))
        draw = ImageDraw.Draw(img)
        draw.rectangle([0, 0, 1240, 140], fill=(185, 28, 28))
        draw.text((60, 45), DEMO_BANNER, fill=(255, 255, 255))
        draw.text((60, 85), "Academic Demonstration Only — Not An Official Government Challan", fill=(255, 230, 230))
        y = 190
        for label, value in lines:
            draw.text((60, y), f"{label}: {value}", fill=(20, 20, 20))
            y += 45
        ev_path = violation.get("evidence_path")
        if ev_path and Path(ev_path).exists():
            ev_img = Image.open(ev_path).convert("RGB")
            ev_img.thumbnail((820, 520))
            img.paste(ev_img, (60, y + 20))
            y += ev_img.height + 50
        draw.text((60, min(1660, y + 30)), footer_disclaimer[:130], fill=(70, 70, 70))
        img.save(str(out), "PDF", resolution=150.0)
        return out
