"""High-level Challan workflow enforcing human review, duplicate guard, PDF & email audit."""

from __future__ import annotations

import smtplib
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

from challan.emailer import EmailConfig, load_email_config, send_challan_email, validate_email
from challan.pdf_generator import generate_provisional_challan_pdf
from src.database import TrafficDatabase
from src.utils import resolve_path


class ChallanService:
    """Coordinates provisional e-Challan PDF creation, human review checks, and email delivery."""

    def __init__(
        self,
        database: TrafficDatabase,
        config: dict[str, Any],
        email_config: EmailConfig | None = None,
        smtp_factory: Any = smtplib.SMTP,
    ):
        self.db = database
        self.config = config
        self.email_config = email_config or load_email_config()
        self.smtp_factory = smtp_factory
        challan_cfg = config.get("challan", {})
        self.pdf_dir = resolve_path(challan_cfg.get("pdf_directory", "exports/challans/"))
        self.pdf_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def new_reference_id(violation_id: int) -> str:
        stamp = datetime.now().strftime("%Y%m%d%H%M%S")
        short = uuid.uuid4().hex[:6].upper()
        return f"DEMO-CH-{violation_id}-{stamp}-{short}"

    def prepare_provisional_challan(
        self,
        *,
        violation_id: int,
        recipient_email: str,
        confirmed_plate: str | None = None,
        combined_violation_label: str | None = None,
    ) -> dict[str, Any]:
        """Generate a provisional DEMO PDF & DRAFT database row for an APPROVED violation."""
        violation = self.db.get_violation(violation_id)
        if not violation:
            raise ValueError(f"Violation ID {violation_id} not found.")
        if violation.get("review_status") != "APPROVED":
            raise PermissionError(
                "Human review APPROVED status is required before preparing a provisional challan."
            )
        if not validate_email(recipient_email):
            raise ValueError("A valid authorized recipient email address is required.")

        pdf_violation = dict(violation)
        if combined_violation_label:
            pdf_violation["violation_type"] = combined_violation_label

        ref_id = self.new_reference_id(violation_id)
        pdf_path = self.pdf_dir / f"{ref_id}.pdf"

        proj_cfg = self.config.get("project", {})
        spd_cfg = self.config.get("speed", {})
        generate_provisional_challan_pdf(
            reference_id=ref_id,
            violation=pdf_violation,
            output_path=pdf_path,
            source_location=str(proj_cfg.get("source_location", "")),
            speed_limit_kmh=float(spd_cfg.get("speed_limit_kmh", 50.0)),
            operator_contact=self.email_config.demo_operator_contact,
            disclaimer=str(proj_cfg.get("disclaimer", "")),
            confirmed_plate=confirmed_plate,
        )

        self.db.create_challan_record(
            reference_id=ref_id,
            violation_id=violation_id,
            reviewed_by=str(violation.get("reviewed_by") or "Operator"),
            reviewed_at=str(violation.get("reviewed_at") or datetime.now().isoformat(timespec="seconds")),
            recipient_email=recipient_email.strip(),
            pdf_path=str(pdf_path),
            email_status="DRAFT",
        )
        return self.db.get_challan_by_reference(ref_id)  # type: ignore

    def dispatch_challan(
        self,
        *,
        reference_id: str,
        operator_confirmed: bool,
        allow_resend: bool = False,
    ) -> dict[str, Any]:
        """Send (or DRY_RUN) a prepared provisional challan after explicit operator confirmation."""
        if not operator_confirmed:
            raise PermissionError("Explicit final Send confirmation is required.")

        record = self.db.get_challan_by_reference(reference_id)
        if not record:
            raise ValueError(f"Challan reference '{reference_id}' not found.")

        violation = self.db.get_violation(int(record["violation_id"]))
        if not violation or violation.get("review_status") != "APPROVED":
            raise PermissionError("Violation must be APPROVED before dispatching email.")

        if record.get("email_status") == "SENT" and not allow_resend:
            raise RuntimeError(
                f"Challan '{reference_id}' was already SENT. Confirm explicit resend to send again."
            )

        pdf_path = Path(str(record.get("pdf_path") or ""))
        result = send_challan_email(
            reference_id=reference_id,
            recipient_email=str(record["recipient_email"]),
            violation=violation,
            pdf_path=pdf_path,
            email_cfg=self.email_config,
            smtp_factory=self.smtp_factory,
        )
        sent_at = datetime.now().isoformat(timespec="seconds") if result["status"] in ("SENT", "DRY_RUN") else None
        self.db.update_challan_delivery(
            reference_id=reference_id,
            email_status=result["status"],
            sent_at=sent_at,
            provider_message_id=result["message_id"],
            send_error=result["error"],
        )
        return self.db.get_challan_by_reference(reference_id)  # type: ignore
