"""Tests for provisional demo e-Challan PDF generation, human review gates, and email dispatch."""

import pytest

from challan.emailer import EmailConfig
from challan.pdf_generator import DEMO_BANNER
from challan.service import ChallanService
from src.database import TrafficDatabase


class FakeSMTP:
    sent_messages = []
    should_fail = False

    def __init__(self, host, port, timeout=15):
        self.host = host
        self.port = port

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def ehlo(self):
        pass

    def starttls(self):
        pass

    def login(self, user, password):
        if FakeSMTP.should_fail:
            raise RuntimeError(f"SMTP Auth failed for password={password}")

    def send_message(self, msg):
        FakeSMTP.sent_messages.append(msg)


def _seed_violation(db: TrafficDatabase, approved: bool = False) -> int:
    vid = db.add_violation(
        source_id=None,
        source_name="gate_cam.mp4",
        timestamp="2026-12-03T12:00:00",
        motorcycle_track_id=4,
        violation_type="TRIPLE_RIDING",
        rider_count=3,
        helmet_status="no_helmet",
        plate_text="KA01AB1234",
        ocr_confidence=0.89,
        calibration_status="uncalibrated",
        model_confidence=0.88,
    )
    if approved:
        db.update_violation_review(vid, "APPROVED", "Dr. Tester", "Confirmed on video")
    return vid


def test_unapproved_event_and_invalid_email_rejected(tmp_path):
    db = TrafficDatabase(tmp_path / "c.db")
    cfg = {"project": {"source_location": "Campus Gate"}, "speed": {"speed_limit_kmh": 50}, "challan": {"pdf_directory": str(tmp_path / "pdfs")}}
    svc = ChallanService(db, cfg, EmailConfig(dry_run=True))

    vid_pending = _seed_violation(db, approved=False)
    with pytest.raises(PermissionError):
        svc.prepare_provisional_challan(violation_id=vid_pending, recipient_email="ok@example.com")

    vid_ok = _seed_violation(db, approved=True)
    with pytest.raises(ValueError):
        svc.prepare_provisional_challan(violation_id=vid_ok, recipient_email="not-an-email")


def test_dry_run_sends_nothing_and_pdf_contains_demo_banner(tmp_path):
    FakeSMTP.sent_messages.clear()
    FakeSMTP.should_fail = False
    db = TrafficDatabase(tmp_path / "c.db")
    cfg = {"project": {"source_location": "Campus Gate"}, "speed": {"speed_limit_kmh": 50}, "challan": {"pdf_directory": str(tmp_path / "pdfs")}}
    svc = ChallanService(db, cfg, EmailConfig(dry_run=True), smtp_factory=FakeSMTP)

    vid = _seed_violation(db, approved=True)
    rec = svc.prepare_provisional_challan(violation_id=vid, recipient_email="testuser@example.com")
    pdf_bytes = (tmp_path / "pdfs" / f"{rec['reference_id']}.pdf").read_bytes()
    assert pdf_bytes.startswith(b"%PDF")
    assert b"DEMO / PROVISIONAL" in pdf_bytes
    assert b"NOT AN OFFICIAL GOVERNMENT CHALLAN" in pdf_bytes

    dispatched = svc.dispatch_challan(reference_id=rec["reference_id"], operator_confirmed=True)
    assert dispatched["email_status"] == "DRY_RUN"
    assert len(FakeSMTP.sent_messages) == 0


def test_live_send_duplicate_guard_and_failure_secret_redaction(tmp_path):
    FakeSMTP.sent_messages.clear()
    FakeSMTP.should_fail = False
    db = TrafficDatabase(tmp_path / "c.db")
    cfg = {"project": {"source_location": "Campus Gate"}, "speed": {"speed_limit_kmh": 50}, "challan": {"pdf_directory": str(tmp_path / "pdfs")}}
    ecfg = EmailConfig(
        dry_run=False,
        smtp_host="smtp.example.com",
        smtp_username="sender@example.com",
        smtp_password="SUPER_SECRET_APP_PASSWORD",
        smtp_from_email="sender@example.com",
    )
    svc = ChallanService(db, cfg, ecfg, smtp_factory=FakeSMTP)
    vid = _seed_violation(db, approved=True)
    rec = svc.prepare_provisional_challan(violation_id=vid, recipient_email="consent@example.com")

    sent = svc.dispatch_challan(reference_id=rec["reference_id"], operator_confirmed=True)
    assert sent["email_status"] == "SENT"
    assert len(FakeSMTP.sent_messages) == 1
    assert "[DEMO" in FakeSMTP.sent_messages[0]["Subject"]

    # Duplicate send blocked unless allow_resend=True
    with pytest.raises(RuntimeError):
        svc.dispatch_challan(reference_id=rec["reference_id"], operator_confirmed=True, allow_resend=False)

    # Simulate SMTP failure and ensure secret is redacted in SQLite send_error
    FakeSMTP.should_fail = True
    failed = svc.dispatch_challan(reference_id=rec["reference_id"], operator_confirmed=True, allow_resend=True)
    assert failed["email_status"] == "FAILED"
    assert "SUPER_SECRET_APP_PASSWORD" not in (failed["send_error"] or "")
    assert "***REDACTED***" in (failed["send_error"] or "")
    assert db.get_violation(vid) is not None
