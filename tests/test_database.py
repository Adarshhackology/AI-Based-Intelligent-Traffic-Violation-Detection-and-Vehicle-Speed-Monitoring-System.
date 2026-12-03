"""Tests for SQLite CRUD, review status updates, and retention purge."""

from src.database import TrafficDatabase


def test_database_crud_and_review(tmp_path):
    db = TrafficDatabase(tmp_path / "test_traffic.db")
    src_id = db.add_source("clip.mp4", "video", "Gate 1", fps=25.0, frame_count=100, is_synthetic=True)
    db.upsert_track(src_id, 12, "motorcycle", 5)
    db.add_detection(src_id, 1, 12, "motorcycle", 0.91, [10, 20, 100, 150])
    db.add_ocr_read(src_id, 12, "KA01AB1234", "KA01AB1234", 0.89, True)
    db.add_speed_measurement(src_id, 12, None, "uncalibrated")

    vid = db.add_violation(
        source_id=src_id,
        source_name="clip.mp4",
        timestamp="2026-12-03T10:00:00",
        motorcycle_track_id=12,
        violation_type="TRIPLE_RIDING",
        rider_count=3,
        helmet_status="uncertain",
        model_confidence=0.87,
        is_synthetic=True,
    )
    row = db.get_violation(vid)
    assert row is not None
    assert row["review_status"] == "PENDING_REVIEW"

    assert db.update_violation_review(vid, "APPROVED", "ReviewerA", "Verified 3 riders", confirmed_plate="KA01AB1234")
    updated = db.get_violation(vid)
    assert updated["review_status"] == "APPROVED"
    assert updated["plate_text"] == "KA01AB1234"
    assert db.summary_stats()["total_violations"] == 1

    # Backfill applies only to PENDING_REVIEW rows without a plate
    vid2 = db.add_violation(
        source_id=src_id,
        source_name="clip.mp4",
        timestamp="2026-12-03T10:00:05",
        motorcycle_track_id=12,
        violation_type="NO_HELMET",
    )
    assert db.backfill_violation_plate(src_id, 12, "KA01AB1234", 0.91) == 1
    assert db.get_violation(vid2)["plate_text"] == "KA01AB1234"
    ctx = db.get_related_bike_context(src_id, 12)
    assert "TRIPLE_RIDING" in ctx["co_violations"] and "NO_HELMET" in ctx["co_violations"]
    assert ctx["best_ocr_hint"]["normalized_text"] == "KA01AB1234"

    assert db.delete_violation(vid) is True
    assert db.get_violation(vid) is None
