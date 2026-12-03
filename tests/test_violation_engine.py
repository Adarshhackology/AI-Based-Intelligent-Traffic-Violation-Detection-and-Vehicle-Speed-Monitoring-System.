"""Tests for multi-frame violation verification and duplicate suppression."""

from src.violation_engine import ViolationEngine


def test_triple_riding_threshold_and_duplicate_suppression():
    engine = ViolationEngine(triple_riding_frames=3, dedup_cooldown_seconds=10.0)

    # 2 riders never triggers triple riding
    for i in range(5):
        evs = engine.evaluate_motorcycle(
            source_name="cam1",
            track_id=7,
            timestamp_s=float(i) * 0.2,
            rider_count=2,
            association_status="confirmed",
            association_confidence=0.85,
            helmet_statuses=[("helmet", 0.9)],
            plate_info=None,
            speed_kmh=None,
            calibration_status="uncalibrated",
            detector_confidence=0.9,
        )
        assert evs == []

    # 3 riders over 3 frames triggers once with PENDING_REVIEW
    emitted = []
    for i in range(3):
        emitted.extend(
            engine.evaluate_motorcycle(
                source_name="cam1",
                track_id=7,
                timestamp_s=2.0 + i * 0.2,
                rider_count=3,
                association_status="confirmed",
                association_confidence=0.88,
                helmet_statuses=[("uncertain", 0.0)],
                plate_info={"status": "unverified", "plate_text": "unverified"},
                speed_kmh=None,
                calibration_status="uncalibrated",
                detector_confidence=0.91,
            )
        )
    assert len(emitted) == 1
    assert emitted[0].violation_type == "TRIPLE_RIDING"
    assert emitted[0].review_status == "PENDING_REVIEW"
    assert emitted[0].plate_text is None
    assert emitted[0].speed_kmh is None

    # Immediate repeat within cooldown is suppressed
    suppressed = []
    for i in range(4):
        suppressed.extend(
            engine.evaluate_motorcycle(
                source_name="cam1",
                track_id=7,
                timestamp_s=4.0 + i * 0.2,
                rider_count=3,
                association_status="confirmed",
                association_confidence=0.88,
                helmet_statuses=[("uncertain", 0.0)],
                plate_info=None,
                speed_kmh=None,
                calibration_status="uncalibrated",
                detector_confidence=0.91,
            )
        )
    assert suppressed == []


def test_overspeed_blocked_when_uncalibrated():
    engine = ViolationEngine(overspeed_frames=2, speed_limit_kmh=50.0)
    for i in range(4):
        evs = engine.evaluate_motorcycle(
            source_name="cam1",
            track_id=9,
            timestamp_s=float(i),
            rider_count=1,
            association_status="confirmed",
            association_confidence=0.8,
            helmet_statuses=[("helmet", 0.9)],
            plate_info=None,
            speed_kmh=90.0,
            calibration_status="uncalibrated",
            detector_confidence=0.88,
        )
        assert evs == []
