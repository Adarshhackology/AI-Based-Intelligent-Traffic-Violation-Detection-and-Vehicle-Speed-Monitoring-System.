"""Tests for rider-to-motorcycle association."""

from src.detector import Detection
from src.rider_association import RiderAssociator, score_person_on_motorcycle


def test_person_on_motorcycle_confirmed_after_consistent_frames():
    associator = RiderAssociator(min_consistency_frames=3, min_confidence=0.50)
    bike = Detection(box=[100.0, 200.0, 220.0, 320.0], class_name="motorcycle", confidence=0.9, track_id=10)
    rider1 = Detection(box=[115.0, 120.0, 165.0, 290.0], class_name="person", confidence=0.88, track_id=101)
    rider2 = Detection(box=[155.0, 125.0, 205.0, 295.0], class_name="person", confidence=0.85, track_id=102)

    # First two frames should remain unknown until temporal threshold is met
    for _ in range(2):
        res = associator.associate([bike], [rider1, rider2])
        assert res[0].status == "unknown"

    # Third consistent frame confirms association
    res = associator.associate([bike], [rider1, rider2])
    assert len(res) == 1
    assert res[0].status == "confirmed"
    assert res[0].rider_count == 2
    assert res[0].rider_track_ids == [101, 102]
    assert res[0].association_confidence >= 0.50


def test_distant_pedestrian_not_associated():
    score = score_person_on_motorcycle([450, 100, 510, 280], [100, 200, 220, 320])
    assert score == 0.0
