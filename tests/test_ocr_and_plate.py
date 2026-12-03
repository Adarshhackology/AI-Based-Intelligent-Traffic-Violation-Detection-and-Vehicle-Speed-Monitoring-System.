"""Tests for Indian plate normalization, OCR voting, CER, and missing weights."""

import numpy as np

from src.ocr import OCRRead, PlateVoter, character_error_rate, evaluate_ocr_batch, normalize_indian_plate
from src.plate_detector import PlateDetector


def test_indian_plate_normalization():
    norm, valid = normalize_indian_plate("ka-01 ab 1234")
    assert norm == "KA01AB1234"
    assert valid is True

    bad, bad_valid = normalize_indian_plate("???")
    assert bad == ""
    assert bad_valid is False


def test_plate_voter_requires_consistent_valid_reads():
    voter = PlateVoter(min_confidence=0.7, min_votes=2)
    voter.add_read(5, OCRRead("KA01AB1234", "KA01AB1234", 0.88, True))
    # Only 1 vote so far -> unverified
    assert voter.get_best_plate(5)["status"] == "unverified"

    voter.add_read(5, OCRRead("KA01AB1234", "KA01AB1234", 0.90, True))
    res = voter.get_best_plate(5)
    assert res["status"] == "verified"
    assert res["plate_text"] == "KA01AB1234"
    assert voter.is_settled(5, min_settled_reads=4) is False
    for _ in range(2):
        voter.add_read(5, OCRRead("KA01AB1234", "KA01AB1234", 0.92, True))
    assert voter.is_settled(5, min_settled_reads=4) is True


def test_cer_and_missing_plate_weights():
    assert character_error_rate("KA01AB1234", "KA01AB1234") == 0.0
    assert abs(character_error_rate("ABCD", "ABCE") - 0.25) < 1e-6
    batch = evaluate_ocr_batch([("KA01AB1234", "KA01AB1234"), ("MH12DE1433", "MH12DE1434")])
    assert batch["exact_match"] == 0.5

    pd_det = PlateDetector(model_path="models/nonexistent_plate.pt")
    assert pd_det.available is False
    assert pd_det.warning is not None
    assert pd_det.detect_near_vehicle(np.zeros((100, 100, 3), dtype=np.uint8), [10, 10, 80, 80], 1) is None
