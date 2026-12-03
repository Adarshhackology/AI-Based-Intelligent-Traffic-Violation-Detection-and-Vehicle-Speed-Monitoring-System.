"""Tests for helmet classifier missing-weight fallback, blur/size gating, and abstention."""

import numpy as np

from src.helmet_classifier import HelmetClassifier


def _sharp_frame() -> np.ndarray:
    frame = np.zeros((240, 240, 3), dtype=np.uint8)
    # High-frequency checkerboard pattern inside upper-head region so Laplacian variance passes
    for y in range(20, 120, 4):
        for x in range(60, 180, 4):
            if (x + y) % 8 == 0:
                frame[y : y + 4, x : x + 4] = 255
    return frame


def test_missing_helmet_weights_returns_uncertain():
    clf = HelmetClassifier(model_path="models/nonexistent_helmet.pt")
    assert clf.available is False
    assert clf.warning is not None
    pred = clf.classify_person(_sharp_frame(), [60, 20, 180, 220], person_track_id=1)
    assert pred.status == "uncertain"


def test_tiny_or_blurry_crop_rejected():
    clf = HelmetClassifier(backend_model=lambda crop: ("no_helmet", 0.99), min_crop_px=24, blur_threshold=30.0)
    # Tiny box
    tiny = clf.classify_person(_sharp_frame(), [10, 10, 25, 35], person_track_id=2)
    assert tiny.status == "uncertain"
    # Completely flat/blurry frame
    flat = np.full((240, 240, 3), 120, dtype=np.uint8)
    blurry = clf.classify_person(flat, [60, 20, 180, 220], person_track_id=3)
    assert blurry.status == "uncertain"


def test_low_confidence_abstains_and_high_confidence_smooths():
    clf = HelmetClassifier(
        backend_model=lambda crop: ("no_helmet", 0.60),
        confidence_threshold=0.80,
        min_smooth_frames=3,
    )
    frame = _sharp_frame()
    assert clf.classify_person(frame, [60, 20, 180, 220], 4).status == "uncertain"

    clf_strong = HelmetClassifier(
        backend_model=lambda crop: ("no_helmet", 0.92),
        confidence_threshold=0.80,
        min_smooth_frames=3,
    )
    assert clf_strong.classify_person(frame, [60, 20, 180, 220], 5).status == "uncertain"
    assert clf_strong.classify_person(frame, [60, 20, 180, 220], 5).status == "uncertain"
    third = clf_strong.classify_person(frame, [60, 20, 180, 220], 5)
    assert third.status == "no_helmet"


def test_detection_style_helmet_labels_normalized():
    assert HelmetClassifier.normalize_helmet_label("With helmet") == "helmet"
    assert HelmetClassifier.normalize_helmet_label("  Without helmet") == "no_helmet"
    assert HelmetClassifier.normalize_helmet_label("Without Helmet") == "no_helmet"
    assert HelmetClassifier.normalize_helmet_label("unknown_obj") == "uncertain"
