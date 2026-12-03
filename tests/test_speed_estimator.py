"""Tests for fixed-camera homography speed estimation and error evaluation."""

from src.speed_estimator import SpeedEstimator, evaluate_speed_errors


def test_uncalibrated_returns_uncalibrated_status():
    est = SpeedEstimator(enabled=False, calibrated=False)
    res1 = est.estimate(1, (100.0, 200.0), 0.0)
    res2 = est.estimate(1, (150.0, 200.0), 0.5)
    assert res1.status == "uncalibrated"
    assert res1.speed_kmh is None
    assert res2.status == "uncalibrated"
    assert res2.speed_kmh is None


def test_calibrated_speed_math_and_invalid_timestamp_and_jump():
    # Identity mapping: 10 pixels = 1 metre (0..100 px -> 0..10 m)
    img_pts = [[0, 0], [100, 0], [100, 100], [0, 100]]
    wld_pts = [[0, 0], [10, 0], [10, 10], [0, 10]]
    est = SpeedEstimator(
        image_points=img_pts,
        world_points=wld_pts,
        enabled=True,
        calibrated=True,
        max_plausible_kmh=150.0,
        max_jump_metres=15.0,
    )
    assert est.is_calibrated
    r0 = est.estimate(1, (0.0, 0.0), 0.0)
    assert r0.status == "insufficient_history"

    # Move 50 px = 5 metres in 0.5 seconds => 10 m/s = 36.0 km/h
    r1 = est.estimate(1, (50.0, 0.0), 0.5)
    assert r1.status == "calibrated"
    assert abs((r1.speed_kmh or 0.0) - 36.0) < 0.1

    # Invalid non-increasing timestamp
    r_bad_ts = est.estimate(1, (60.0, 0.0), 0.5)
    assert r_bad_ts.status == "invalid_timestamp"
    assert r_bad_ts.speed_kmh is None

    # Implausible tracking jump (> max_jump_metres)
    r_jump = est.estimate(1, (500.0, 0.0), 1.0)
    assert r_jump.status == "rejected_jump"
    assert r_jump.speed_kmh is None


def test_speed_validation_mae_rmse():
    metrics = evaluate_speed_errors([40.0, 50.0], [42.0, 48.0])
    assert metrics["mae_kmh"] == 2.0
    assert metrics["rmse_kmh"] == 2.0
