"""End-to-end streaming VideoProcessor test using clearly labelled synthetic frames."""

from src.database import TrafficDatabase
from src.detector import Detection
from src.ocr import CallableOCRBackend
from src.video_processor import VideoProcessor, create_synthetic_demo_video


class MockDetector:
    warnings = ["Using MockDetector for synthetic unit test."]
    model_source = "mock"
    device = "cpu"
    imgsz = 512

    def detect_and_track(self, frame, tracker_cfg="bytetrack.yaml", persist=True):
        return [
            Detection([100, 180, 220, 300], "motorcycle", 0.92, track_id=1),
            Detection([110, 120, 145, 270], "person", 0.89, track_id=11),
            Detection([145, 120, 180, 270], "person", 0.88, track_id=12),
            Detection([180, 120, 215, 270], "person", 0.87, track_id=13),
        ]

    def detect_people_in_motorcycle_roi(self, frame, bike_box, conf=0.22, iou=0.75, imgsz=416):
        return [
            Detection([110, 120, 145, 270], "person", 0.89, track_id=-1),
            Detection([145, 120, 180, 270], "person", 0.88, track_id=-1),
            Detection([180, 120, 215, 270], "person", 0.87, track_id=-1),
        ]


def test_video_processor_recovers_occluded_three_riders_via_roi(tmp_path):
    class OccludedMockDetector(MockDetector):
        def detect_and_track(self, frame, tracker_cfg="bytetrack.yaml", persist=True):
            # Full-frame sees only 1 merged person box, while zoomed ROI recovers all 3
            return [
                Detection([100, 180, 220, 300], "motorcycle", 0.92, track_id=1),
                Detection([120, 120, 200, 270], "person", 0.88, track_id=11),
            ]

    synth = create_synthetic_demo_video(tmp_path / "synthetic_occ.mp4", num_frames=10, fps=15.0)
    db = TrafficDatabase(tmp_path / "occ.db")
    cfg = {
        "project": {"source_location": "Synthetic Gate"},
        "models": {"helmet": "models/missing_helmet.pt", "plate": "models/missing_plate.pt"},
        "runtime": {"frame_stride": 1, "low_memory_mode": True, "device": "cpu"},
        "detection": {"confidence": 0.35},
        "tracking": {"tracker": "bytetrack.yaml", "max_history_frames": 30, "stale_track_seconds": 3.0, "smooth_alpha": 0.4},
        "rider_association": {"min_consistency_frames": 2, "min_confidence": 0.45, "hip_y_ratio": 0.65, "max_horizontal_ratio": 1.35},
        "verification": {"minimum_frames": 3, "triple_riding_frames": 3, "overspeed_frames": 3, "helmet_confidence": 0.5, "ocr_min_confidence": 0.65, "dedup_cooldown_seconds": 15.0},
        "speed": {"enabled": False, "calibrated": False, "speed_limit_kmh": 50.0},
        "evidence": {"directory": str(tmp_path / "evidence"), "exports_directory": str(tmp_path / "exports"), "save_video_clips": False},
    }
    proc = VideoProcessor(
        config=cfg,
        detector=OccludedMockDetector(),
        ocr_backend=CallableOCRBackend(None),
        database=db,
    )
    summary = proc.process_video(str(synth), is_synthetic=True, save_annotated_video=False)
    assert any(ev.violation_type == "TRIPLE_RIDING" and ev.rider_count == 3 for ev in summary.events)


def test_video_processor_streams_synthetic_video(tmp_path):
    synth = create_synthetic_demo_video(tmp_path / "synthetic.mp4", num_frames=12, fps=15.0)
    db = TrafficDatabase(tmp_path / "test.db")
    cfg = {
        "project": {"source_location": "Synthetic Gate"},
        "models": {"helmet": "models/missing_helmet.pt", "plate": "models/missing_plate.pt"},
        "runtime": {"frame_stride": 1, "low_memory_mode": True, "device": "cpu"},
        "detection": {"confidence": 0.35},
        "tracking": {"tracker": "bytetrack.yaml", "max_history_frames": 30, "stale_track_seconds": 3.0, "smooth_alpha": 0.4},
        "rider_association": {"min_consistency_frames": 2, "min_confidence": 0.45, "hip_y_ratio": 0.65, "max_horizontal_ratio": 1.35},
        "verification": {"minimum_frames": 3, "triple_riding_frames": 3, "overspeed_frames": 3, "helmet_confidence": 0.8, "ocr_min_confidence": 0.65, "dedup_cooldown_seconds": 15.0},
        "speed": {"enabled": False, "calibrated": False, "speed_limit_kmh": 50.0},
        "evidence": {"directory": str(tmp_path / "evidence"), "exports_directory": str(tmp_path / "exports"), "save_video_clips": False},
    }
    proc = VideoProcessor(
        config=cfg,
        detector=MockDetector(),
        ocr_backend=CallableOCRBackend(None),
        database=db,
    )
    summary = proc.process_video(str(synth), is_synthetic=True, save_annotated_video=False)
    assert summary.frames_processed == 12
    assert len(summary.events) == 1
    assert summary.events[0].violation_type == "TRIPLE_RIDING"
    assert summary.events[0].is_synthetic is True
    assert summary.events[0].calibration_status == "uncalibrated"
