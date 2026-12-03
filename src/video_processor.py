"""Streaming VideoProcessor orchestrator + synthetic sample video generator."""

from __future__ import annotations

import gc
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from src.database import TrafficDatabase
from src.detector import Detection, PERSON_CLASS, VEHICLE_CLASSES, VehicleDetector
from src.evidence import EvidenceManager
from src.helmet_classifier import HelmetClassifier
from src.ocr import BaseOCR, PaddleOCRBackend, PlateVoter
from src.plate_detector import PlateDetector
from src.rider_association import RiderAssociator
from src.speed_estimator import SpeedEstimator
from src.tracker import TrackManager
from src.utils import get_process_memory_mb, load_config, resolve_path
from src.violation_engine import ViolationCandidate, ViolationEngine


@dataclass
class ProcessingSummary:
    source_id: int
    source_name: str
    frames_read: int
    frames_processed: int
    elapsed_seconds: float
    avg_fps: float
    peak_ram_mb: float | None
    output_video_path: str | None
    events: list[ViolationCandidate] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    is_synthetic: bool = False


def create_synthetic_demo_video(
    output_path: str | Path = "data/samples/synthetic_traffic_demo.mp4",
    num_frames: int = 60,
    fps: float = 15.0,
    width: int = 640,
    height: int = 360,
) -> Path:
    """Create a clearly-labelled SYNTHETIC test video for pipeline/UI testing only."""
    out = resolve_path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    try:
        for idx in range(num_frames):
            frame = np.full((height, width, 3), 42, dtype=np.uint8)
            # Road asphalt band and dashed lane line
            cv2.rectangle(frame, (0, 120), (width, height), (65, 65, 70), -1)
            for dash_x in range((idx * 8) % 80 - 80, width, 80):
                cv2.rectangle(frame, (dash_x, 235), (dash_x + 40, 243), (220, 220, 220), -1)

            # Moving synthetic vehicle shape
            cx = int(60 + (idx / max(1, num_frames - 1)) * (width - 140))
            cv2.rectangle(frame, (cx - 35, 195), (cx + 35, 250), (30, 140, 220), -1)
            cv2.circle(frame, (cx - 20, 255), 12, (20, 20, 20), -1)
            cv2.circle(frame, (cx + 20, 255), 12, (20, 20, 20), -1)
            # Three synthetic rider silhouettes on the vehicle
            for offset in (-18, 0, 18):
                cv2.rectangle(frame, (cx + offset - 7, 155), (cx + offset + 7, 200), (200, 180, 150), -1)
                cv2.circle(frame, (cx + offset, 145), 9, (210, 190, 170), -1)

            cv2.putText(
                frame,
                f"SYNTHETIC TEST DATA ONLY | Frame {idx + 1}/{num_frames}",
                (14, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 220, 255),
                2,
            )
            writer.write(frame)
    finally:
        writer.release()
    return out


class VideoProcessor:
    """Frame-by-frame streaming orchestrator integrating all CV, tracking, ANPR, speed & DB modules."""

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        config_path: str | Path = "config.yaml",
        detector: VehicleDetector | None = None,
        helmet_classifier: HelmetClassifier | None = None,
        plate_detector: PlateDetector | None = None,
        ocr_backend: BaseOCR | None = None,
        database: TrafficDatabase | None = None,
    ):
        self.config = config if config is not None else load_config(config_path)
        rt_cfg = self.config.get("runtime", {})
        models_cfg = self.config.get("models", {})
        ver_cfg = self.config.get("verification", {})
        trk_cfg = self.config.get("tracking", {})
        ra_cfg = self.config.get("rider_association", {})
        spd_cfg = self.config.get("speed", {})
        ev_cfg = self.config.get("evidence", {})
        db_cfg = self.config.get("database", {})

        self.frame_stride = max(1, int(rt_cfg.get("frame_stride", 1)))
        self.low_memory_mode = bool(rt_cfg.get("low_memory_mode", True))
        self.tracker_cfg = str(trk_cfg.get("tracker", "bytetrack.yaml"))

        self.detector = detector or VehicleDetector(self.config)
        self.track_manager = TrackManager(
            max_history_frames=int(trk_cfg.get("max_history_frames", 60)),
            stale_track_seconds=float(trk_cfg.get("stale_track_seconds", 3.0)),
            smooth_alpha=float(trk_cfg.get("smooth_alpha", 0.4)),
        )
        self.rider_associator = RiderAssociator(
            min_consistency_frames=int(ra_cfg.get("min_consistency_frames", 3)),
            min_confidence=float(ra_cfg.get("min_confidence", 0.50)),
            hip_y_ratio=float(ra_cfg.get("hip_y_ratio", 0.65)),
            max_horizontal_ratio=float(ra_cfg.get("max_horizontal_ratio", 1.35)),
        )
        self.helmet_classifier = helmet_classifier or HelmetClassifier(
            model_path=models_cfg.get("helmet"),
            confidence_threshold=float(ver_cfg.get("helmet_confidence", 0.80)),
            min_crop_px=int(ver_cfg.get("helmet_min_crop_px", 24)),
            blur_threshold=float(ver_cfg.get("helmet_blur_threshold", 45.0)),
            min_smooth_frames=int(ver_cfg.get("minimum_frames", 5)),
            device=str(rt_cfg.get("device", "auto")),
        )
        self.plate_detector = plate_detector or PlateDetector(
            model_path=models_cfg.get("plate"),
            confidence=float(ver_cfg.get("plate_confidence", 0.24)),
            device=str(rt_cfg.get("device", "auto")),
        )
        self.ocr_backend = ocr_backend if ocr_backend is not None else PaddleOCRBackend()
        self.plate_voter = PlateVoter(
            min_confidence=float(ver_cfg.get("ocr_min_confidence", 0.65)),
            min_votes=2,
        )
        self.speed_estimator = SpeedEstimator(
            image_points=spd_cfg.get("image_points", []),
            world_points=spd_cfg.get("world_points", []),
            enabled=bool(spd_cfg.get("enabled", False)),
            calibrated=bool(spd_cfg.get("calibrated", False)),
            max_plausible_kmh=float(spd_cfg.get("max_plausible_kmh", 180.0)),
            max_jump_metres=float(spd_cfg.get("max_jump_metres", 15.0)),
        )
        self.violation_engine = ViolationEngine(
            triple_riding_frames=int(ver_cfg.get("triple_riding_frames", 5)),
            no_helmet_frames=int(ver_cfg.get("minimum_frames", 5)),
            overspeed_frames=int(ver_cfg.get("overspeed_frames", 4)),
            speed_limit_kmh=float(spd_cfg.get("speed_limit_kmh", 50.0)),
            dedup_cooldown_seconds=float(ver_cfg.get("dedup_cooldown_seconds", 15.0)),
        )
        self.database = database or TrafficDatabase(db_cfg.get("path", "data/smart_traffic.db"))
        self.evidence_dir = ev_cfg.get("directory", "evidence/")
        self.save_video_clips = bool(ev_cfg.get("save_video_clips", False))
        self.clip_seconds = int(ev_cfg.get("clip_seconds", 4))
        self.retention_days = int(ev_cfg.get("retention_days", 30))

        self.warnings: list[str] = list(self.detector.warnings)
        for mod_warn in (
            self.helmet_classifier.warning,
            self.plate_detector.warning,
            getattr(self.ocr_backend, "warning", None),
        ):
            if mod_warn:
                self.warnings.append(mod_warn)
        if not self.speed_estimator.is_calibrated:
            self.warnings.append("Speed estimation is UNCALIBRATED (returning 'uncalibrated').")

    def process_video(
        self,
        source: str | int,
        *,
        source_name: str | None = None,
        max_frames: int | None = None,
        save_annotated_video: bool = True,
        is_synthetic: bool = False,
        progress_callback: Callable[[float, dict[str, Any]], None] | None = None,
        frame_callback: Callable[[np.ndarray, int], None] | None = None,
        stop_check: Callable[[], bool] | None = None,
    ) -> ProcessingSummary:
        """Process a video file or RTSP/webcam stream frame-by-frame without loading it into RAM."""
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video/stream source: {source}")

        fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        if fps <= 1.0 or fps > 120.0:
            fps = 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        raw_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
        raw_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)

        # Downscale oversized 4K+ frames proportionally in low_memory_mode (~9x less per-frame RAM)
        resize_dims: tuple[int, int] | None = None
        width, height = raw_w, raw_h
        if self.low_memory_mode and max(raw_w, raw_h) > 1280:
            scale = 1280.0 / float(max(raw_w, raw_h))
            width = max(2, int(round(raw_w * scale)) // 2 * 2)
            height = max(2, int(round(raw_h * scale)) // 2 * 2)
            resize_dims = (width, height)

        if hasattr(self.detector, "reset_tracker"):
            self.detector.reset_tracker()
        if hasattr(self.helmet_classifier, "reset_history"):
            self.helmet_classifier.reset_history()

        label_name = source_name or (f"camera_{source}" if isinstance(source, int) else Path(str(source)).name)
        src_type = "stream" if isinstance(source, int) or str(source).startswith(("rtsp://", "http://")) else "video"
        location = str(self.config.get("project", {}).get("source_location", ""))
        source_id = self.database.add_source(
            name=label_name,
            source_type=src_type,
            location=location,
            fps=fps,
            frame_count=total_frames if total_frames > 0 else None,
            is_synthetic=is_synthetic,
        )

        evidence_mgr = EvidenceManager(
            evidence_dir=self.evidence_dir,
            save_video_clips=self.save_video_clips,
            clip_seconds=self.clip_seconds,
            retention_days=self.retention_days,
            fps=fps / self.frame_stride,
        )

        out_video_path: str | None = None
        writer = None
        if save_annotated_video:
            exports_dir = resolve_path(self.config.get("evidence", {}).get("exports_directory", "exports/"))
            exports_dir.mkdir(parents=True, exist_ok=True)
            out_file = exports_dir / f"annotated_{Path(label_name).stem}_{int(time.time())}.mp4"
            writer = cv2.VideoWriter(
                str(out_file),
                cv2.VideoWriter_fourcc(*"mp4v"),
                max(1.0, fps / self.frame_stride),
                (width, height),
            )
            out_video_path = str(out_file)

        events: list[ViolationCandidate] = []
        seen_tracks: dict[int, tuple[str, int]] = {}
        frames_read = 0
        frames_processed = 0
        peak_ram = get_process_memory_mb()
        t0 = time.perf_counter()

        try:
            while True:
                if stop_check and stop_check():
                    break
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                frames_read += 1
                if max_frames is not None and frames_read > max_frames:
                    break
                if (frames_read - 1) % self.frame_stride != 0:
                    continue

                if resize_dims is not None:
                    frame = cv2.resize(frame, resize_dims, interpolation=cv2.INTER_AREA)

                frames_processed += 1
                timestamp_s = frames_read / fps
                detections = self.detector.detect_and_track(frame, tracker_cfg=self.tracker_cfg, persist=True)
                tracks = self.track_manager.update(detections, frames_read, timestamp_s)

                motorcycles = [d for d in detections if d.class_name == "motorcycle"]
                people = [d for d in detections if d.class_name == PERSON_CLASS]
                other_vehicles = [
                    d for d in detections if d.class_name in VEHICLE_CLASSES and d.class_name != "motorcycle"
                ]

                associations = self.rider_associator.associate(motorcycles, people)
                assoc_by_bike = {a.motorcycle_track_id: a for a in associations}
                people_by_tid = {p.track_id: p for p in people if p.track_id >= 0}

                # Keep `frame` unmodified for CV inference; draw overlays only on `annotated`
                annotated = frame.copy()
                self._draw_detections(annotated, detections)

                # Track persistence & speed for all vehicles
                for veh in motorcycles + other_vehicles:
                    if veh.track_id < 0:
                        continue
                    tstate = tracks.get(veh.track_id)
                    if tstate:
                        seen_tracks[veh.track_id] = (veh.class_name, tstate.hits)
                    foot = tstate.smoothed_foot if (tstate and tstate.smoothed_foot) else (
                        (veh.box[0] + veh.box[2]) / 2.0,
                        veh.box[3],
                    )
                    spd = self.speed_estimator.estimate(veh.track_id, foot, timestamp_s)
                    if spd.status == "calibrated" and spd.speed_kmh is not None:
                        self.database.add_speed_measurement(
                            source_id, veh.track_id, spd.speed_kmh, spd.status, spd.distance_metres, spd.elapsed_seconds
                        )
                        cv2.putText(
                            annotated,
                            f"{spd.speed_kmh:.1f} km/h",
                            (int(veh.box[0]), min(height - 10, int(veh.box[3]) + 18)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.5,
                            (255, 220, 0),
                            2,
                        )

                    # Scoped plate localization + OCR voting; skip once settled, throttle non-motorcycle checks
                    should_check_plate = (
                        self.plate_detector.available
                        and self.ocr_backend.available
                        and not self.plate_voter.is_settled(veh.track_id)
                        and (veh.class_name == "motorcycle" or frames_processed % 3 == 1)
                    )
                    if should_check_plate:
                        plate_cand = self.plate_detector.detect_near_vehicle(frame, veh.box, veh.track_id)
                        min_veh_plate_conf = self.plate_detector.confidence if veh.class_name == "motorcycle" else max(0.45, self.plate_detector.confidence)
                        if plate_cand is not None and plate_cand.confidence >= min_veh_plate_conf:
                            px1, py1, px2, py2 = map(int, plate_cand.box)
                            cv2.rectangle(annotated, (px1, py1), (px2, py2), (255, 165, 0), 2)
                            ocr_res = self.ocr_backend.read_plate(plate_cand.crop)
                            if ocr_res is not None:
                                self.plate_voter.add_read(veh.track_id, ocr_res)
                                self.database.add_ocr_read(
                                    source_id,
                                    veh.track_id,
                                    ocr_res.raw_text,
                                    ocr_res.normalized_text,
                                    ocr_res.confidence,
                                    ocr_res.is_valid_format,
                                )
                            best_veh_plate = self.plate_voter.get_best_plate(veh.track_id)
                            if best_veh_plate.get("status") == "verified":
                                plate_lbl = best_veh_plate.get("plate_text")
                                cv2.putText(
                                    annotated,
                                    f"PLATE: {plate_lbl}",
                                    (px1, max(20, py1 - 6)),
                                    cv2.FONT_HERSHEY_SIMPLEX,
                                    0.48,
                                    (255, 165, 0),
                                    2,
                                )

                # Motorcycle-specific safety rules
                for bike in motorcycles:
                    tid = bike.track_id
                    if tid < 0:
                        continue
                    assoc = assoc_by_bike.get(tid)
                    rider_ids = assoc.rider_track_ids if assoc else []
                    rider_count = assoc.rider_count if assoc else 0
                    assoc_status = assoc.status if assoc else "unknown"
                    assoc_conf = assoc.association_confidence if assoc else 0.0

                    # Secondary zoomed ROI pass recovers overlapping riders occluded in full-frame NMS
                    roi_people: list[Detection] = []
                    if hasattr(self.detector, "detect_people_in_motorcycle_roi") and len(motorcycles) <= 4:
                        roi_people = self.detector.detect_people_in_motorcycle_roi(frame, bike.box)
                        if len(roi_people) > rider_count:
                            rider_count = len(roi_people)
                            assoc_status = "confirmed"
                            roi_conf = sum(p.confidence for p in roi_people) / len(roi_people)
                            assoc_conf = max(assoc_conf, roi_conf)

                    if rider_count >= 2:
                        cv2.putText(
                            annotated,
                            f"RIDERS: {rider_count}",
                            (int(bike.box[0]), min(height - 10, int(bike.box[3]) + 36)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.55,
                            (0, 140, 255) if rider_count < 3 else (0, 0, 255),
                            2,
                        )

                    helmet_statuses: list[tuple[str, float]] = []
                    rider_boxes_for_helmet: list[tuple[int, list[float]]] = [
                        (r_tid, people_by_tid[r_tid].box)
                        for r_tid in rider_ids
                        if r_tid in people_by_tid
                    ]
                    if not rider_boxes_for_helmet and roi_people:
                        rider_boxes_for_helmet = [
                            (-(tid * 100 + idx), rp.box) for idx, rp in enumerate(roi_people, start=1)
                        ]

                    for r_tid, r_box in rider_boxes_for_helmet:
                        cached_pred = (
                            self.helmet_classifier.get_cached_verdict(r_tid)
                            if hasattr(self.helmet_classifier, "get_cached_verdict")
                            else None
                        )
                        if cached_pred is not None and frames_processed % 4 != 0:
                            h_pred = cached_pred
                        else:
                            h_pred = self.helmet_classifier.classify_person(frame, r_box, r_tid)
                        helmet_statuses.append((h_pred.status, h_pred.confidence))
                        if h_pred.status in ("no_helmet", "helmet"):
                            rx1, ry1 = int(r_box[0]), int(r_box[1])
                            h_color = (0, 0, 255) if h_pred.status == "no_helmet" else (0, 220, 100)
                            cv2.putText(
                                annotated,
                                f"{h_pred.status.upper()} ({h_pred.confidence:.2f})",
                                (rx1, max(20, ry1 - 24)),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.50,
                                h_color,
                                2,
                            )

                    plate_info = self.plate_voter.get_best_plate(tid)
                    if plate_info.get("status") == "verified":
                        self.database.backfill_violation_plate(
                            source_id,
                            tid,
                            str(plate_info["plate_text"]),
                            float(plate_info["confidence"]),
                        )
                        for prev_ev in events:
                            if prev_ev.motorcycle_track_id == tid and not prev_ev.plate_text:
                                prev_ev.plate_text = str(plate_info["plate_text"])
                                prev_ev.ocr_confidence = float(plate_info["confidence"])

                    tstate = tracks.get(tid)
                    foot = tstate.smoothed_foot if (tstate and tstate.smoothed_foot) else (
                        (bike.box[0] + bike.box[2]) / 2.0,
                        bike.box[3],
                    )
                    spd = self.speed_estimator.estimate(tid, foot, timestamp_s)

                    new_events = self.violation_engine.evaluate_motorcycle(
                        source_name=label_name,
                        track_id=tid,
                        timestamp_s=timestamp_s,
                        rider_count=rider_count,
                        association_status=assoc_status,
                        association_confidence=assoc_conf,
                        helmet_statuses=helmet_statuses,
                        plate_info=plate_info,
                        speed_kmh=spd.speed_kmh,
                        calibration_status=spd.status,
                        detector_confidence=bike.confidence,
                        is_synthetic=is_synthetic,
                    )

                    for ev in new_events:
                        banner = f"CANDIDATE {ev.violation_type} | Bike ID:{tid} | Review Required"
                        img_path, clip_path = evidence_mgr.save_snapshot(
                            annotated, ev.violation_type, tid, banner_text=banner
                        )
                        ev.evidence_path = img_path
                        ev.clip_path = clip_path
                        self.database.add_violation(
                            source_id=source_id,
                            source_name=ev.source_name,
                            timestamp=ev.timestamp,
                            motorcycle_track_id=ev.motorcycle_track_id,
                            violation_type=ev.violation_type,
                            rider_count=ev.rider_count,
                            helmet_status=ev.helmet_status,
                            plate_text=ev.plate_text,
                            ocr_confidence=ev.ocr_confidence,
                            speed_kmh=ev.speed_kmh,
                            calibration_status=ev.calibration_status,
                            model_confidence=ev.model_confidence,
                            evidence_path=ev.evidence_path,
                            clip_path=ev.clip_path,
                            review_status=ev.review_status,
                            notes=ev.notes,
                            is_synthetic=ev.is_synthetic,
                        )
                        events.append(ev)

                evidence_mgr.push_frame(annotated)
                if writer is not None:
                    writer.write(annotated)

                if frame_callback is not None:
                    frame_callback(annotated, frames_read)

                if progress_callback is not None:
                    frac = min(1.0, frames_read / total_frames) if total_frames > 0 else 0.0
                    elapsed = max(1e-6, time.perf_counter() - t0)
                    progress_callback(
                        frac,
                        {
                            "frames_read": frames_read,
                            "frames_processed": frames_processed,
                            "fps": round(frames_processed / elapsed, 2),
                            "events": len(events),
                        },
                    )

                if self.low_memory_mode and frames_processed % 20 == 0:
                    ram = get_process_memory_mb()
                    if ram is not None and (peak_ram is None or ram > peak_ram):
                        peak_ram = ram
                    gc.collect()
                del frame, annotated, detections
        finally:
            cap.release()
            if writer is not None:
                writer.release()
            if seen_tracks:
                self.database.upsert_tracks_batch(
                    source_id,
                    [(tid, cls_name, hits) for tid, (cls_name, hits) in seen_tracks.items()],
                )
            try:
                import torch  # type: ignore

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

        elapsed_total = max(1e-6, time.perf_counter() - t0)
        avg_fps = round(frames_processed / elapsed_total, 2)
        final_ram = get_process_memory_mb()
        if final_ram is not None and (peak_ram is None or final_ram > peak_ram):
            peak_ram = final_ram

        models_cfg = self.config.get("models", {})
        self.database.add_model_run(
            run_name=label_name,
            vehicle_model=str(self.detector.model_source),
            helmet_model=str(models_cfg.get("helmet", "missing")) if self.helmet_classifier.available else "disabled (missing)",
            plate_model=str(models_cfg.get("plate", "missing")) if self.plate_detector.available else "disabled (missing)",
            device=self.detector.device,
            image_size=self.detector.imgsz,
            frame_stride=self.frame_stride,
            frames_processed=frames_processed,
            elapsed_seconds=round(elapsed_total, 2),
            avg_fps=avg_fps,
            peak_ram_mb=peak_ram,
        )

        return ProcessingSummary(
            source_id=source_id,
            source_name=label_name,
            frames_read=frames_read,
            frames_processed=frames_processed,
            elapsed_seconds=round(elapsed_total, 2),
            avg_fps=avg_fps,
            peak_ram_mb=peak_ram,
            output_video_path=out_video_path,
            events=events,
            warnings=self.warnings,
            is_synthetic=is_synthetic,
        )

    @staticmethod
    def _draw_detections(frame: np.ndarray, detections: list[Detection]) -> None:
        for det in detections:
            x1, y1, x2, y2 = map(int, det.box)
            color = (40, 200, 90) if det.class_name != "motorcycle" else (0, 175, 255)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            label = f"{det.class_name} ID:{det.track_id} ({det.confidence:.2f})"
            cv2.putText(
                frame,
                label,
                (x1, max(20, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                color,
                2,
            )
