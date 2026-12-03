"""Multi-frame violation verification, duplicate suppression, and candidate event generation."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any


@dataclass
class ViolationCandidate:
    timestamp: str
    source_name: str
    motorcycle_track_id: int
    violation_type: str  # "NO_HELMET" | "TRIPLE_RIDING" | "OVERSPEED"
    rider_count: int
    helmet_status: str
    plate_text: str | None
    ocr_confidence: float | None
    speed_kmh: float | None
    calibration_status: str
    model_confidence: float
    review_status: str = "PENDING_REVIEW"
    notes: str = ""
    evidence_path: str | None = None
    clip_path: str | None = None
    is_synthetic: bool = False
    extra: dict[str, Any] = field(default_factory=dict)


class ViolationEngine:
    """Verifies candidate violations over multiple frames and suppresses duplicates."""

    def __init__(
        self,
        triple_riding_frames: int = 5,
        no_helmet_frames: int = 5,
        overspeed_frames: int = 4,
        speed_limit_kmh: float = 50.0,
        dedup_cooldown_seconds: float = 15.0,
    ):
        self.triple_riding_frames = int(triple_riding_frames)
        self.no_helmet_frames = int(no_helmet_frames)
        self.overspeed_frames = int(overspeed_frames)
        self.speed_limit_kmh = float(speed_limit_kmh)
        self.dedup_cooldown_seconds = float(dedup_cooldown_seconds)

        self._streaks: dict[tuple[int, str], int] = defaultdict(int)
        self._last_logged: dict[tuple[int, str], float] = {}

    def _can_emit(self, track_id: int, vtype: str, timestamp_s: float) -> bool:
        last_ts = self._last_logged.get((track_id, vtype))
        if last_ts is not None and (timestamp_s - last_ts) < self.dedup_cooldown_seconds:
            return False
        return True

    def _update_streak(
        self,
        track_id: int,
        vtype: str,
        condition: bool,
        required_frames: int,
        timestamp_s: float,
    ) -> bool:
        key = (track_id, vtype)
        if condition:
            self._streaks[key] += 1
        else:
            self._streaks[key] = 0
            return False

        if self._streaks[key] >= required_frames and self._can_emit(track_id, vtype, timestamp_s):
            self._last_logged[key] = timestamp_s
            self._streaks[key] = 0
            return True
        return False

    def evaluate_motorcycle(
        self,
        *,
        source_name: str,
        track_id: int,
        timestamp_s: float,
        rider_count: int,
        association_status: str,
        association_confidence: float,
        helmet_statuses: list[tuple[str, float]],
        plate_info: dict[str, Any] | None,
        speed_kmh: float | None,
        calibration_status: str,
        detector_confidence: float,
        is_synthetic: bool = False,
    ) -> list[ViolationCandidate]:
        """Evaluate all violation rules for a single tracked motorcycle on this frame."""
        events: list[ViolationCandidate] = []
        now_iso = datetime.now().isoformat(timespec="seconds")

        plate_text: str | None = None
        ocr_conf: float | None = None
        if plate_info and plate_info.get("status") == "verified":
            plate_text = plate_info.get("plate_text")
            ocr_conf = plate_info.get("confidence")

        # Summarized helmet state across associated riders
        no_helmet_confs = [c for s, c in helmet_statuses if s == "no_helmet"]
        helmet_summary = (
            "no_helmet"
            if no_helmet_confs
            else ("helmet" if any(s == "helmet" for s, _ in helmet_statuses) else "uncertain")
        )

        # 1. Triple riding (only when association is confirmed and >= 3 riders)
        triple_cond = association_status == "confirmed" and rider_count >= 3
        if self._update_streak(
            track_id, "TRIPLE_RIDING", triple_cond, self.triple_riding_frames, timestamp_s
        ):
            extra_note = " + NO_HELMET observed" if helmet_summary == "no_helmet" else ""
            events.append(
                ViolationCandidate(
                    timestamp=now_iso,
                    source_name=source_name,
                    motorcycle_track_id=track_id,
                    violation_type="TRIPLE_RIDING",
                    rider_count=rider_count,
                    helmet_status=helmet_summary,
                    plate_text=plate_text,
                    ocr_confidence=ocr_conf,
                    speed_kmh=speed_kmh if calibration_status == "calibrated" else None,
                    calibration_status=calibration_status,
                    model_confidence=round(min(detector_confidence, association_confidence), 3),
                    notes=f"Candidate triple riding ({rider_count} riders){extra_note}. Human review required.",
                    is_synthetic=is_synthetic,
                )
            )

        # 2. No helmet (never emitted from uncertain or single-frame blur)
        no_helmet_cond = len(no_helmet_confs) > 0
        if self._update_streak(
            track_id, "NO_HELMET", no_helmet_cond, self.no_helmet_frames, timestamp_s
        ):
            extra_note = f" + TRIPLE_RIDING ({rider_count} riders)" if rider_count >= 3 else ""
            events.append(
                ViolationCandidate(
                    timestamp=now_iso,
                    source_name=source_name,
                    motorcycle_track_id=track_id,
                    violation_type="NO_HELMET",
                    rider_count=rider_count,
                    helmet_status="no_helmet",
                    plate_text=plate_text,
                    ocr_confidence=ocr_conf,
                    speed_kmh=speed_kmh if calibration_status == "calibrated" else None,
                    calibration_status=calibration_status,
                    model_confidence=round(max(no_helmet_confs), 3),
                    notes=f"Candidate no-helmet detection across consecutive frames{extra_note}. Human review required.",
                    is_synthetic=is_synthetic,
                )
            )

        # 3. Overspeed (only when camera calibration is valid)
        overspeed_cond = (
            calibration_status == "calibrated"
            and speed_kmh is not None
            and speed_kmh > self.speed_limit_kmh
        )
        if self._update_streak(
            track_id, "OVERSPEED", overspeed_cond, self.overspeed_frames, timestamp_s
        ):
            events.append(
                ViolationCandidate(
                    timestamp=now_iso,
                    source_name=source_name,
                    motorcycle_track_id=track_id,
                    violation_type="OVERSPEED",
                    rider_count=rider_count,
                    helmet_status=helmet_summary,
                    plate_text=plate_text,
                    ocr_confidence=ocr_conf,
                    speed_kmh=speed_kmh,
                    calibration_status=calibration_status,
                    model_confidence=round(detector_confidence, 3),
                    notes=f"Calibrated speed {speed_kmh} km/h exceeded limit {self.speed_limit_kmh} km/h.",
                    is_synthetic=is_synthetic,
                )
            )

        return events
