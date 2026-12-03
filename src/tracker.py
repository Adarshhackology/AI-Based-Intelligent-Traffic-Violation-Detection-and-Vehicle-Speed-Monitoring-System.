"""Persistent multi-object track history, smoothing, and stale track expiration."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

from src.detector import Detection


@dataclass
class TrackState:
    track_id: int
    class_name: str
    history_limit: int = 60
    positions: deque[tuple[float, float]] = field(default_factory=deque)
    boxes: deque[list[float]] = field(default_factory=deque)
    timestamps: deque[float] = field(default_factory=deque)
    smoothed_foot: tuple[float, float] | None = None
    last_seen_frame: int = 0
    last_seen_time: float = 0.0
    hits: int = 0

    def update(
        self,
        box: list[float],
        frame_index: int,
        timestamp_s: float,
        alpha: float = 0.4,
    ) -> None:
        if len(self.positions) >= self.history_limit:
            self.positions.popleft()
            self.boxes.popleft()
            self.timestamps.popleft()

        foot_x = (box[0] + box[2]) / 2.0
        foot_y = box[3]
        if self.smoothed_foot is None:
            sx, sy = foot_x, foot_y
        else:
            sx = alpha * foot_x + (1.0 - alpha) * self.smoothed_foot[0]
            sy = alpha * foot_y + (1.0 - alpha) * self.smoothed_foot[1]

        self.smoothed_foot = (sx, sy)
        self.positions.append((sx, sy))
        self.boxes.append(list(box))
        self.timestamps.append(float(timestamp_s))
        self.last_seen_frame = frame_index
        self.last_seen_time = float(timestamp_s)
        self.hits += 1


class TrackManager:
    """Maintains persistent track histories and expires stale tracks."""

    def __init__(
        self,
        max_history_frames: int = 60,
        stale_track_seconds: float = 3.0,
        smooth_alpha: float = 0.4,
    ):
        self.max_history_frames = max_history_frames
        self.stale_track_seconds = stale_track_seconds
        self.smooth_alpha = smooth_alpha
        self.tracks: dict[int, TrackState] = {}

    def update(
        self,
        detections: list[Detection],
        frame_index: int,
        timestamp_s: float,
    ) -> dict[int, TrackState]:
        """Update track states from current frame detections and prune stale IDs."""
        for det in detections:
            if det.track_id < 0:
                continue
            state = self.tracks.get(det.track_id)
            if state is None:
                state = TrackState(
                    track_id=det.track_id,
                    class_name=det.class_name,
                    history_limit=self.max_history_frames,
                )
                self.tracks[det.track_id] = state
            state.update(det.box, frame_index, timestamp_s, alpha=self.smooth_alpha)

        expired = [
            tid
            for tid, state in self.tracks.items()
            if (timestamp_s - state.last_seen_time) > self.stale_track_seconds
        ]
        for tid in expired:
            del self.tracks[tid]

        return self.tracks

    def get_track(self, track_id: int) -> TrackState | None:
        return self.tracks.get(track_id)
