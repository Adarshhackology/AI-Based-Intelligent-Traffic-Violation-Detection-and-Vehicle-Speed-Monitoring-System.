"""Modular rider-to-motorcycle association with geometric and temporal consistency."""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Any

from src.detector import Detection


@dataclass
class RiderAssociationResult:
    motorcycle_track_id: int
    rider_track_ids: list[int]
    rider_count: int
    association_confidence: float
    status: str  # "confirmed" | "unknown"

    def to_dict(self) -> dict[str, Any]:
        return {
            "motorcycle_track_id": self.motorcycle_track_id,
            "rider_track_ids": self.rider_track_ids,
            "rider_count": self.rider_count,
            "association_confidence": round(self.association_confidence, 3),
            "status": self.status,
        }


def _box_iou(a: list[float], b: list[float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / (area_a + area_b - inter)


def score_person_on_motorcycle(
    person_box: list[float],
    bike_box: list[float],
    hip_y_ratio: float = 0.65,
    max_horizontal_ratio: float = 1.35,
) -> float:
    """Compute geometric association confidence in [0, 1] between a person and motorcycle."""
    px1, py1, px2, py2 = person_box
    bx1, by1, bx2, by2 = bike_box
    bike_w = max(1.0, bx2 - bx1)
    bike_h = max(1.0, by2 - by1)
    person_h = max(1.0, py2 - py1)

    p_cx = (px1 + px2) / 2.0
    b_cx = (bx1 + bx2) / 2.0
    hip_y = py1 + hip_y_ratio * person_h

    # Horizontal proximity relative to motorcycle width
    horiz_dist_ratio = abs(p_cx - b_cx) / bike_w
    if horiz_dist_ratio > max_horizontal_ratio:
        return 0.0
    horiz_score = max(0.0, 1.0 - (horiz_dist_ratio / max_horizontal_ratio))

    # Rider's hip / lower torso should sit inside or slightly above the bike's vertical span
    y_min = by1 - 0.35 * bike_h
    y_max = by2 + 0.15 * bike_h
    if not (y_min <= hip_y <= y_max):
        return 0.0
    b_cy = (by1 + by2) / 2.0
    vert_dist = abs(hip_y - b_cy) / max(1.0, (y_max - y_min) / 2.0)
    vert_score = max(0.0, 1.0 - min(1.0, vert_dist * 0.7))

    iou = _box_iou(person_box, bike_box)
    iou_score = min(1.0, iou * 2.5)

    score = 0.45 * horiz_score + 0.35 * vert_score + 0.20 * iou_score
    return float(max(0.0, min(1.0, score)))


class RiderAssociator:
    """Associates tracked people with tracked motorcycles across multiple frames."""

    def __init__(
        self,
        min_consistency_frames: int = 3,
        min_confidence: float = 0.50,
        hip_y_ratio: float = 0.65,
        max_horizontal_ratio: float = 1.35,
        window_size: int = 10,
    ):
        self.min_consistency_frames = min_consistency_frames
        self.min_confidence = min_confidence
        self.hip_y_ratio = hip_y_ratio
        self.max_horizontal_ratio = max_horizontal_ratio
        self.window_size = window_size
        # pair (person_tid, bike_tid) -> recent frame scores
        self._pair_history: dict[tuple[int, int], deque[float]] = defaultdict(
            lambda: deque(maxlen=self.window_size)
        )
        # Keep track of active pairs observed in last frame to decay absent ones
        self._seen_pairs_last_step: set[tuple[int, int]] = set()

    def associate(
        self,
        motorcycles: list[Detection],
        people: list[Detection],
    ) -> list[RiderAssociationResult]:
        """Assign each person to at most one best motorcycle and verify consistency."""
        current_pairs: set[tuple[int, int]] = set()
        bike_candidates: dict[int, list[tuple[int, float]]] = {
            m.track_id: [] for m in motorcycles if m.track_id >= 0
        }

        # Best single-frame motorcycle match per person (prevents double-counting across bikes)
        for person in people:
            if person.track_id < 0:
                continue
            scored: list[tuple[int, float]] = []
            for bike in motorcycles:
                if bike.track_id < 0:
                    continue
                sc = score_person_on_motorcycle(
                    person.box,
                    bike.box,
                    hip_y_ratio=self.hip_y_ratio,
                    max_horizontal_ratio=self.max_horizontal_ratio,
                )
                if sc > 0.0:
                    scored.append((bike.track_id, sc))

            if not scored:
                continue

            scored.sort(key=lambda x: x[1], reverse=True)
            best_bike_id, best_score = scored[0]

            # Ambiguity check: if two motorcycles tie closely, lower confidence
            if len(scored) > 1 and (best_score - scored[1][1]) < 0.12:
                best_score *= 0.65

            pair = (person.track_id, best_bike_id)
            current_pairs.add(pair)
            self._pair_history[pair].append(best_score)

            hist = self._pair_history[pair]
            avg_score = sum(hist) / len(hist)
            if len(hist) >= self.min_consistency_frames and avg_score >= self.min_confidence:
                bike_candidates[best_bike_id].append((person.track_id, avg_score))

        # Decay pairs not observed this frame
        for pair in list(self._seen_pairs_last_step - current_pairs):
            if pair in self._pair_history:
                self._pair_history[pair].append(0.0)
                if sum(self._pair_history[pair]) == 0.0:
                    del self._pair_history[pair]
        self._seen_pairs_last_step = current_pairs

        results: list[RiderAssociationResult] = []
        for bike in motorcycles:
            tid = bike.track_id
            if tid < 0:
                continue
            matched = bike_candidates.get(tid, [])
            if matched:
                rider_ids = sorted({pid for pid, _ in matched})
                avg_conf = sum(sc for _, sc in matched) / len(matched)
                results.append(
                    RiderAssociationResult(
                        motorcycle_track_id=tid,
                        rider_track_ids=rider_ids,
                        rider_count=len(rider_ids),
                        association_confidence=avg_conf,
                        status="confirmed",
                    )
                )
            else:
                results.append(
                    RiderAssociationResult(
                        motorcycle_track_id=tid,
                        rider_track_ids=[],
                        rider_count=0,
                        association_confidence=0.0,
                        status="unknown",
                    )
                )
        return results
