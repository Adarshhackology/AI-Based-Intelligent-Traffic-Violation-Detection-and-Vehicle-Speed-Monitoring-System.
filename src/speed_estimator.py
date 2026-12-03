"""Fixed-camera road-plane homography speed estimator with validation metrics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np


@dataclass
class SpeedEstimate:
    speed_kmh: float | None
    status: str  # "calibrated" | "uncalibrated" | "insufficient_history" | "rejected_jump" | "invalid_timestamp"
    distance_metres: float | None = None
    elapsed_seconds: float | None = None


def evaluate_speed_errors(
    ground_truth_kmh: list[float],
    predicted_kmh: list[float],
) -> dict[str, float]:
    """Compute MAE and RMSE against measured ground-truth speeds."""
    if not ground_truth_kmh or len(ground_truth_kmh) != len(predicted_kmh):
        return {"count": 0, "mae_kmh": 0.0, "rmse_kmh": 0.0}
    errs = [abs(gt - pred) for gt, pred in zip(ground_truth_kmh, predicted_kmh)]
    mae = sum(errs) / len(errs)
    rmse = float(np.sqrt(np.mean([e * e for e in errs])))
    return {"count": len(errs), "mae_kmh": round(mae, 3), "rmse_kmh": round(rmse, 3)}


class SpeedEstimator:
    """Computes physical vehicle speed only when calibrated with 4 road-plane correspondences."""

    def __init__(
        self,
        image_points: list[list[float]] | None = None,
        world_points: list[list[float]] | None = None,
        enabled: bool = False,
        calibrated: bool = False,
        max_plausible_kmh: float = 180.0,
        max_jump_metres: float = 15.0,
    ):
        self.enabled = bool(enabled)
        self.calibrated = bool(calibrated)
        self.max_plausible_kmh = float(max_plausible_kmh)
        self.max_jump_metres = float(max_jump_metres)
        self.H: np.ndarray | None = None
        self._previous: dict[int, tuple[np.ndarray, float]] = {}

        if (
            self.enabled
            and self.calibrated
            and image_points
            and world_points
            and len(image_points) == 4
            and len(world_points) == 4
        ):
            src = np.asarray(image_points, dtype=np.float32)
            dst = np.asarray(world_points, dtype=np.float32)
            H, _ = cv2.findHomography(src, dst)
            if H is not None and np.all(np.isfinite(H)):
                self.H = H

    @property
    def is_calibrated(self) -> bool:
        return self.H is not None

    def project_point(self, image_point: tuple[float, float]) -> np.ndarray | None:
        if self.H is None:
            return None
        pt = np.array([[[float(image_point[0]), float(image_point[1])]]], dtype=np.float32)
        world = cv2.perspectiveTransform(pt, self.H)[0, 0]
        if not np.all(np.isfinite(world)):
            return None
        return world

    def estimate(
        self,
        track_id: int,
        foot_point: tuple[float, float],
        timestamp_seconds: float,
    ) -> SpeedEstimate:
        """Estimate speed in km/h from bottom-centre displacement over valid elapsed time."""
        if not self.is_calibrated:
            return SpeedEstimate(speed_kmh=None, status="uncalibrated")

        world = self.project_point(foot_point)
        if world is None:
            return SpeedEstimate(speed_kmh=None, status="uncalibrated")

        tid = int(track_id)
        ts = float(timestamp_seconds)
        prev = self._previous.get(tid)
        if prev is None:
            self._previous[tid] = (world, ts)
            return SpeedEstimate(speed_kmh=None, status="insufficient_history")

        old_world, old_ts = prev
        dt = ts - old_ts
        if dt <= 0.0 or dt > 3.0:
            self._previous[tid] = (world, ts)
            return SpeedEstimate(speed_kmh=None, status="invalid_timestamp")

        dist_m = float(np.linalg.norm(world - old_world))
        if dist_m > self.max_jump_metres:
            # Reject implausible tracking jump / ID switch
            self._previous[tid] = (world, ts)
            return SpeedEstimate(
                speed_kmh=None,
                status="rejected_jump",
                distance_metres=dist_m,
                elapsed_seconds=dt,
            )

        speed_kmh = (dist_m / dt) * 3.6
        if speed_kmh > self.max_plausible_kmh:
            self._previous[tid] = (world, ts)
            return SpeedEstimate(
                speed_kmh=None,
                status="rejected_jump",
                distance_metres=dist_m,
                elapsed_seconds=dt,
            )

        self._previous[tid] = (world, ts)
        return SpeedEstimate(
            speed_kmh=round(speed_kmh, 2),
            status="calibrated",
            distance_metres=round(dist_m, 3),
            elapsed_seconds=round(dt, 4),
        )
