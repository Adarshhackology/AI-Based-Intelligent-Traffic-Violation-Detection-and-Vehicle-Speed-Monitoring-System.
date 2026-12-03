"""Number-plate localization scoped to the rear/lower region of tracked vehicles."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from src.utils import logger, resolve_device, resolve_path


@dataclass
class PlateCandidate:
    box: list[float]  # Full-frame [x1, y1, x2, y2]
    crop: np.ndarray
    confidence: float
    vehicle_track_id: int


class PlateDetector:
    """Detects number plates inside/near a tracked motorcycle or vehicle bounding box."""

    def __init__(
        self,
        model_path: str | None = "models/plate_best.pt",
        confidence: float = 0.35,
        device: str = "auto",
        backend_model: Any | None = None,
    ):
        self.confidence = float(confidence)
        self.device, _ = resolve_device(device)
        self.warning: str | None = None
        self.model = backend_model

        if self.model is None and model_path:
            resolved = resolve_path(model_path)
            if resolved.exists():
                try:
                    from ultralytics import YOLO  # type: ignore

                    self.model = YOLO(str(resolved))
                except Exception as exc:
                    self.warning = f"Failed loading plate model '{resolved}': {exc}"
                    logger.warning(self.warning)
            else:
                self.warning = (
                    f"Plate detector weights not found at {resolved}; "
                    "number-plate detection disabled."
                )
                logger.warning(self.warning)

    @property
    def available(self) -> bool:
        return self.model is not None

    def detect_near_vehicle(
        self,
        frame: np.ndarray,
        vehicle_box: list[float],
        vehicle_track_id: int,
    ) -> PlateCandidate | None:
        """Crop padded rear/lower vehicle ROI and return best plate candidate if available."""
        if not self.available or frame is None or frame.size == 0:
            return None

        h, w = frame.shape[:2]
        vx1, vy1, vx2, vy2 = vehicle_box
        vw = max(1.0, vx2 - vx1)
        vh = max(1.0, vy2 - vy1)

        # Expand slightly and cover lower 85% where rear or front mudguard plates sit
        rx1 = max(0, int(vx1 - 0.14 * vw))
        rx2 = min(w, int(vx2 + 0.14 * vw))
        ry1 = max(0, int(vy1 + 0.15 * vh))
        ry2 = min(h, int(vy2 + 0.14 * vh))

        if rx2 <= rx1 or ry2 <= ry1:
            return None
        roi = frame[ry1:ry2, rx1:rx2]

        # Support injected callable mock for unit testing
        if callable(self.model) and not hasattr(self.model, "predict"):
            pred = self.model(roi)
            if pred is None:
                return None
            px1, py1, px2, py2, conf = pred
            crop = roi[max(0, int(py1)):int(py2), max(0, int(px1)):int(px2)]
            if crop.size == 0 or conf < self.confidence:
                return None
            return PlateCandidate(
                box=[rx1 + px1, ry1 + py1, rx1 + px2, ry1 + py2],
                crop=crop,
                confidence=float(conf),
                vehicle_track_id=vehicle_track_id,
            )

        res = self.model.predict(
            roi,
            conf=self.confidence,
            imgsz=480,
            device=self.device,
            verbose=False,
        )[0]
        boxes = getattr(res, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return None

        best_box = max(boxes, key=lambda b: float(b.conf[0]))
        conf = float(best_box.conf[0])
        if conf < self.confidence:
            return None

        bx1, by1, bx2, by2 = map(int, best_box.xyxy[0].cpu().numpy().tolist())
        bx1, by1 = max(0, bx1), max(0, by1)
        bx2, by2 = min(roi.shape[1], bx2), min(roi.shape[0], by2)
        if bx2 <= bx1 or by2 <= by1:
            return None

        crop = roi[by1:by2, bx1:bx2]
        return PlateCandidate(
            box=[float(rx1 + bx1), float(ry1 + by1), float(rx1 + bx2), float(ry1 + by2)],
            crop=crop,
            confidence=conf,
            vehicle_track_id=vehicle_track_id,
        )
