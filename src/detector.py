"""Vehicle, motorcycle, and person detector built around Ultralytics YOLO11."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.utils import logger, resolve_device, resolve_path

VEHICLE_CLASSES = {"motorcycle", "bicycle", "car", "bus", "truck"}
PERSON_CLASS = "person"


@dataclass
class Detection:
    box: list[float]  # [x1, y1, x2, y2]
    class_name: str
    confidence: float
    track_id: int = -1
    class_id: int = -1


class VehicleDetector:
    """Wrapper around Ultralytics YOLO11 with class-name normalization and safe fallbacks."""

    def __init__(self, config: dict[str, Any]):
        self.config = config
        models_cfg = config.get("models", {})
        det_cfg = config.get("detection", {})
        rt_cfg = config.get("runtime", {})

        self.confidence = float(det_cfg.get("confidence", 0.35))
        self.iou_threshold = float(det_cfg.get("iou_threshold", 0.45))
        self.imgsz = int(rt_cfg.get("image_size", det_cfg.get("image_size", 512)))
        if rt_cfg.get("low_memory_mode", True) and self.imgsz > 512:
            self.imgsz = 512

        self.class_aliases: dict[str, str] = {
            str(k).lower(): str(v).lower()
            for k, v in det_cfg.get("class_aliases", {}).items()
        }
        self.device, device_warn = resolve_device(str(rt_cfg.get("device", "auto")))
        self.warnings: list[str] = []
        if device_warn:
            self.warnings.append(device_warn)
            logger.warning(device_warn)

        self.model = None
        self.model_source = "unavailable"
        self.using_fallback = False

        primary_path = resolve_path(models_cfg.get("vehicle", "models/vehicle_best.pt"))
        fallback_name = str(models_cfg.get("fallback_vehicle", "yolo11n.pt"))

        try:
            from ultralytics import YOLO  # type: ignore

            if primary_path.exists():
                self.model = YOLO(str(primary_path))
                self.model_source = str(primary_path)
            else:
                self.using_fallback = True
                warn = (
                    f"Custom vehicle weights not found at {primary_path}. "
                    f"Using baseline '{fallback_name}' instead; train notebook 02 for domain accuracy."
                )
                self.warnings.append(warn)
                logger.warning(warn)
                self.model = YOLO(fallback_name)
                self.model_source = fallback_name
        except Exception as exc:
            warn = f"Vehicle detector could not be initialized ({exc})."
            self.warnings.append(warn)
            logger.error(warn)
            self.model = None

    @property
    def available(self) -> bool:
        return self.model is not None

    def reset_tracker(self) -> None:
        """Reset Ultralytics ByteTrack state between videos while keeping loaded weights cached."""
        if self.model is not None and getattr(self.model, "predictor", None) is not None:
            try:
                self.model.predictor.trackers = []
                self.model.predictor = None
            except Exception:
                pass

    def normalize_label(self, raw_label: str) -> str:
        """Map dataset-specific aliases (e.g., motorbike -> motorcycle) consistently."""
        cleaned = str(raw_label).strip().lower()
        return self.class_aliases.get(cleaned, cleaned)

    def detect_and_track(
        self,
        frame: Any,
        tracker_cfg: str = "bytetrack.yaml",
        persist: bool = True,
    ) -> list[Detection]:
        """Run YOLO11 detection + ByteTrack/BoT-SORT tracking on one frame."""
        if self.model is None:
            return []

        # Restrict baseline COCO models to traffic classes (person, bicycle, car, motorcycle, bus, truck)
        track_kwargs: dict[str, Any] = {
            "persist": persist,
            "tracker": tracker_cfg,
            "conf": self.confidence,
            "iou": self.iou_threshold,
            "imgsz": self.imgsz,
            "device": self.device,
            "verbose": False,
        }
        if self.using_fallback:
            track_kwargs["classes"] = [0, 1, 2, 3, 5, 7]

        results = self.model.track(frame, **track_kwargs)
        if not results:
            return []
        return self._parse_result(results[0])

    def detect_people_in_motorcycle_roi(
        self,
        frame: Any,
        bike_box: list[float],
        conf: float = 0.22,
        iou: float = 0.75,
        imgsz: int = 416,
    ) -> list[Detection]:
        """Zoomed secondary pass around a motorcycle to recover occluded riders without double-counting."""
        if self.model is None or frame is None or getattr(frame, "size", 0) == 0:
            return []
        h, w = frame.shape[:2]
        bx1, by1, bx2, by2 = bike_box
        bw = max(1.0, bx2 - bx1)
        bh = max(1.0, by2 - by1)

        cx1 = max(0, int(bx1 - 0.34 * bw))
        cy1 = max(0, int(by1 - 1.15 * bh))
        cx2 = min(w, int(bx2 + 0.34 * bw))
        cy2 = min(h, int(by2))
        if cx2 <= cx1 or cy2 <= cy1:
            return []

        crop = frame[cy1:cy2, cx1:cx2]
        res = self.model.predict(
            crop,
            conf=conf,
            iou=iou,
            imgsz=imgsz,
            device=self.device,
            classes=[0] if self.using_fallback else None,
            verbose=False,
        )
        if not res:
            return []
        from src.rider_association import score_person_on_motorcycle

        dets = self._parse_result(res[0])
        candidates: list[Detection] = []
        for d in dets:
            if d.class_name != PERSON_CLASS:
                continue
            full_box = [
                d.box[0] + cx1,
                d.box[1] + cy1,
                d.box[2] + cx1,
                d.box[3] + cy1,
            ]
            # Reject neighboring riders/pedestrians outside this motorcycle's geometry
            if score_person_on_motorcycle(full_box, bike_box) < 0.48:
                continue
            candidates.append(
                Detection(
                    box=full_box,
                    class_name=PERSON_CLASS,
                    confidence=d.confidence,
                    track_id=-1,
                    class_id=d.class_id,
                )
            )

        # Deduplicate overlapping boxes belonging to the same person (backpack/torso split)
        candidates.sort(key=lambda d: d.confidence, reverse=True)
        distinct: list[Detection] = []
        for cand in candidates:
            hx = (cand.box[0] + cand.box[2]) / 2.0
            hy = cand.box[1] + 0.12 * (cand.box[3] - cand.box[1])
            duplicate = False
            for kept in distinct:
                dhx = (kept.box[0] + kept.box[2]) / 2.0
                dhy = kept.box[1] + 0.12 * (kept.box[3] - kept.box[1])
                if abs(hx - dhx) < 0.08 * bw and abs(hy - dhy) < 0.06 * bh:
                    duplicate = True
                    break
            if not duplicate:
                distinct.append(cand)
        return distinct

    def _parse_result(self, result: Any) -> list[Detection]:
        detections: list[Detection] = []
        boxes = getattr(result, "boxes", None)
        names = getattr(self.model, "names", {}) or {}
        if boxes is None:
            return detections

        for box in boxes:
            cls_id = int(box.cls[0])
            raw_name = names.get(cls_id, str(cls_id))
            norm_name = self.normalize_label(raw_name)
            xyxy = box.xyxy[0].cpu().numpy().tolist()
            track_id = int(box.id[0]) if getattr(box, "id", None) is not None else -1
            conf = float(box.conf[0])
            detections.append(
                Detection(
                    box=[float(v) for v in xyxy],
                    class_name=norm_name,
                    confidence=conf,
                    track_id=track_id,
                    class_id=cls_id,
                )
            )
        return detections
