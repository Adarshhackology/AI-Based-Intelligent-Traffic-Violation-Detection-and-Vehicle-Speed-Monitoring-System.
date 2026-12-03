"""Helmet / no-helmet head crop verification with quality gating and temporal smoothing."""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from src.utils import logger, resolve_device, resolve_path


@dataclass
class HelmetPrediction:
    person_track_id: int
    status: str  # "helmet" | "no_helmet" | "uncertain"
    confidence: float
    reason: str = ""


def extract_head_crop(frame: np.ndarray, person_box: list[float], head_ratio: float = 0.45) -> np.ndarray | None:
    """Extract padded upper head/shoulder region from a person bounding box."""
    if frame is None or frame.size == 0:
        return None
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = person_box
    pw = max(1.0, x2 - x1)
    ph = max(1.0, y2 - y1)

    hx1 = max(0, int(x1 - 0.08 * pw))
    hx2 = min(w, int(x2 + 0.08 * pw))
    hy1 = max(0, int(y1 - 0.06 * ph))
    hy2 = min(h, int(y1 + head_ratio * ph))

    if hx2 <= hx1 or hy2 <= hy1:
        return None
    return frame[hy1:hy2, hx1:hx2]


def assess_crop_quality(
    crop: np.ndarray | None,
    min_crop_px: int = 24,
    blur_threshold: float = 45.0,
) -> tuple[bool, str]:
    """Reject empty, too-small, or severely blurred head crops."""
    if crop is None or crop.size == 0:
        return False, "empty_crop"
    ch, cw = crop.shape[:2]
    if ch < min_crop_px or cw < min_crop_px:
        return False, f"crop_too_small ({cw}x{ch})"
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    if lap_var < blur_threshold:
        return False, f"crop_too_blurry (lap={lap_var:.1f})"
    return True, "ok"


class HelmetClassifier:
    """Classifies rider head crops with confidence-based abstention and temporal smoothing."""

    def __init__(
        self,
        model_path: str | None = "models/helmet_best.pt",
        confidence_threshold: float = 0.80,
        min_crop_px: int = 24,
        blur_threshold: float = 45.0,
        min_smooth_frames: int = 3,
        device: str = "auto",
        backend_model: Any | None = None,
    ):
        self.confidence_threshold = float(confidence_threshold)
        self.min_crop_px = int(min_crop_px)
        self.blur_threshold = float(blur_threshold)
        self.min_smooth_frames = int(min_smooth_frames)
        self.device, _ = resolve_device(device)
        self.warning: str | None = None
        self.model = backend_model
        self._history: dict[int, deque[tuple[str, float]]] = defaultdict(
            lambda: deque(maxlen=10)
        )
        self._cached_verdict: dict[int, tuple[int, HelmetPrediction]] = {}

        if self.model is None and model_path:
            resolved = resolve_path(model_path)
            if resolved.exists():
                try:
                    from ultralytics import YOLO  # type: ignore

                    self.model = YOLO(str(resolved))
                except Exception as exc:
                    self.warning = f"Failed loading helmet model '{resolved}': {exc}"
                    logger.warning(self.warning)
            else:
                self.warning = (
                    f"Helmet model weights not found at {resolved}; "
                    "helmet classification disabled (returning 'uncertain')."
                )
                logger.warning(self.warning)

    @property
    def available(self) -> bool:
        return self.model is not None

    @staticmethod
    def normalize_helmet_label(raw_label: str) -> str:
        """Map dataset-specific helmet labels (e.g. 'Without helmet', 'no_helmet') uniformly."""
        cleaned = str(raw_label).strip().lower().replace("_", " ").replace("-", " ")
        if "without" in cleaned or "no helmet" in cleaned or "non helmet" in cleaned:
            return "no_helmet"
        if "with helmet" in cleaned or cleaned == "helmet":
            return "helmet"
        return "uncertain"

    def _infer_single(self, crop: np.ndarray) -> tuple[str, float]:
        """Run underlying classification or detection model on one validated head crop."""
        if self.model is None:
            return "uncertain", 0.0

        # Support injected callable mock/model for unit tests as well as Ultralytics YOLO
        if callable(self.model) and not hasattr(self.model, "predict"):
            label, conf = self.model(crop)
            return self.normalize_helmet_label(str(label)), float(conf)

        res = self.model.predict(crop, imgsz=224, conf=0.25, device=self.device, verbose=False)[0]
        names = getattr(res, "names", {}) or getattr(self.model, "names", {}) or {}

        # Case 1: YOLO classification model (probs)
        probs = getattr(res, "probs", None)
        if probs is not None:
            top1_idx = int(probs.top1)
            top1_conf = float(probs.top1conf)
            raw_label = str(names.get(top1_idx, top1_idx))
            return self.normalize_helmet_label(raw_label), top1_conf

        # Case 2: YOLO object-detection helmet model (boxes)
        boxes = getattr(res, "boxes", None)
        if boxes is not None and len(boxes) > 0:
            best = max(boxes, key=lambda b: float(b.conf[0]))
            cls_idx = int(best.cls[0])
            conf = float(best.conf[0])
            raw_label = str(names.get(cls_idx, cls_idx))
            return self.normalize_helmet_label(raw_label), conf

        return "uncertain", 0.0

    def classify_person(
        self,
        frame: np.ndarray,
        person_box: list[float],
        person_track_id: int,
    ) -> HelmetPrediction:
        """Extract head crop, gate quality, run classifier, and smooth across frames."""
        if not self.available:
            return HelmetPrediction(
                person_track_id=person_track_id,
                status="uncertain",
                confidence=0.0,
                reason="helmet_model_unavailable",
            )

        crop = extract_head_crop(frame, person_box)
        ok, reason = assess_crop_quality(
            crop, min_crop_px=self.min_crop_px, blur_threshold=self.blur_threshold
        )
        if not ok or crop is None:
            return HelmetPrediction(
                person_track_id=person_track_id,
                status="uncertain",
                confidence=0.0,
                reason=reason,
            )

        label, conf = self._infer_single(crop)
        if conf < self.confidence_threshold or label == "uncertain":
            self._history[person_track_id].append(("uncertain", conf))
            return HelmetPrediction(
                person_track_id=person_track_id,
                status="uncertain",
                confidence=conf,
                reason="low_confidence",
            )

        self._history[person_track_id].append((label, conf))
        hist = self._history[person_track_id]
        valid = [(lbl, c) for lbl, c in hist if lbl in ("helmet", "no_helmet")]
        if len(valid) < self.min_smooth_frames:
            return HelmetPrediction(
                person_track_id=person_track_id,
                status="uncertain",
                confidence=conf,
                reason="insufficient_temporal_frames",
            )

        helmet_score = sum(c for lbl, c in valid if lbl == "helmet")
        no_helmet_score = sum(c for lbl, c in valid if lbl == "no_helmet")
        total = helmet_score + no_helmet_score
        if total <= 0:
            return HelmetPrediction(person_track_id, "uncertain", 0.0, "no_valid_scores")

        if no_helmet_score > helmet_score:
            avg_conf = no_helmet_score / max(1, sum(1 for l, _ in valid if l == "no_helmet"))
            if avg_conf >= self.confidence_threshold:
                pred = HelmetPrediction(person_track_id, "no_helmet", avg_conf, "verified_smoothed")
                self._cached_verdict[person_track_id] = (len(valid), pred)
                return pred
        elif helmet_score > no_helmet_score:
            avg_conf = helmet_score / max(1, sum(1 for l, _ in valid if l == "helmet"))
            if avg_conf >= self.confidence_threshold:
                pred = HelmetPrediction(person_track_id, "helmet", avg_conf, "verified_smoothed")
                self._cached_verdict[person_track_id] = (len(valid), pred)
                return pred

        return HelmetPrediction(person_track_id, "uncertain", conf, "ambiguous_history")

    def reset_history(self) -> None:
        """Clear per-track temporal smoothing buffers between videos."""
        self._history.clear()
        self._cached_verdict.clear()

    def get_cached_verdict(self, person_track_id: int) -> HelmetPrediction | None:
        """Return an already-verified smoothed verdict so callers can skip redundant frames."""
        item = self._cached_verdict.get(person_track_id)
        return item[1] if item else None
