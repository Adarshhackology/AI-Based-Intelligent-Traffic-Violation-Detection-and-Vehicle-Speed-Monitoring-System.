"""Number-plate OCR interface, Indian plate normalization, multi-frame voting, and CER metrics."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from src.utils import logger

# Standard Indian registration format: e.g. KA01AB1234, MH12DE1433, DL10C1234, BH series
INDIAN_PLATE_RE = re.compile(r"^[A-Z]{2}\d{1,2}[A-Z]{0,3}\d{1,4}$")


@dataclass
class OCRRead:
    raw_text: str
    normalized_text: str
    confidence: float
    is_valid_format: bool


def normalize_indian_plate(raw_text: str) -> tuple[str, bool]:
    """Strip non-alphanumerics, uppercase, and check Indian plate pattern."""
    cleaned = re.sub(r"[^A-Z0-9]", "", (raw_text or "").upper())
    # Remove common IND hologram prefix artifact if clearly prepended before state code
    if len(cleaned) > 10 and cleaned.startswith("IND"):
        cleaned = cleaned[3:]
    valid = bool(INDIAN_PLATE_RE.match(cleaned)) and 7 <= len(cleaned) <= 11
    return cleaned, valid


def preprocess_plate_crop(crop: np.ndarray) -> np.ndarray:
    """Upscale, contrast-normalize (CLAHE), and mildly sharpen small plate crops for OCR."""
    if crop is None or crop.size == 0:
        return crop
    h, w = crop.shape[:2]
    scale = max(1.0, 160.0 / max(1, h))
    resized = cv2.resize(crop, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY) if resized.ndim == 3 else resized
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    blurred = cv2.GaussianBlur(enhanced, (0, 0), sigmaX=1.2)
    sharpened = cv2.addWeighted(enhanced, 1.35, blurred, -0.35, 0)
    return cv2.cvtColor(sharpened, cv2.COLOR_GRAY2BGR)


def character_error_rate(reference: str, hypothesis: str) -> float:
    """Compute Levenshtein Character Error Rate (CER)."""
    ref = reference or ""
    hyp = hypothesis or ""
    if not ref:
        return 0.0 if not hyp else 1.0
    dp = list(range(len(hyp) + 1))
    for i, r_ch in enumerate(ref, start=1):
        new_dp = [i]
        for j, h_ch in enumerate(hyp, start=1):
            cost = 0 if r_ch == h_ch else 1
            new_dp.append(min(new_dp[-1] + 1, dp[j] + 1, dp[j - 1] + cost))
        dp = new_dp
    return dp[-1] / len(ref)


def evaluate_ocr_batch(
    pairs: list[tuple[str, str]],
) -> dict[str, float]:
    """Evaluate exact-match accuracy and mean CER on labelled (ground_truth, predicted) pairs."""
    if not pairs:
        return {"count": 0, "exact_match": 0.0, "cer": 0.0}
    exact = sum(1 for gt, pred in pairs if gt == pred)
    mean_cer = sum(character_error_rate(gt, pred) for gt, pred in pairs) / len(pairs)
    return {
        "count": len(pairs),
        "exact_match": round(exact / len(pairs), 4),
        "cer": round(mean_cer, 4),
    }


class BaseOCR(ABC):
    """Replaceable OCR backend interface."""

    @property
    @abstractmethod
    def available(self) -> bool:
        ...

    @abstractmethod
    def read_plate(self, crop: np.ndarray) -> OCRRead | None:
        ...


class PaddleOCRBackend(BaseOCR):
    """PaddleOCR baseline with preprocessing and small-angle rotation fallback."""

    def __init__(self, lang: str = "en", use_angle_cls: bool = True):
        self._ocr = None
        self.warning: str | None = None
        try:
            # Import torch before paddleocr on Windows to avoid torch\lib\shm.dll load-order conflicts.
            try:
                import torch  # type: ignore  # noqa: F401
            except Exception:
                pass
            from paddleocr import PaddleOCR  # type: ignore

            self._ocr = PaddleOCR(use_angle_cls=use_angle_cls, lang=lang, show_log=False)
        except Exception as exc:
            self.warning = f"PaddleOCR unavailable ({exc}); ANPR text recognition disabled."
            logger.warning(self.warning)

    @property
    def available(self) -> bool:
        return self._ocr is not None

    def read_plate(self, crop: np.ndarray) -> OCRRead | None:
        if not self.available or crop is None or crop.size == 0:
            return None

        prep = preprocess_plate_crop(crop)
        candidates: list[tuple[str, float]] = []
        text0, conf0 = self._run_single(prep)
        if text0:
            candidates.append((text0, conf0))
        if not text0 or conf0 < 0.85:
            for angle in (-5, 5):
                img = self._rotate(prep, angle)
                text, conf = self._run_single(img)
                if text:
                    candidates.append((text, conf))

        if not candidates:
            return None
        best_raw, best_conf = max(candidates, key=lambda x: x[1])
        norm, valid = normalize_indian_plate(best_raw)
        return OCRRead(
            raw_text=best_raw,
            normalized_text=norm,
            confidence=float(best_conf),
            is_valid_format=valid,
        )

    def _run_single(self, img: np.ndarray) -> tuple[str, float]:
        res = self._ocr.ocr(img, cls=True)
        if not res or not res[0]:
            return "", 0.0
        parts, confs = [], []
        for line in res[0]:
            if len(line) >= 2 and line[1]:
                parts.append(str(line[1][0]))
                confs.append(float(line[1][1]))
        if not parts:
            return "", 0.0
        return "".join(parts), sum(confs) / len(confs)

    @staticmethod
    def _rotate(image: np.ndarray, angle_deg: float) -> np.ndarray:
        h, w = image.shape[:2]
        m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle_deg, 1.0)
        return cv2.warpAffine(image, m, (w, h), borderMode=cv2.BORDER_REPLICATE)


class CallableOCRBackend(BaseOCR):
    """Lightweight adapter for injected OCR callables (useful in testing or custom models)."""

    def __init__(self, fn: Any):
        self._fn = fn

    @property
    def available(self) -> bool:
        return self._fn is not None

    def read_plate(self, crop: np.ndarray) -> OCRRead | None:
        if not self.available:
            return None
        res = self._fn(crop)
        if not res:
            return None
        raw, conf = res
        norm, valid = normalize_indian_plate(raw)
        return OCRRead(raw, norm, float(conf), valid)


class PlateVoter:
    """Aggregates multi-frame OCR reads per track via confidence-weighted voting."""

    def __init__(self, min_confidence: float = 0.65, min_votes: int = 2):
        self.min_confidence = min_confidence
        self.min_votes = min_votes
        self._reads: dict[int, list[OCRRead]] = defaultdict(list)

    def add_read(self, vehicle_track_id: int, read: OCRRead) -> None:
        if read and read.normalized_text:
            self._reads[vehicle_track_id].append(read)

    def get_best_plate(self, vehicle_track_id: int) -> dict[str, Any]:
        reads = self._reads.get(vehicle_track_id, [])
        if not reads:
            return {
                "plate_text": "unverified",
                "raw_text": "",
                "confidence": 0.0,
                "status": "unverified",
                "read_count": 0,
            }

        weights: dict[str, float] = defaultdict(float)
        counts: dict[str, int] = defaultdict(int)
        raw_map: dict[str, str] = {}
        valid_map: dict[str, bool] = {}

        for r in reads:
            bonus = 1.15 if r.is_valid_format else 0.75
            weights[r.normalized_text] += r.confidence * bonus
            counts[r.normalized_text] += 1
            raw_map[r.normalized_text] = r.raw_text
            valid_map[r.normalized_text] = r.is_valid_format

        best_norm = max(weights.keys(), key=lambda k: weights[k])
        matching_confs = [r.confidence for r in reads if r.normalized_text == best_norm]
        avg_conf = sum(matching_confs) / counts[best_norm]
        valid_read_count = sum(1 for r in reads if r.is_valid_format and r.confidence >= self.min_confidence)
        verified = (
            valid_map[best_norm]
            and valid_read_count >= self.min_votes
            and avg_conf >= self.min_confidence
        )
        return {
            "plate_text": best_norm if verified else "unverified",
            "candidate_text": best_norm,
            "raw_text": raw_map[best_norm],
            "confidence": round(avg_conf, 3),
            "status": "verified" if verified else "unverified",
            "read_count": len(reads),
        }

    def is_settled(self, vehicle_track_id: int, min_settled_reads: int = 4) -> bool:
        """Return True once a track has a high-confidence verified plate with enough votes."""
        reads = self._reads.get(vehicle_track_id, [])
        if len(reads) < min_settled_reads:
            return False
        best = self.get_best_plate(vehicle_track_id)
        return best.get("status") == "verified" and float(best.get("confidence", 0.0)) >= 0.80
