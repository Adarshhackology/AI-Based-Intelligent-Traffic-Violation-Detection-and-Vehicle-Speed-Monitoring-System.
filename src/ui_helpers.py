"""UI helper functions for calibration previews and reading actual metrics files."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.utils import resolve_path


def render_calibration_preview(
    frame: np.ndarray,
    image_points: list[list[float]],
) -> np.ndarray:
    """Overlay numbered calibration points and road-plane quadrilateral onto a reference frame."""
    canvas = frame.copy()
    pts_int = [(int(p[0]), int(p[1])) for p in image_points if len(p) == 2]
    if len(pts_int) >= 2:
        for i in range(len(pts_int) - 1):
            cv2.line(canvas, pts_int[i], pts_int[i + 1], (0, 215, 255), 2)
    if len(pts_int) == 4:
        cv2.line(canvas, pts_int[3], pts_int[0], (0, 215, 255), 2)
        overlay = canvas.copy()
        cv2.fillPoly(overlay, [np.array(pts_int, dtype=np.int32)], (0, 180, 255))
        cv2.addWeighted(overlay, 0.2, canvas, 0.8, 0, canvas)

    for idx, (x, y) in enumerate(pts_int, start=1):
        cv2.circle(canvas, (x, y), 7, (0, 60, 255), -1)
        cv2.putText(
            canvas,
            f"P{idx} ({x},{y})",
            (x + 10, max(20, y - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
        )
    return canvas


def load_real_metrics(metrics_dir: str | Path = "models/metrics") -> dict[str, Any]:
    """Load only actual JSON metric artifacts if they exist on disk; never invent metrics."""
    folder = resolve_path(metrics_dir)
    if not folder.exists():
        return {}
    loaded: dict[str, Any] = {}
    for file in sorted(folder.glob("*.json")):
        try:
            loaded[file.stem] = json.loads(file.read_text(encoding="utf-8"))
        except Exception:
            continue
    return loaded
