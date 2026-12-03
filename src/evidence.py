"""Evidence snapshot & optional clip saving with retention policy enforcement."""

from __future__ import annotations

import os
from collections import deque
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.utils import resolve_path


class EvidenceManager:
    """Manages annotated violation snapshots, optional short clips, and retention cleanup."""

    def __init__(
        self,
        evidence_dir: str | Path = "evidence/",
        save_video_clips: bool = False,
        clip_seconds: int = 4,
        retention_days: int = 30,
        fps: float = 25.0,
    ):
        self.evidence_dir = resolve_path(evidence_dir)
        self.evidence_dir.mkdir(parents=True, exist_ok=True)
        self.save_video_clips = bool(save_video_clips)
        self.clip_seconds = max(1, int(clip_seconds))
        self.retention_days = max(1, int(retention_days))
        self.fps = max(1.0, float(fps))
        max_frames = int(self.fps * self.clip_seconds) if self.save_video_clips else 0
        self._frame_buffer: deque[np.ndarray] = deque(maxlen=max_frames)

    def push_frame(self, annotated_frame: np.ndarray) -> None:
        if self.save_video_clips and annotated_frame is not None:
            self._frame_buffer.append(annotated_frame.copy())

    def save_snapshot(
        self,
        annotated_frame: np.ndarray,
        violation_type: str,
        track_id: int,
        banner_text: str | None = None,
    ) -> tuple[str, str | None]:
        """Write annotated JPEG snapshot and optional MP4 clip. Returns (image_path, clip_path)."""
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        safe_vtype = violation_type.lower().replace(" ", "_")
        img_path = self.evidence_dir / f"{safe_vtype}_id{track_id}_{stamp}.jpg"

        out_frame = annotated_frame.copy()
        if banner_text:
            cv2.rectangle(out_frame, (0, 0), (out_frame.shape[1], 32), (20, 20, 20), -1)
            cv2.putText(
                out_frame,
                banner_text[:95],
                (10, 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 215, 255),
                2,
            )
        cv2.imwrite(str(img_path), out_frame)

        clip_path: str | None = None
        if self.save_video_clips and len(self._frame_buffer) >= 2:
            cpath = self.evidence_dir / f"{safe_vtype}_id{track_id}_{stamp}.mp4"
            h, w = out_frame.shape[:2]
            writer = cv2.VideoWriter(
                str(cpath),
                cv2.VideoWriter_fourcc(*"mp4v"),
                min(self.fps, 15.0),
                (w, h),
            )
            try:
                for buf_frame in list(self._frame_buffer):
                    writer.write(buf_frame)
                clip_path = str(cpath)
            finally:
                writer.release()

        return str(img_path), clip_path

    def delete_evidence_file(self, path_str: str | None) -> bool:
        if not path_str:
            return False
        p = Path(path_str)
        if p.exists() and p.is_file():
            p.unlink()
            return True
        return False

    def purge_old_evidence(self, days: int | None = None) -> int:
        """Delete evidence files older than configured retention days."""
        limit_days = int(days if days is not None else self.retention_days)
        cutoff = datetime.now() - timedelta(days=limit_days)
        removed = 0
        for p in self.evidence_dir.iterdir():
            if not p.is_file() or p.name == ".gitkeep":
                continue
            mtime = datetime.fromtimestamp(os.path.getmtime(p))
            if mtime < cutoff:
                p.unlink(missing_ok=True)
                removed += 1
        return removed
