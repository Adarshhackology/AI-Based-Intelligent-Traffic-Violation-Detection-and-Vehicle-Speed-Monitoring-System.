"""SQLite persistence for sources, tracks, detections, violations, OCR, speed, model runs, and challans."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from src.utils import resolve_path


class TrafficDatabase:
    """Thread-safe SQLite repository for Smart Traffic AI."""

    def __init__(self, db_path: str | Path = "data/smart_traffic.db"):
        self.db_path = resolve_path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize()

    def connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def initialize(self) -> None:
        with self.connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS sources (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    source_type TEXT NOT NULL,
                    location TEXT,
                    fps REAL,
                    frame_count INTEGER,
                    is_synthetic INTEGER DEFAULT 0,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS tracks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    source_id INTEGER,
                    track_id INTEGER NOT NULL,
                    class_name TEXT NOT NULL,
                    first_seen_at TEXT NOT NULL,
                    last_seen_at TEXT NOT NULL,
                    total_hits INTEGER DEFAULT 1,
                    FOREIGN KEY (source_id) REFERENCES sources(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS detections (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    source_id INTEGER,
                    frame_index INTEGER NOT NULL,
                    track_id INTEGER,
                    class_name TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    x1 REAL, y1 REAL, x2 REAL, y2 REAL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (source_id) REFERENCES sources(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS violations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    source_id INTEGER,
                    source_name TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    motorcycle_track_id INTEGER,
                    violation_type TEXT NOT NULL,
                    rider_count INTEGER DEFAULT 0,
                    helmet_status TEXT DEFAULT 'uncertain',
                    plate_text TEXT,
                    ocr_confidence REAL,
                    speed_kmh REAL,
                    calibration_status TEXT DEFAULT 'uncalibrated',
                    model_confidence REAL,
                    evidence_path TEXT,
                    clip_path TEXT,
                    review_status TEXT NOT NULL DEFAULT 'PENDING_REVIEW',
                    reviewed_by TEXT,
                    reviewed_at TEXT,
                    notes TEXT DEFAULT '',
                    is_synthetic INTEGER DEFAULT 0,
                    FOREIGN KEY (source_id) REFERENCES sources(id) ON DELETE SET NULL
                );

                CREATE TABLE IF NOT EXISTS ocr_reads (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    source_id INTEGER,
                    motorcycle_track_id INTEGER NOT NULL,
                    raw_text TEXT,
                    normalized_text TEXT,
                    confidence REAL,
                    is_valid_format INTEGER DEFAULT 0,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (source_id) REFERENCES sources(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS speed_measurements (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    source_id INTEGER,
                    track_id INTEGER NOT NULL,
                    speed_kmh REAL,
                    calibration_status TEXT NOT NULL,
                    distance_metres REAL,
                    elapsed_seconds REAL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (source_id) REFERENCES sources(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS model_runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_name TEXT NOT NULL,
                    vehicle_model TEXT,
                    helmet_model TEXT,
                    plate_model TEXT,
                    device TEXT,
                    image_size INTEGER,
                    frame_stride INTEGER,
                    frames_processed INTEGER,
                    elapsed_seconds REAL,
                    avg_fps REAL,
                    peak_ram_mb REAL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS challans (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    reference_id TEXT NOT NULL UNIQUE,
                    violation_id INTEGER NOT NULL,
                    reviewed_by TEXT NOT NULL,
                    reviewed_at TEXT NOT NULL,
                    recipient_email TEXT NOT NULL,
                    pdf_path TEXT,
                    email_status TEXT NOT NULL DEFAULT 'DRAFT',
                    sent_at TEXT,
                    provider_message_id TEXT,
                    send_error TEXT,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (violation_id) REFERENCES violations(id) ON DELETE CASCADE
                );
                """
            )

    def add_source(
        self,
        name: str,
        source_type: str = "video",
        location: str = "",
        fps: float | None = None,
        frame_count: int | None = None,
        is_synthetic: bool = False,
    ) -> int:
        now = datetime.now().isoformat(timespec="seconds")
        with self.connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO sources (name, source_type, location, fps, frame_count, is_synthetic, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (name, source_type, location, fps, frame_count, int(is_synthetic), now),
            )
            return int(cur.lastrowid)

    def list_sources(self) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute("SELECT * FROM sources ORDER BY id DESC").fetchall()
            return [dict(r) for r in rows]

    def upsert_track(self, source_id: int | None, track_id: int, class_name: str, hits: int) -> None:
        now = datetime.now().isoformat(timespec="seconds")
        with self.connect() as conn:
            existing = conn.execute(
                "SELECT id FROM tracks WHERE source_id IS ? AND track_id = ?",
                (source_id, track_id),
            ).fetchone()
            if existing:
                conn.execute(
                    "UPDATE tracks SET last_seen_at = ?, total_hits = ? WHERE id = ?",
                    (now, hits, existing["id"]),
                )
            else:
                conn.execute(
                    """
                    INSERT INTO tracks (source_id, track_id, class_name, first_seen_at, last_seen_at, total_hits)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (source_id, track_id, class_name, now, now, hits),
                )

    def upsert_tracks_batch(self, source_id: int | None, track_items: list[tuple[int, str, int]]) -> None:
        """Batch-persist tracks in a single SQLite transaction to avoid per-frame commits."""
        if not track_items:
            return
        now = datetime.now().isoformat(timespec="seconds")
        with self.connect() as conn:
            for track_id, class_name, hits in track_items:
                existing = conn.execute(
                    "SELECT id FROM tracks WHERE source_id IS ? AND track_id = ?",
                    (source_id, track_id),
                ).fetchone()
                if existing:
                    conn.execute(
                        "UPDATE tracks SET last_seen_at = ?, total_hits = ? WHERE id = ?",
                        (now, hits, existing["id"]),
                    )
                else:
                    conn.execute(
                        """
                        INSERT INTO tracks (source_id, track_id, class_name, first_seen_at, last_seen_at, total_hits)
                        VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        (source_id, track_id, class_name, now, now, hits),
                    )

    def add_detection(
        self,
        source_id: int | None,
        frame_index: int,
        track_id: int,
        class_name: str,
        confidence: float,
        box: list[float],
    ) -> int:
        now = datetime.now().isoformat(timespec="seconds")
        with self.connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO detections (source_id, frame_index, track_id, class_name, confidence, x1, y1, x2, y2, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (source_id, frame_index, track_id, class_name, confidence, *box[:4], now),
            )
            return int(cur.lastrowid)

    def add_ocr_read(
        self,
        source_id: int | None,
        motorcycle_track_id: int,
        raw_text: str,
        normalized_text: str,
        confidence: float,
        is_valid_format: bool,
    ) -> int:
        now = datetime.now().isoformat(timespec="seconds")
        with self.connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO ocr_reads (source_id, motorcycle_track_id, raw_text, normalized_text, confidence, is_valid_format, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (source_id, motorcycle_track_id, raw_text, normalized_text, confidence, int(is_valid_format), now),
            )
            return int(cur.lastrowid)

    def add_speed_measurement(
        self,
        source_id: int | None,
        track_id: int,
        speed_kmh: float | None,
        calibration_status: str,
        distance_metres: float | None = None,
        elapsed_seconds: float | None = None,
    ) -> int:
        now = datetime.now().isoformat(timespec="seconds")
        with self.connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO speed_measurements (source_id, track_id, speed_kmh, calibration_status, distance_metres, elapsed_seconds, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (source_id, track_id, speed_kmh, calibration_status, distance_metres, elapsed_seconds, now),
            )
            return int(cur.lastrowid)

    def list_speed_measurements(self, limit: int = 500) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM speed_measurements ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
            return [dict(r) for r in rows]

    def add_violation(
        self,
        *,
        source_id: int | None,
        source_name: str,
        timestamp: str,
        motorcycle_track_id: int,
        violation_type: str,
        rider_count: int = 0,
        helmet_status: str = "uncertain",
        plate_text: str | None = None,
        ocr_confidence: float | None = None,
        speed_kmh: float | None = None,
        calibration_status: str = "uncalibrated",
        model_confidence: float = 0.0,
        evidence_path: str | None = None,
        clip_path: str | None = None,
        review_status: str = "PENDING_REVIEW",
        notes: str = "",
        is_synthetic: bool = False,
    ) -> int:
        with self.connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO violations (
                    source_id, source_name, timestamp, motorcycle_track_id, violation_type,
                    rider_count, helmet_status, plate_text, ocr_confidence, speed_kmh,
                    calibration_status, model_confidence, evidence_path, clip_path,
                    review_status, notes, is_synthetic
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    source_id,
                    source_name,
                    timestamp,
                    motorcycle_track_id,
                    violation_type,
                    rider_count,
                    helmet_status,
                    plate_text,
                    ocr_confidence,
                    speed_kmh,
                    calibration_status,
                    model_confidence,
                    evidence_path,
                    clip_path,
                    review_status,
                    notes,
                    int(is_synthetic),
                ),
            )
            return int(cur.lastrowid)

    def get_related_bike_context(
        self,
        source_id: int | None,
        motorcycle_track_id: int | None,
    ) -> dict[str, Any]:
        """Return co-occurring violations and best OCR read hint for the same tracked motorcycle."""
        if source_id is None or motorcycle_track_id is None:
            return {"co_violations": [], "best_ocr_hint": None}
        with self.connect() as conn:
            v_rows = conn.execute(
                """
                SELECT DISTINCT violation_type
                FROM violations
                WHERE source_id = ? AND motorcycle_track_id = ?
                ORDER BY id ASC
                """,
                (source_id, motorcycle_track_id),
            ).fetchall()
            ocr_row = conn.execute(
                """
                SELECT normalized_text, confidence, is_valid_format
                FROM ocr_reads
                WHERE source_id = ? AND motorcycle_track_id = ?
                ORDER BY is_valid_format DESC, confidence DESC
                LIMIT 1
                """,
                (source_id, motorcycle_track_id),
            ).fetchone()
        return {
            "co_violations": [r["violation_type"] for r in v_rows],
            "best_ocr_hint": dict(ocr_row) if ocr_row else None,
        }

    def get_violation(self, violation_id: int) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM violations WHERE id = ?", (violation_id,)).fetchone()
            return dict(row) if row else None

    def list_violations(
        self,
        violation_type: str | None = None,
        review_status: str | None = None,
        include_synthetic: bool = True,
        limit: int = 500,
    ) -> list[dict[str, Any]]:
        clauses = []
        params: list[Any] = []
        if violation_type and violation_type != "ALL":
            clauses.append("violation_type = ?")
            params.append(violation_type)
        if review_status and review_status != "ALL":
            clauses.append("review_status = ?")
            params.append(review_status)
        if not include_synthetic:
            clauses.append("is_synthetic = 0")

        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM violations {where} ORDER BY id DESC LIMIT ?"
        params.append(limit)
        with self.connect() as conn:
            rows = conn.execute(sql, params).fetchall()
            return [dict(r) for r in rows]

    def update_violation_review(
        self,
        violation_id: int,
        review_status: str,
        reviewed_by: str,
        notes: str | None = None,
        confirmed_plate: str | None = None,
    ) -> bool:
        allowed = {"PENDING_REVIEW", "APPROVED", "REJECTED", "UNCERTAIN"}
        if review_status not in allowed:
            raise ValueError(f"Invalid review_status '{review_status}'. Must be one of {allowed}.")
        now = datetime.now().isoformat(timespec="seconds")
        with self.connect() as conn:
            if confirmed_plate is not None:
                cur = conn.execute(
                    """
                    UPDATE violations
                    SET review_status = ?, reviewed_by = ?, reviewed_at = ?,
                        notes = COALESCE(?, notes), plate_text = ?
                    WHERE id = ?
                    """,
                    (review_status, reviewed_by, now, notes, confirmed_plate, violation_id),
                )
            else:
                cur = conn.execute(
                    """
                    UPDATE violations
                    SET review_status = ?, reviewed_by = ?, reviewed_at = ?,
                        notes = COALESCE(?, notes)
                    WHERE id = ?
                    """,
                    (review_status, reviewed_by, now, notes, violation_id),
                )
            return cur.rowcount > 0

    def delete_violation(self, violation_id: int) -> bool:
        with self.connect() as conn:
            cur = conn.execute("DELETE FROM violations WHERE id = ?", (violation_id,))
            return cur.rowcount > 0

    def backfill_violation_plate(
        self,
        source_id: int,
        motorcycle_track_id: int,
        plate_text: str,
        ocr_confidence: float,
    ) -> int:
        """Attach a verified plate read to earlier PENDING_REVIEW violations for the same track."""
        with self.connect() as conn:
            cur = conn.execute(
                """
                UPDATE violations
                SET plate_text = ?, ocr_confidence = ?
                WHERE source_id = ? AND motorcycle_track_id = ?
                  AND review_status = 'PENDING_REVIEW'
                  AND (plate_text IS NULL OR plate_text = '' OR plate_text = 'unverified')
                """,
                (plate_text, ocr_confidence, source_id, motorcycle_track_id),
            )
            return cur.rowcount

    def purge_old_violations(self, days: int) -> int:
        cutoff = (datetime.now() - timedelta(days=int(days))).isoformat(timespec="seconds")
        with self.connect() as conn:
            cur = conn.execute("DELETE FROM violations WHERE timestamp < ?", (cutoff,))
            return cur.rowcount

    def add_model_run(
        self,
        *,
        run_name: str,
        vehicle_model: str,
        helmet_model: str,
        plate_model: str,
        device: str,
        image_size: int,
        frame_stride: int,
        frames_processed: int,
        elapsed_seconds: float,
        avg_fps: float,
        peak_ram_mb: float | None,
    ) -> int:
        now = datetime.now().isoformat(timespec="seconds")
        with self.connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO model_runs (
                    run_name, vehicle_model, helmet_model, plate_model, device,
                    image_size, frame_stride, frames_processed, elapsed_seconds,
                    avg_fps, peak_ram_mb, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_name,
                    vehicle_model,
                    helmet_model,
                    plate_model,
                    device,
                    image_size,
                    frame_stride,
                    frames_processed,
                    elapsed_seconds,
                    avg_fps,
                    peak_ram_mb,
                    now,
                ),
            )
            return int(cur.lastrowid)

    def list_model_runs(self, limit: int = 50) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute("SELECT * FROM model_runs ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
            return [dict(r) for r in rows]

    # --- Challan Audit Records ---

    def create_challan_record(
        self,
        *,
        reference_id: str,
        violation_id: int,
        reviewed_by: str,
        reviewed_at: str,
        recipient_email: str,
        pdf_path: str | None,
        email_status: str = "DRAFT",
    ) -> int:
        now = datetime.now().isoformat(timespec="seconds")
        with self.connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO challans (
                    reference_id, violation_id, reviewed_by, reviewed_at,
                    recipient_email, pdf_path, email_status, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    reference_id,
                    violation_id,
                    reviewed_by,
                    reviewed_at,
                    recipient_email,
                    pdf_path,
                    email_status,
                    now,
                ),
            )
            return int(cur.lastrowid)

    def update_challan_delivery(
        self,
        reference_id: str,
        email_status: str,
        sent_at: str | None = None,
        provider_message_id: str | None = None,
        send_error: str | None = None,
        pdf_path: str | None = None,
    ) -> bool:
        with self.connect() as conn:
            cur = conn.execute(
                """
                UPDATE challans
                SET email_status = ?,
                    sent_at = COALESCE(?, sent_at),
                    provider_message_id = COALESCE(?, provider_message_id),
                    send_error = ?,
                    pdf_path = COALESCE(?, pdf_path)
                WHERE reference_id = ?
                """,
                (email_status, sent_at, provider_message_id, send_error, pdf_path, reference_id),
            )
            return cur.rowcount > 0

    def list_challans(self, violation_id: int | None = None, limit: int = 200) -> list[dict[str, Any]]:
        with self.connect() as conn:
            if violation_id is not None:
                rows = conn.execute(
                    "SELECT * FROM challans WHERE violation_id = ? ORDER BY id DESC LIMIT ?",
                    (violation_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM challans ORDER BY id DESC LIMIT ?", (limit,)
                ).fetchall()
            return [dict(r) for r in rows]

    def get_challan_by_reference(self, reference_id: str) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM challans WHERE reference_id = ?", (reference_id,)
            ).fetchone()
            return dict(row) if row else None

    def summary_stats(self) -> dict[str, Any]:
        with self.connect() as conn:
            total_sources = conn.execute("SELECT COUNT(*) FROM sources").fetchone()[0]
            total_tracks = conn.execute("SELECT COUNT(*) FROM tracks").fetchone()[0]
            total_violations = conn.execute("SELECT COUNT(*) FROM violations").fetchone()[0]
            pending_reviews = conn.execute(
                "SELECT COUNT(*) FROM violations WHERE review_status = 'PENDING_REVIEW'"
            ).fetchone()[0]
            by_type_rows = conn.execute(
                "SELECT violation_type, COUNT(*) AS cnt FROM violations GROUP BY violation_type"
            ).fetchall()
            return {
                "total_sources": int(total_sources),
                "total_tracks": int(total_tracks),
                "total_violations": int(total_violations),
                "pending_reviews": int(pending_reviews),
                "by_type": {r["violation_type"]: int(r["cnt"]) for r in by_type_rows},
            }
