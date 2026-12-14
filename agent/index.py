"""SQLite + FTS5 storage and query layer for frames, events, alerts, and telemetry."""

from __future__ import annotations

import json
import re
import sqlite3
import threading
from pathlib import Path
from typing import Any

from agent.rules import Alert

_STOP_WORDS = {
    "a",
    "all",
    "an",
    "and",
    "are",
    "at",
    "by",
    "did",
    "do",
    "event",
    "events",
    "find",
    "for",
    "frame",
    "frames",
    "from",
    "get",
    "happened",
    "in",
    "is",
    "list",
    "me",
    "of",
    "on",
    "please",
    "show",
    "tell",
    "the",
    "to",
    "was",
    "were",
    "what",
    "when",
    "where",
    "with",
}

_VEHICLE_ALIASES = {"truck", "van", "car", "suv", "vehicle"}


def _normalize_time_bound(value: str, is_end: bool) -> tuple[bool, str]:
    """Return (is_time_only, normalized_bound) for HH:MM or ISO timestamps."""
    v = value.strip()
    if "T" not in v and len(v) <= 8:
        # Time-only bound like "00:00" or "05:00:00"
        if len(v) == 5:
            v = f"{v}:59" if is_end else f"{v}:00"
        return True, v
    if len(v) == 16 and "T" in v:
        v = f"{v}:59" if is_end else f"{v}:00"
    return False, v


class SecurityIndex:
    """Thread-safe SQLite + FTS5 index over ingested drone frames and alerts."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            cur = self._conn.cursor()
            cur.executescript(
                """
                CREATE TABLE IF NOT EXISTS frames (
                    frame_id TEXT PRIMARY KEY,
                    timestamp TEXT NOT NULL,
                    zone TEXT NOT NULL,
                    description TEXT NOT NULL,
                    detections_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    frame_id TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    object_type TEXT NOT NULL,
                    color TEXT NOT NULL,
                    make_model TEXT NOT NULL,
                    identity TEXT NOT NULL,
                    label TEXT NOT NULL,
                    zone TEXT NOT NULL,
                    count INTEGER NOT NULL,
                    visit_num INTEGER NOT NULL,
                    log_line TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS alerts (
                    alert_id TEXT PRIMARY KEY,
                    timestamp TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    rule_name TEXT NOT NULL,
                    zone TEXT NOT NULL,
                    message TEXT NOT NULL,
                    evidence_frame_ids_json TEXT NOT NULL,
                    recommended_action TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS telemetry (
                    frame_id TEXT PRIMARY KEY,
                    timestamp TEXT NOT NULL,
                    zone TEXT NOT NULL,
                    altitude_m REAL NOT NULL,
                    battery_pct REAL NOT NULL,
                    speed REAL NOT NULL
                );

                CREATE VIRTUAL TABLE IF NOT EXISTS frames_fts USING fts5(
                    frame_id UNINDEXED,
                    description
                );
                """
            )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def insert_frame(
        self,
        frame_id: str,
        timestamp: str,
        zone: str,
        description: str,
        detections: list[dict[str, Any]],
    ) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO frames (frame_id, timestamp, zone, description, detections_json)
                VALUES (?, ?, ?, ?, ?)
                """,
                (frame_id, timestamp, zone, description, json.dumps(detections)),
            )
            self._conn.execute(
                "DELETE FROM frames_fts WHERE frame_id = ?", (frame_id,)
            )
            self._conn.execute(
                "INSERT INTO frames_fts (frame_id, description) VALUES (?, ?)",
                (frame_id, description),
            )
            self._conn.commit()

    def insert_telemetry(self, sample: dict[str, Any], frame_id: str) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO telemetry (frame_id, timestamp, zone, altitude_m, battery_pct, speed)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    frame_id,
                    sample["timestamp"],
                    sample["zone"],
                    float(sample["altitude_m"]),
                    float(sample["battery_pct"]),
                    float(sample["speed"]),
                ),
            )
            self._conn.commit()

    def insert_event(
        self,
        frame_id: str,
        timestamp: str,
        object_type: str,
        color: str,
        make_model: str,
        identity: str,
        label: str,
        zone: str,
        count: int,
        visit_num: int,
        log_line: str,
    ) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO events (
                    frame_id, timestamp, object_type, color, make_model,
                    identity, label, zone, count, visit_num, log_line
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    frame_id,
                    timestamp,
                    object_type,
                    color,
                    make_model,
                    identity,
                    label,
                    zone,
                    count,
                    visit_num,
                    log_line,
                ),
            )
            self._conn.commit()

    def upsert_alert(self, alert: Alert) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO alerts (
                    alert_id, timestamp, severity, rule_name, zone,
                    message, evidence_frame_ids_json, recommended_action
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    alert.alert_id,
                    alert.timestamp,
                    alert.severity,
                    alert.rule_name,
                    alert.zone,
                    alert.message,
                    json.dumps(alert.evidence_frame_ids),
                    alert.recommended_action,
                ),
            )
            self._conn.commit()

    @staticmethod
    def _row_to_frame(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "frame_id": row["frame_id"],
            "timestamp": row["timestamp"],
            "zone": row["zone"],
            "description": row["description"],
            "detections": json.loads(row["detections_json"]),
        }

    @staticmethod
    def _row_to_alert(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "alert_id": row["alert_id"],
            "timestamp": row["timestamp"],
            "severity": row["severity"],
            "rule_name": row["rule_name"],
            "zone": row["zone"],
            "message": row["message"],
            "evidence_frame_ids": json.loads(row["evidence_frame_ids_json"]),
            "recommended_action": row["recommended_action"],
        }

    def query_by_time(self, start: str, end: str) -> list[dict[str, Any]]:
        """Return frames within [start, end] (supports ISO timestamps or HH:MM)."""
        is_time_start, s_norm = _normalize_time_bound(start, is_end=False)
        is_time_end, e_norm = _normalize_time_bound(end, is_end=True)

        with self._lock:
            if is_time_start and is_time_end:
                if s_norm <= e_norm:
                    rows = self._conn.execute(
                        """
                        SELECT * FROM frames
                        WHERE substr(timestamp, 12, 8) BETWEEN ? AND ?
                        ORDER BY timestamp ASC
                        """,
                        (s_norm, e_norm),
                    ).fetchall()
                else:
                    # Wrap-around window such as 22:00 to 05:00
                    rows = self._conn.execute(
                        """
                        SELECT * FROM frames
                        WHERE substr(timestamp, 12, 8) >= ? OR substr(timestamp, 12, 8) <= ?
                        ORDER BY timestamp ASC
                        """,
                        (s_norm, e_norm),
                    ).fetchall()
            else:
                rows = self._conn.execute(
                    """
                    SELECT * FROM frames
                    WHERE timestamp BETWEEN ? AND ?
                    ORDER BY timestamp ASC
                    """,
                    (s_norm, e_norm),
                ).fetchall()
            return [self._row_to_frame(r) for r in rows]

    def query_by_object(self, name: str) -> list[dict[str, Any]]:
        """Return all detection events matching an object type, color, make/model, or label."""
        q = name.strip().lower()
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT e.*, f.description
                FROM events e
                LEFT JOIN frames f ON e.frame_id = f.frame_id
                ORDER BY e.timestamp ASC, e.id ASC
                """
            ).fetchall()

        if not q:
            return [dict(r) for r in rows]

        tokens = [tok for tok in re.split(r"[\s\-_]+", q) if tok]
        matched: list[dict[str, Any]] = []
        for row in rows:
            haystack = " ".join(
                [
                    row["object_type"],
                    row["color"],
                    row["make_model"],
                    row["label"],
                    row["identity"],
                ]
            ).lower()
            if q == "vehicle" and row["object_type"].lower() in _VEHICLE_ALIASES:
                matched.append(dict(row))
            elif q in haystack or all(tok in haystack for tok in tokens):
                matched.append(dict(row))
        return matched

    def search_text(self, q: str) -> list[dict[str, Any]]:
        """Full-text search frame descriptions via SQLite FTS5."""
        raw_tokens = re.findall(r"[A-Za-z0-9_]+", q.lower())
        tokens = [t for t in raw_tokens if t not in _STOP_WORDS]
        if not tokens:
            tokens = raw_tokens
        if not tokens:
            return []

        and_expr = " AND ".join(f'"{tok}"' for tok in tokens)
        or_expr = " OR ".join(f'"{tok}"' for tok in tokens)

        with self._lock:
            rows = self._conn.execute(
                """
                SELECT f.*
                FROM frames_fts fts
                JOIN frames f ON fts.frame_id = f.frame_id
                WHERE frames_fts MATCH ?
                ORDER BY f.timestamp ASC
                """,
                (and_expr,),
            ).fetchall()

            if not rows and len(tokens) > 1:
                rows = self._conn.execute(
                    """
                    SELECT f.*, bm25(frames_fts) AS rank
                    FROM frames_fts fts
                    JOIN frames f ON fts.frame_id = f.frame_id
                    WHERE frames_fts MATCH ?
                    ORDER BY rank ASC, f.timestamp ASC
                    """,
                    (or_expr,),
                ).fetchall()

            return [self._row_to_frame(r) for r in rows]

    def query_alerts(
        self,
        start: str | None = None,
        end: str | None = None,
        severity: str | None = None,
        night_only: bool = False,
    ) -> list[dict[str, Any]]:
        """Query stored alerts filtered optionally by time, severity, or night hours."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM alerts ORDER BY timestamp ASC, alert_id ASC"
            ).fetchall()

        alerts = [self._row_to_alert(r) for r in rows]
        if severity:
            sev_upper = severity.strip().upper()
            alerts = [a for a in alerts if a["severity"].upper() == sev_upper]

        if night_only:
            alerts = [
                a
                for a in alerts
                if int(a["timestamp"][11:13]) >= 22 or int(a["timestamp"][11:13]) < 5
            ]

        if start and end:
            frames_in_window = {f["timestamp"] for f in self.query_by_time(start, end)}
            is_time_start, s_norm = _normalize_time_bound(start, is_end=False)
            is_time_end, e_norm = _normalize_time_bound(end, is_end=True)
            filtered: list[dict[str, Any]] = []
            for a in alerts:
                ts = a["timestamp"]
                if ts in frames_in_window:
                    filtered.append(a)
                elif is_time_start and is_time_end:
                    hhmmss = ts[11:19]
                    if (s_norm <= e_norm and s_norm <= hhmmss <= e_norm) or (
                        s_norm > e_norm and (hhmmss >= s_norm or hhmmss <= e_norm)
                    ):
                        filtered.append(a)
                elif s_norm <= ts <= e_norm:
                    filtered.append(a)
            alerts = filtered

        return alerts

    def get_all_frames(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM frames ORDER BY timestamp ASC"
            ).fetchall()
            return [self._row_to_frame(r) for r in rows]

    def get_all_events(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT e.*, f.description
                FROM events e
                LEFT JOIN frames f ON e.frame_id = f.frame_id
                ORDER BY e.timestamp ASC, e.id ASC
                """
            ).fetchall()
            return [dict(r) for r in rows]

    def get_all_alerts(self) -> list[dict[str, Any]]:
        return self.query_alerts()

    def get_all_telemetry(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM telemetry ORDER BY timestamp ASC"
            ).fetchall()
            return [dict(r) for r in rows]
