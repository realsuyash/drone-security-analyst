"""Human-readable timeline event logger for detections, alerts, and patrols."""

from __future__ import annotations

from dataclasses import dataclass

from agent.rules import Alert


@dataclass(frozen=True)
class LogEntry:
    """Single formatted timeline entry emitted during frame ingestion."""

    timestamp: str
    frame_id: str
    level: str
    zone: str
    message: str


def _hhmm(timestamp: str) -> str:
    """Extract HH:MM from an ISO timestamp string."""
    return timestamp[11:16] if len(timestamp) >= 16 else timestamp


class EventLogger:
    """Collects readable log lines across detections, alerts, and routine sweeps."""

    def __init__(self) -> None:
        self.entries: list[LogEntry] = []

    def format_detection_line(
        self,
        label: str,
        zone: str,
        timestamp: str,
        count: int = 1,
    ) -> str:
        """Format e.g. 'Blue Ford F150 spotted at garage, 08:05.'"""
        prefix = f"{count}x " if count > 1 else ""
        return f"{prefix}{label} spotted at {zone}, {_hhmm(timestamp)}."

    def log_detection(
        self,
        frame_id: str,
        timestamp: str,
        label: str,
        zone: str,
        count: int = 1,
    ) -> LogEntry:
        """Record a human-readable object detection log line."""
        entry = LogEntry(
            timestamp=timestamp,
            frame_id=frame_id,
            level="DETECTION",
            zone=zone,
            message=self.format_detection_line(label, zone, timestamp, count),
        )
        self.entries.append(entry)
        return entry

    def log_alert(self, alert: Alert, frame_id: str) -> LogEntry:
        """Record an alert log line."""
        entry = LogEntry(
            timestamp=alert.timestamp,
            frame_id=frame_id,
            level="ALERT",
            zone=alert.zone,
            message=f"[{alert.severity}] {alert.message}",
        )
        self.entries.append(entry)
        return entry

    def log_patrol(self, frame_id: str, timestamp: str, zone: str) -> LogEntry:
        """Record a quiet routine patrol frame."""
        entry = LogEntry(
            timestamp=timestamp,
            frame_id=frame_id,
            level="PATROL",
            zone=zone,
            message=f"Routine patrol at {zone} — clear, {_hhmm(timestamp)}.",
        )
        self.entries.append(entry)
        return entry

    def lines(self, include_patrol: bool = True) -> list[str]:
        """Return formatted strings, optionally filtering out routine clear frames."""
        return [
            e.message
            for e in self.entries
            if include_patrol or e.level != "PATROL"
        ]
