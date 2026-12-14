"""Object-tracking memory across the chronological drone frame stream.

Tracks each canonical object identity (`type + color + make_model`), first/last
seen timestamps, visit counts separated by a configurable gap, per-zone dwell
frames, and consecutive-frame streaks needed by the loitering detector.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any


def normalize_identity(object_type: str, color: str, make_model: str) -> str:
    """Build a canonical lookup key from object type, color, and make/model."""
    return "|".join(
        part.strip().lower() for part in (object_type, color, make_model)
    )


def format_object_label(object_type: str, color: str, make_model: str) -> str:
    """Produce a human-readable display name for an object detection."""
    otype = object_type.strip().lower()
    col = color.strip().lower()
    model = make_model.strip()
    model_low = model.lower()

    if model and model_low != "unknown":
        if otype == "person" and model_low in {"delivery courier", "passerby", "visitor"}:
            return model.capitalize()
        prefix = f"{col.capitalize()} " if col and col != "unknown" else ""
        return f"{prefix}{model}".strip()

    parts = ["Unknown"]
    if col and col != "unknown":
        parts.append(col)
    parts.append(otype or "object")
    return " ".join(parts)


@dataclass
class ObjectRecord:
    """Cumulative memory state for one distinct object identity."""

    identity: str
    label: str
    object_type: str
    color: str
    make_model: str
    first_seen: str
    last_seen: str
    visit_count: int = 1
    total_frames: int = 0
    dwell_frames_by_zone: dict[str, int] = field(default_factory=dict)
    visits: list[dict[str, Any]] = field(default_factory=list)

    @property
    def zones_visited(self) -> list[str]:
        return list(self.dwell_frames_by_zone.keys())


@dataclass
class SightingUpdate:
    """Per-detection memory update returned for downstream logging and rules."""

    record: ObjectRecord
    zone: str
    count: int
    is_new_visit: bool
    visit_num: int
    consecutive_type_zone_frames: int
    consecutive_type_zone_frame_ids: list[str]


class ObjectTracker:
    """Stateful tracker updated one frame at a time during stream ingestion."""

    def __init__(self, visit_gap_minutes: int = 30) -> None:
        self.visit_gap_seconds = visit_gap_minutes * 60
        self._records: dict[str, ObjectRecord] = {}
        # Consecutive-frame streak per (object_type, zone) across contiguous frames.
        self._type_zone_streaks: dict[tuple[str, str], list[str]] = {}

    def update(
        self,
        frame_id: str,
        timestamp: str,
        detections: list[dict[str, Any]],
    ) -> list[SightingUpdate]:
        """Update object memory and consecutive-frame streaks for a single frame."""
        current_dt = datetime.fromisoformat(timestamp)
        active_type_zones: set[tuple[str, str]] = set()
        updates: list[SightingUpdate] = []

        # Collect active (object_type, zone) keys in this frame before clearing stale streaks.
        for det in detections:
            otype = str(det.get("object_type", "object")).strip().lower()
            zone = str(det.get("zone", "unknown")).strip().lower()
            active_type_zones.add((otype, zone))

        # Reset streaks for any (object_type, zone) absent in this frame.
        for key in list(self._type_zone_streaks.keys()):
            if key not in active_type_zones:
                del self._type_zone_streaks[key]

        # Increment streaks once per frame for each active (object_type, zone).
        for key in active_type_zones:
            self._type_zone_streaks.setdefault(key, []).append(frame_id)

        for det in detections:
            otype = str(det.get("object_type", "object")).strip().lower()
            color = str(det.get("color", "unknown")).strip().lower()
            make_model = str(det.get("make_model", "unknown")).strip()
            zone = str(det.get("zone", "unknown")).strip().lower()
            count = int(det.get("count", 1))

            identity = normalize_identity(otype, color, make_model)
            label = format_object_label(otype, color, make_model)
            record = self._records.get(identity)

            if record is None:
                is_new_visit = True
                record = ObjectRecord(
                    identity=identity,
                    label=label,
                    object_type=otype,
                    color=color,
                    make_model=make_model,
                    first_seen=timestamp,
                    last_seen=timestamp,
                    visit_count=1,
                    total_frames=1,
                    dwell_frames_by_zone={zone: 1},
                    visits=[
                        {
                            "visit_num": 1,
                            "start_time": timestamp,
                            "end_time": timestamp,
                            "zones": [zone],
                            "frame_ids": [frame_id],
                        }
                    ],
                )
                self._records[identity] = record
            else:
                prev_dt = datetime.fromisoformat(record.last_seen)
                gap_seconds = (current_dt - prev_dt).total_seconds()
                is_new_visit = gap_seconds > self.visit_gap_seconds
                record.last_seen = timestamp
                record.total_frames += 1
                record.dwell_frames_by_zone[zone] = (
                    record.dwell_frames_by_zone.get(zone, 0) + 1
                )

                if is_new_visit:
                    record.visit_count += 1
                    record.visits.append(
                        {
                            "visit_num": record.visit_count,
                            "start_time": timestamp,
                            "end_time": timestamp,
                            "zones": [zone],
                            "frame_ids": [frame_id],
                        }
                    )
                else:
                    current_visit = record.visits[-1]
                    current_visit["end_time"] = timestamp
                    if zone not in current_visit["zones"]:
                        current_visit["zones"].append(zone)
                    current_visit["frame_ids"].append(frame_id)

            streak_ids = list(self._type_zone_streaks[(otype, zone)])
            updates.append(
                SightingUpdate(
                    record=record,
                    zone=zone,
                    count=count,
                    is_new_visit=is_new_visit,
                    visit_num=record.visit_count,
                    consecutive_type_zone_frames=len(streak_ids),
                    consecutive_type_zone_frame_ids=streak_ids,
                )
            )

        return updates

    def all_records(self) -> list[ObjectRecord]:
        """Return all tracked object records ordered by first sighting."""
        return sorted(self._records.values(), key=lambda r: r.first_seen)

    def find_objects(self, query: str) -> list[ObjectRecord]:
        """Find tracked objects matching a type, color, make/model, or label query."""
        q = query.strip().lower()
        if not q:
            return self.all_records()

        tokens = [tok for tok in q.replace("-", " ").split() if tok]
        vehicle_aliases = {"truck", "van", "car", "suv", "vehicle"}
        matches: list[ObjectRecord] = []
        for rec in self.all_records():
            haystack = " ".join(
                [rec.object_type, rec.color, rec.make_model, rec.label]
            ).lower()
            if q == "vehicle" and rec.object_type in vehicle_aliases:
                matches.append(rec)
            elif q in haystack or all(tok in haystack for tok in tokens):
                matches.append(rec)
        return matches

    def stats_summary(self) -> dict[str, Any]:
        """Build compact memory statistics for summaries and tool calls."""
        records = self.all_records()
        return {
            "unique_objects": len(records),
            "total_visits": sum(r.visit_count for r in records),
            "objects": [
                {
                    "label": r.label,
                    "object_type": r.object_type,
                    "color": r.color,
                    "make_model": r.make_model,
                    "visit_count": r.visit_count,
                    "total_frames": r.total_frames,
                    "first_seen": r.first_seen,
                    "last_seen": r.last_seen,
                    "dwell_frames_by_zone": r.dwell_frames_by_zone,
                    "visits": r.visits,
                }
                for r in records
            ],
        }
