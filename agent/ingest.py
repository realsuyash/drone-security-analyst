"""Chronological streaming ingestion pipeline combining frames, telemetry, memory, rules, and SQLite."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

from agent.index import SecurityIndex
from agent.logger import EventLogger, LogEntry
from agent.memory import ObjectTracker
from agent.rules import Alert, RuleConfig, RuleEngine
from agent.summary import generate_summary
from data.scenario import load_dataset


@dataclass
class FrameStepResult:
    """Output produced for one streamed frame."""

    frame_id: str
    timestamp: str
    zone: str
    new_alerts: list[Alert]
    log_entries: list[LogEntry]


@dataclass
class PipelineResult:
    """Complete state produced by ingesting the 24-hour drone stream."""

    index: SecurityIndex
    memory: ObjectTracker
    logger: EventLogger
    rules: RuleEngine
    alerts: list[Alert]
    logs: list[LogEntry]
    frames: list[dict[str, Any]]
    telemetry: list[dict[str, Any]]
    summary: str
    summary_mode: str


def _pair_telemetry(
    frames: list[dict[str, Any]],
    telemetry: list[dict[str, Any]],
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """Sort frames and telemetry chronologically and pair each frame with its telemetry sample."""
    by_frame_id = {t["frame_id"]: t for t in telemetry if "frame_id" in t}
    by_timestamp = {t["timestamp"]: t for t in telemetry}

    sorted_frames = sorted(frames, key=lambda f: f["timestamp"])
    paired: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for frame in sorted_frames:
        sample = by_frame_id.get(frame["frame_id"]) or by_timestamp.get(frame["timestamp"])
        if sample is None:
            default_zone = (
                frame["detections"][0]["zone"]
                if frame.get("detections")
                else "main gate"
            )
            sample = {
                "frame_id": frame["frame_id"],
                "timestamp": frame["timestamp"],
                "zone": default_zone,
                "altitude_m": 30.0,
                "battery_pct": 100.0,
                "speed": 4.0,
            }
        paired.append((frame, sample))
    return paired


class DroneSecurityPipeline:
    """Streaming frame-by-frame analyst pipeline."""

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        visit_gap_minutes: int = 30,
        rule_config: RuleConfig | None = None,
    ) -> None:
        self.index = SecurityIndex(db_path=db_path)
        self.memory = ObjectTracker(visit_gap_minutes=visit_gap_minutes)
        self.logger = EventLogger()
        self.rules = RuleEngine(config=rule_config)

    def stream_ingest(
        self,
        frames: list[dict[str, Any]],
        telemetry: list[dict[str, Any]],
    ) -> Iterator[FrameStepResult]:
        """Yield step results as frames + telemetry are ingested one frame at a time."""
        for frame, sample in _pair_telemetry(frames, telemetry):
            frame_id = frame["frame_id"]
            timestamp = frame["timestamp"]
            zone = str(sample.get("zone", "unknown")).strip().lower()
            detections = frame.get("detections", [])

            # 1. Persist raw frame and telemetry sample
            self.index.insert_frame(
                frame_id=frame_id,
                timestamp=timestamp,
                zone=zone,
                description=frame.get("description", ""),
                detections=detections,
            )
            self.index.insert_telemetry(sample, frame_id=frame_id)

            # 2. Update object-tracking memory
            sightings = self.memory.update(
                frame_id=frame_id,
                timestamp=timestamp,
                detections=detections,
            )

            # 3. Emit detection or routine patrol log lines and store events
            step_logs: list[LogEntry] = []
            if sightings:
                for s in sightings:
                    log_entry = self.logger.log_detection(
                        frame_id=frame_id,
                        timestamp=timestamp,
                        label=s.record.label,
                        zone=s.zone,
                        count=s.count,
                    )
                    step_logs.append(log_entry)
                    self.index.insert_event(
                        frame_id=frame_id,
                        timestamp=timestamp,
                        object_type=s.record.object_type,
                        color=s.record.color,
                        make_model=s.record.make_model,
                        identity=s.record.identity,
                        label=s.record.label,
                        zone=s.zone,
                        count=s.count,
                        visit_num=s.visit_num,
                        log_line=log_entry.message,
                    )
            else:
                step_logs.append(
                    self.logger.log_patrol(
                        frame_id=frame_id,
                        timestamp=timestamp,
                        zone=zone,
                    )
                )

            # 4. Evaluate security & telemetry rules and persist alerts
            new_alerts, updated_alerts = self.rules.evaluate(
                frame_id=frame_id,
                timestamp=timestamp,
                telemetry=sample,
                sightings=sightings,
            )
            for alert in new_alerts:
                self.index.upsert_alert(alert)
                step_logs.append(self.logger.log_alert(alert, frame_id=frame_id))
            for alert in updated_alerts:
                self.index.upsert_alert(alert)

            yield FrameStepResult(
                frame_id=frame_id,
                timestamp=timestamp,
                zone=zone,
                new_alerts=new_alerts,
                log_entries=step_logs,
            )


def run_pipeline(
    frames: list[dict[str, Any]] | None = None,
    telemetry: list[dict[str, Any]] | None = None,
    db_path: str | Path = ":memory:",
    visit_gap_minutes: int = 30,
    rule_config: RuleConfig | None = None,
    use_llm_summary: bool = True,
) -> PipelineResult:
    """Run the full streaming pipeline and return indexed state + summary."""
    if frames is None or telemetry is None:
        loaded_frames, loaded_telemetry = load_dataset()
        frames = loaded_frames if frames is None else frames
        telemetry = loaded_telemetry if telemetry is None else telemetry

    pipeline = DroneSecurityPipeline(
        db_path=db_path,
        visit_gap_minutes=visit_gap_minutes,
        rule_config=rule_config,
    )
    for _ in pipeline.stream_ingest(frames, telemetry):
        pass

    stored_frames = pipeline.index.get_all_frames()
    stored_telemetry = pipeline.index.get_all_telemetry()
    summary, summary_mode = generate_summary(
        memory=pipeline.memory,
        alerts=pipeline.rules.alerts,
        frame_count=len(stored_frames),
        telemetry=stored_telemetry,
        use_llm=use_llm_summary,
    )

    return PipelineResult(
        index=pipeline.index,
        memory=pipeline.memory,
        logger=pipeline.logger,
        rules=pipeline.rules,
        alerts=pipeline.rules.alerts,
        logs=pipeline.logger.entries,
        frames=stored_frames,
        telemetry=stored_telemetry,
        summary=summary,
        summary_mode=summary_mode,
    )
