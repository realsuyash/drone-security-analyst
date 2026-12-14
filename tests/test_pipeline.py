"""End-to-end tests for the Drone Security Analyst Agent pipeline."""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from agent.ingest import PipelineResult, run_pipeline
from agent.qa import answer_question, ask_agent
from data.scenario import load_dataset


@pytest.fixture()
def pipeline_result(tmp_path) -> Iterator[PipelineResult]:
    """Run the full pipeline once per test against an isolated temp SQLite DB."""
    db_file = tmp_path / "test_security.db"
    result = run_pipeline(db_path=db_file, use_llm_summary=False)
    yield result
    result.index.close()


def test_truck_logged_correctly_with_zone_and_time(pipeline_result: PipelineResult) -> None:
    """Blue Ford F150 sightings appear in human-readable logs with accurate zones and times."""
    detection_logs = [
        entry
        for entry in pipeline_result.logs
        if entry.level == "DETECTION" and "Blue Ford F150" in entry.message
    ]
    assert len(detection_logs) == 6
    messages = [e.message for e in detection_logs]
    assert "Blue Ford F150 spotted at main gate, 08:00." in messages
    assert "Blue Ford F150 spotted at garage, 08:05." in messages
    assert "Blue Ford F150 spotted at main gate, 16:00." in messages
    assert "Blue Ford F150 spotted at garage, 16:05." in messages


def test_truck_visit_count_is_two(pipeline_result: PipelineResult) -> None:
    """Object memory tracks morning and afternoon Blue Ford F150 entries as 2 separate visits."""
    trucks = pipeline_result.memory.find_objects("truck")
    assert len(trucks) == 1
    truck = trucks[0]
    assert truck.label == "Blue Ford F150"
    assert truck.visit_count == 2
    assert truck.total_frames == 6
    assert truck.dwell_frames_by_zone == {"main gate": 2, "driveway": 2, "garage": 2}


def test_midnight_loitering_alert_raised(pipeline_result: PipelineResult) -> None:
    """Person appearing in 6 consecutive frames at main gate (00:00-00:10) triggers loitering alert."""
    loiter_alerts = [a for a in pipeline_result.alerts if a.rule_name == "loitering"]
    assert len(loiter_alerts) == 1
    alert = loiter_alerts[0]
    assert alert.zone == "main gate"
    assert alert.severity in {"HIGH", "CRITICAL"}
    assert "00:02" in alert.message
    assert len(alert.evidence_frame_ids) == 6
    assert alert.recommended_action


def test_single_frame_gate_person_at_1400_does_not_alert(
    pipeline_result: PipelineResult,
) -> None:
    """False-positive single-frame passerby at main gate at 14:00 must NOT raise any alert."""
    gate_1400_frame = [
        f for f in pipeline_result.frames if f["timestamp"].endswith("14:00:00")
    ][0]
    assert gate_1400_frame["frame_id"] == "frame_038"

    for alert in pipeline_result.alerts:
        assert gate_1400_frame["frame_id"] not in alert.evidence_frame_ids
        assert "14:00" not in alert.timestamp


def test_delivery_person_at_midday_does_not_alert(
    pipeline_result: PipelineResult,
) -> None:
    """Benign midday delivery courier at front door must NOT raise any alert."""
    delivery_frame = [
        f for f in pipeline_result.frames if f["timestamp"].endswith("12:15:00")
    ][0]
    assert delivery_frame["zone"] == "front door"

    for alert in pipeline_result.alerts:
        assert delivery_frame["frame_id"] not in alert.evidence_frame_ids
        assert alert.zone != "front door"


def test_unknown_van_alert_at_night(pipeline_result: PipelineResult) -> None:
    """Unknown white van at perimeter fence at 03:00 triggers night perimeter alert."""
    van_alerts = [
        a
        for a in pipeline_result.alerts
        if a.rule_name == "unknown_vehicle_perimeter_night"
    ]
    assert len(van_alerts) == 1
    alert = van_alerts[0]
    assert alert.zone == "perimeter fence"
    assert "03:00" in alert.timestamp
    assert "white van" in alert.message.lower()
    assert alert.evidence_frame_ids == ["frame_012", "frame_013"]


def test_low_battery_and_abnormal_altitude_alerts(
    pipeline_result: PipelineResult,
) -> None:
    """Telemetry rules catch battery < 20% and abnormal altitude spike independently."""
    battery_alerts = [a for a in pipeline_result.alerts if a.rule_name == "low_battery"]
    altitude_alerts = [
        a for a in pipeline_result.alerts if a.rule_name == "abnormal_altitude"
    ]
    assert len(battery_alerts) == 1
    assert "18:30" in battery_alerts[0].message
    assert battery_alerts[0].evidence_frame_ids == ["frame_049", "frame_050"]

    assert len(altitude_alerts) == 1
    assert "68.5 m" in altitude_alerts[0].message
    assert altitude_alerts[0].evidence_frame_ids == ["frame_054"]


def test_query_by_object_truck_returns_right_events(
    pipeline_result: PipelineResult,
) -> None:
    """query_by_object('truck') returns all 6 Blue Ford F150 events and excludes vans."""
    events = pipeline_result.index.query_by_object("truck")
    assert len(events) == 6
    assert all(e["object_type"] == "truck" for e in events)
    assert all(e["make_model"] == "Ford F150" for e in events)
    assert {e["visit_num"] for e in events} == {1, 2}


def test_query_by_time_and_fts5_search(pipeline_result: PipelineResult) -> None:
    """query_by_time and FTS5 search_text return expected chronological frame slices."""
    midnight_frames = pipeline_result.index.query_by_time("00:00", "00:10")
    assert len(midnight_frames) == 6
    assert all(f["zone"] == "main gate" for f in midnight_frames)

    iso_afternoon = pipeline_result.index.query_by_time(
        "2026-06-15T16:00:00", "2026-06-15T16:05:00"
    )
    assert len(iso_afternoon) == 3

    fts_trucks = pipeline_result.index.search_text("show all truck events")
    assert len(fts_trucks) == 6
    assert all("Ford F150" in f["description"] for f in fts_trucks)


def test_qa_returns_right_counts_and_night_alerts(
    pipeline_result: PipelineResult,
) -> None:
    """Q&A agent answers truck count, object inventory, and night alerts accurately."""
    truck_resp = ask_agent(
        "How many times did the truck enter?", pipeline_result, use_llm=False
    )
    assert "2" in truck_resp.answer
    assert "Blue Ford F150" in truck_resp.answer
    assert "query_by_object" in truck_resp.tools_used

    objects_ans = answer_question(
        "What objects were in the video?", pipeline_result, use_llm=False
    )
    assert "Blue Ford F150" in objects_ans
    assert "Unknown white van" in objects_ans

    night_ans = answer_question(
        "What alerts happened at night?", pipeline_result, use_llm=False
    )
    assert "loitering" in night_ans
    assert "unknown_vehicle_perimeter_night" in night_ans
    assert "low_battery" not in night_ans


def test_streaming_ingest_sorts_out_of_order_inputs(tmp_path) -> None:
    """Ingest sorts frames and telemetry chronologically even when received out of order."""
    frames, telemetry = load_dataset()
    reversed_frames = list(reversed(frames))
    reversed_telemetry = list(reversed(telemetry))
    result = run_pipeline(
        frames=reversed_frames,
        telemetry=reversed_telemetry,
        db_path=tmp_path / "shuffled.db",
        use_llm_summary=False,
    )
    try:
        timestamps = [f["timestamp"] for f in result.frames]
        assert timestamps == sorted(timestamps)
        assert result.memory.find_objects("truck")[0].visit_count == 2
    finally:
        result.index.close()
