"""Conversational Q&A over ingested drone footage via tool calls and intent routing."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from agent.ingest import PipelineResult
from agent.llm import run_tool_loop


@dataclass
class QAResponse:
    """Answer payload including tools invoked and whether LLM or fallback answered."""

    answer: str
    tools_used: list[str] = field(default_factory=list)
    mode: str = "rule-based"


_TOOL_SPECS: list[dict[str, Any]] = [
    {
        "name": "query_by_time",
        "description": "Fetch video frames recorded between start and end (HH:MM or ISO timestamps).",
        "parameters": {
            "type": "object",
            "properties": {
                "start": {"type": "string", "description": "Start time, e.g. '00:00' or ISO timestamp."},
                "end": {"type": "string", "description": "End time, e.g. '05:00' or ISO timestamp."},
            },
            "required": ["start", "end"],
        },
    },
    {
        "name": "query_by_object",
        "description": "Fetch all detection events matching an object type, color, or make/model (e.g. 'truck', 'van', 'person', 'Ford F150').",
        "parameters": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Object type or description to search."},
            },
            "required": ["name"],
        },
    },
    {
        "name": "search_text",
        "description": "Full-text search frame descriptions using SQLite FTS5 (e.g. 'main gate', 'delivery', 'truck').",
        "parameters": {
            "type": "object",
            "properties": {
                "q": {"type": "string", "description": "Text search query."},
            },
            "required": ["q"],
        },
    },
    {
        "name": "get_alerts",
        "description": "Get security and telemetry alerts, optionally filtered by night hours (22:00-05:00) or severity.",
        "parameters": {
            "type": "object",
            "properties": {
                "night_only": {"type": "boolean", "description": "Filter to night hours (22:00-05:00)."},
                "severity": {"type": "string", "description": "Optional severity: CRITICAL, HIGH, MEDIUM, or LOW."},
            },
        },
    },
    {
        "name": "get_object_summary",
        "description": "Get tracked object memory stats: unique identities, visit counts, first/last seen, and dwell frames per zone.",
        "parameters": {"type": "object", "properties": {}},
    },
    {
        "name": "get_telemetry_summary",
        "description": "Get drone battery and altitude stats plus abnormal telemetry readings.",
        "parameters": {"type": "object", "properties": {}},
    },
]


def _build_tool_executor(result: PipelineResult):
    """Bind index and memory query tools to the current PipelineResult."""

    def execute(name: str, args: dict[str, Any]) -> Any:
        if name == "query_by_time":
            return result.index.query_by_time(
                str(args.get("start", "00:00")),
                str(args.get("end", "23:59")),
            )
        if name == "query_by_object":
            return result.index.query_by_object(str(args.get("name", "")))
        if name == "search_text":
            return result.index.search_text(str(args.get("q", "")))
        if name == "get_alerts":
            return result.index.query_alerts(
                severity=args.get("severity"),
                night_only=bool(args.get("night_only", False)),
            )
        if name == "get_object_summary":
            return result.memory.stats_summary()
        if name == "get_telemetry_summary":
            tel = result.telemetry
            if not tel:
                return {"samples": 0}
            min_batt = min(tel, key=lambda t: float(t["battery_pct"]))
            max_alt = max(tel, key=lambda t: float(t["altitude_m"]))
            return {
                "samples": len(tel),
                "min_battery": min_batt,
                "max_altitude": max_alt,
                "low_battery_frames": [t for t in tel if float(t["battery_pct"]) < 20.0],
                "high_altitude_frames": [t for t in tel if float(t["altitude_m"]) > 50.0],
            }
        return {"error": f"Unknown tool: {name}"}

    return execute


def _extract_object_target(q_low: str) -> str | None:
    """Identify the object phrase referenced in a natural-language question."""
    candidates = [
        ("ford f150", "Ford F150"),
        ("f150", "Ford F150"),
        ("pickup truck", "truck"),
        ("truck", "truck"),
        ("white van", "white van"),
        ("van", "van"),
        ("delivery", "delivery"),
        ("courier", "delivery"),
        ("passerby", "passerby"),
        ("person", "person"),
        ("people", "person"),
        ("vehicle", "vehicle"),
    ]
    for pattern, canonical in candidates:
        if pattern in q_low:
            return canonical
    return None


def _rule_based_answer(question: str, result: PipelineResult) -> QAResponse:
    """Deterministic intent router calling SQLite index and memory tools."""
    execute = _build_tool_executor(result)
    q = question.strip()
    q_low = q.lower()
    tools_used: list[str] = []

    # 1. List all objects seen in the video
    if any(
        phrase in q_low
        for phrase in (
            "what objects",
            "which objects",
            "objects were",
            "list objects",
            "what did the drone see",
            "everything detected",
        )
    ):
        tools_used.append("get_object_summary")
        stats = execute("get_object_summary", {})
        objs = stats["objects"]
        if not objs:
            return QAResponse("No objects were detected in the video.", tools_used)
        lines = [
            f"Tracked {stats['unique_objects']} unique objects across {stats['total_visits']} total visits:"
        ]
        for obj in objs:
            zones = ", ".join(
                f"{z} ({cnt}f)" for z, cnt in obj["dwell_frames_by_zone"].items()
            )
            lines.append(
                f"- **{obj['label']}** ({obj['object_type']}): {obj['visit_count']} visit(s), "
                f"{obj['total_frames']} frames [{obj['first_seen'][11:16]}–{obj['last_seen'][11:16]}], zones: {zones}"
            )
        return QAResponse("\n".join(lines), tools_used)

    # 2. Alert questions (night alerts, severity-specific, or all alerts)
    if any(w in q_low for w in ("alert", "alerts", "incident", "warning", "alarm", "loiter")):
        night_only = "night" in q_low or "midnight" in q_low
        severity = next(
            (s for s in ("critical", "high", "medium", "low") if s in q_low), None
        )
        tools_used.append("get_alerts")
        alerts = execute("get_alerts", {"night_only": night_only, "severity": severity})
        if not alerts:
            scope = "during night hours (22:00–05:00)" if night_only else "matching that filter"
            return QAResponse(f"No alerts were raised {scope}.", tools_used)
        heading = "Night alerts (22:00–05:00):" if night_only else "Security & telemetry alerts:"
        lines = [f"{heading} ({len(alerts)} total)"]
        for a in alerts:
            frames_str = ", ".join(a["evidence_frame_ids"])
            lines.append(
                f"- **[{a['severity']}]** `{a['rule_name']}` at {a['timestamp'][11:16]} — "
                f"{a['message']} (evidence: {frames_str}). *Action:* {a['recommended_action']}"
            )
        return QAResponse("\n".join(lines), tools_used)

    # 3. Count / frequency / entry questions ("How many times did the truck enter?")
    if any(w in q_low for w in ("how many", "count", "number of times", "times did")):
        target = _extract_object_target(q_low)
        if target:
            tools_used.extend(["query_by_object", "get_object_summary"])
            events = execute("query_by_object", {"name": target})
            matched_records = result.memory.find_objects(target)
            if not matched_records:
                return QAResponse(
                    f"No sightings matching '{target}' were found in the footage.",
                    tools_used,
                )
            parts: list[str] = []
            for rec in matched_records:
                visit_desc = "; ".join(
                    f"Visit {v['visit_num']} at {v['start_time'][11:16]}–{v['end_time'][11:16]} "
                    f"({', '.join(v['zones'])})"
                    for v in rec.visits
                )
                parts.append(
                    f"**{rec.label}** ({rec.object_type}) entered **{rec.visit_count}** time(s) "
                    f"across {len([e for e in events if e['identity'] == rec.identity])} detection events: {visit_desc}."
                )
            return QAResponse(" ".join(parts), tools_used)

    # 4. Telemetry / battery / altitude questions
    if any(w in q_low for w in ("battery", "altitude", "telemetry", "drone health")):
        tools_used.extend(["get_telemetry_summary", "get_alerts"])
        tel = execute("get_telemetry_summary", {})
        min_b = tel["min_battery"]
        max_a = tel["max_altitude"]
        lines = [
            f"Telemetry across {tel['samples']} samples: lowest battery was **{min_b['battery_pct']:.1f}%** at "
            f"{min_b['timestamp'][11:16]} ({min_b['zone']}), and peak altitude was **{max_a['altitude_m']:.1f} m** "
            f"at {max_a['timestamp'][11:16]} ({max_a['zone']})."
        ]
        if tel["low_battery_frames"]:
            times = ", ".join(f"{t['timestamp'][11:16]} ({t['battery_pct']}%)" for t in tel["low_battery_frames"])
            lines.append(f"- Low battery (<20%): {times}")
        if tel["high_altitude_frames"]:
            times = ", ".join(f"{t['timestamp'][11:16]} ({t['altitude_m']} m)" for t in tel["high_altitude_frames"])
            lines.append(f"- Abnormal altitude (>50 m): {times}")
        return QAResponse("\n".join(lines), tools_used)

    # 5. Time-range or specific time lookup ("between 00:00 and 00:15", "at 03:00")
    times = re.findall(r"\b(\d{1,2}:\d{2})\b", q_low)
    if times:
        start = times[0].zfill(5)
        end = times[1].zfill(5) if len(times) > 1 else start
        tools_used.append("query_by_time")
        frames = execute("query_by_time", {"start": start, "end": end})
        if not frames:
            return QAResponse(f"No frames recorded between {start} and {end}.", tools_used)
        lines = [f"Found {len(frames)} frame(s) between {start} and {end}:"]
        for f in frames[:12]:
            lines.append(f"- `{f['frame_id']}` ({f['timestamp'][11:16]}, {f['zone']}): {f['description']}")
        return QAResponse("\n".join(lines), tools_used)

    # 6. Object event lookup ("show all truck events", "white van", "delivery")
    target = _extract_object_target(q_low)
    if target:
        tools_used.append("query_by_object")
        events = execute("query_by_object", {"name": target})
        if events:
            lines = [f"Found {len(events)} event(s) for '{target}':"]
            for e in events:
                lines.append(f"- `{e['frame_id']}`: {e['log_line']} (Visit #{e['visit_num']})")
            return QAResponse("\n".join(lines), tools_used)

    # 7. FTS5 full-text fallback
    tools_used.append("search_text")
    hits = execute("search_text", {"q": q})
    if hits:
        lines = [f"Found {len(hits)} matching frame(s) via full-text search:"]
        for f in hits[:10]:
            lines.append(f"- `{f['frame_id']}` ({f['timestamp'][11:16]}, {f['zone']}): {f['description']}")
        return QAResponse("\n".join(lines), tools_used)

    # 8. Graceful overview fallback
    tools_used.append("get_object_summary")
    return QAResponse(
        f"I searched the footage but found no direct match for '{q}'. "
        f"Summary: {result.summary}",
        tools_used,
    )


def ask_agent(
    question: str,
    result: PipelineResult,
    use_llm: bool = True,
) -> QAResponse:
    """Answer a follow-up question via LLM tool-calling if configured, else rule-based tools."""
    if use_llm:
        system = (
            "You are a Drone Security Analyst Agent. Always call the provided SQLite and memory "
            "tools to verify facts before answering. Be concise, cite exact timestamps, zones, "
            "visit counts, and alert severities."
        )
        llm_out = run_tool_loop(
            question=question,
            system=system,
            tool_specs=_TOOL_SPECS,
            tool_executor=_build_tool_executor(result),
        )
        if llm_out is not None:
            answer, tools_used, provider = llm_out
            return QAResponse(answer=answer, tools_used=tools_used, mode=provider)

    return _rule_based_answer(question, result)


def answer_question(
    question: str,
    result: PipelineResult,
    use_llm: bool = True,
) -> str:
    """Convenience wrapper returning the answer text directly."""
    return ask_agent(question, result, use_llm=use_llm).answer
