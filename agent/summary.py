"""One-sentence video summary generator (LLM when configured, else template)."""

from __future__ import annotations

from collections import Counter
from typing import Any

from agent.llm import generate_text
from agent.memory import ObjectTracker
from agent.rules import Alert


def build_template_summary(
    memory: ObjectTracker,
    alerts: list[Alert],
    frame_count: int,
    telemetry: list[dict[str, Any]],
) -> str:
    """Build a factual one-sentence summary directly from memory and alert stats."""
    records = memory.all_records()
    total_visits = sum(r.visit_count for r in records)

    # Highlight notable multi-visit or vehicle identities cleanly.
    notable_parts: list[str] = []
    for rec in records:
        if rec.visit_count > 1:
            notable_parts.append(f"{rec.label} ({rec.visit_count} visits)")
        elif rec.object_type in {"van", "truck"} or rec.make_model == "unknown":
            notable_parts.append(rec.label)
    highlights = ", ".join(notable_parts[:3]) if notable_parts else "routine detections"

    sev_counts = Counter(a.severity for a in alerts)
    sev_order = [
        f"{sev_counts[s]} {s.lower()}"
        for s in ("CRITICAL", "HIGH", "MEDIUM", "LOW")
        if sev_counts.get(s)
    ]
    sev_text = ", ".join(sev_order) if sev_order else "none"

    min_batt = min((float(t["battery_pct"]) for t in telemetry), default=100.0)
    max_alt = max((float(t["altitude_m"]) for t in telemetry), default=0.0)

    return (
        f"Across {frame_count} frames in 24 hours, the drone tracked {len(records)} unique objects "
        f"across {total_visits} visits (including {highlights}) and raised {len(alerts)} alerts "
        f"({sev_text}), with telemetry reaching {min_batt:.1f}% minimum battery and "
        f"{max_alt:.1f} m peak altitude."
    )


def generate_summary(
    memory: ObjectTracker,
    alerts: list[Alert],
    frame_count: int,
    telemetry: list[dict[str, Any]],
    use_llm: bool = True,
) -> tuple[str, str]:
    """Return (one_sentence_summary, mode) where mode is 'anthropic', 'gemini', or 'template'."""
    fallback = build_template_summary(memory, alerts, frame_count, telemetry)
    if not use_llm:
        return fallback, "template"

    from agent.llm import get_llm_config

    provider, _ = get_llm_config()
    if not provider:
        return fallback, "template"

    stats = memory.stats_summary()
    alert_lines = [f"- [{a.severity}] {a.message}" for a in alerts]
    prompt = (
        "Summarize this 24-hour drone security patrol in EXACTLY ONE concise, factual sentence.\n"
        f"Frames processed: {frame_count}\n"
        f"Tracked objects summary: {stats}\n"
        f"Alerts:\n" + ("\n".join(alert_lines) if alert_lines else "None")
    )
    system = (
        "You are a concise drone security analyst. Output exactly one plain sentence "
        "covering key objects, visit counts, and alerts without markdown or preamble."
    )
    llm_text = generate_text(prompt, system=system)
    if llm_text:
        # Enforce single-line cleanliness in case the model returns extra spacing.
        one_line = " ".join(llm_text.splitlines()).strip()
        return one_line, provider
    return fallback, "template"
