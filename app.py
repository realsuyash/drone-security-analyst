"""Drone Security Analyst Agent — Streamlit Dashboard.

Run locally with:
    streamlit run app.py
"""

from __future__ import annotations

import html
import json

import altair as alt
import pandas as pd
import streamlit as st

from agent.ingest import PipelineResult, run_pipeline
from agent.llm import get_llm_config
from agent.qa import ask_agent

st.set_page_config(
    page_title="Drone Security Analyst Agent",
    page_icon="🛸",
    layout="wide",
)

SEVERITY_COLORS = {
    "CRITICAL": "#EF4444",
    "HIGH": "#F97316",
    "MEDIUM": "#F59E0B",
    "LOW": "#38BDF8",
}

SEVERITY_ORDER = ["CRITICAL", "HIGH", "MEDIUM", "LOW"]

EXAMPLE_QUESTIONS = [
    "What objects were in the video?",
    "How many times did the truck enter?",
    "What alerts happened at night?",
    "Show all truck events",
    "What happened between 00:00 and 00:15?",
    "What battery or altitude issues happened?",
]

ARCHITECTURE_DIAGRAM = """
+-----------------------------------------------------------------------+
|  1. Simulated 24h Input Stream (data/scenario.py)                     |
|     frames.json (~60 frames) + telemetry.json (alt, battery, speed)   |
+-----------------------------------+-----------------------------------+
                                    |  sorted chronologically (one frame at a time)
                                    v
+-----------------------------------------------------------------------+
|  2. Streaming Ingestion (agent/ingest.py)                             |
|     +-- agent/memory.py : ObjectTracker (identity, visits, dwell)     |
|     +-- agent/logger.py : EventLogger ("Blue Ford F150 spotted...")   |
|     +-- agent/rules.py  : RuleEngine (6 rules, episode dedup)         |
+-----------------------------------+-----------------------------------+
                                    |  persisted per frame
                                    v
+-----------------------------------------------------------------------+
|  3. SQLite + FTS5 Index (agent/index.py)                              |
|     Tables: frames, events, alerts, telemetry, frames_fts (FTS5)      |
|     Tools : query_by_time, query_by_object, search_text, query_alerts |
+-----------------------------------+-----------------------------------+
                                    |
          +-------------------------+-------------------------+
          v                                                   v
+-----------------------------+               +-----------------------------+
| 4a. Summary (agent/summary) |               | 4b. Follow-up Q&A (agent/qa)|
| LLM if key set, else        |               | LLM tool-calling if key set,|
| deterministic template      |               | else rule-based tool router |
+-----------------------------+               +-----------------------------+
                                    |
                                    v
+-----------------------------------------------------------------------+
|  5. Streamlit Dashboard (app.py, cached via @st.cache_resource)       |
|  Overview | Alerts | Logs | Frame Index | Ask Agent | Telemetry | Arch|
+-----------------------------------------------------------------------+
"""


def _inject_styles() -> None:
    """Apply subtle dark-mode card and badge styling."""
    st.markdown(
        """
        <style>
        .summary-banner {
            background: linear-gradient(135deg, #131A26 0%, #172235 100%);
            border: 1px solid #263449;
            border-left: 4px solid #38BDF8;
            border-radius: 10px;
            padding: 1rem 1.25rem;
            margin-bottom: 1rem;
        }
        .alert-card {
            background-color: #131A26;
            border: 1px solid #222C3C;
            border-radius: 10px;
            padding: 0.9rem 1.1rem;
            margin-bottom: 0.75rem;
        }
        .sev-badge {
            display: inline-block;
            padding: 0.15rem 0.55rem;
            border-radius: 999px;
            font-size: 0.75rem;
            font-weight: 700;
            letter-spacing: 0.04em;
            color: #0B0F17;
        }
        .meta-muted {
            color: #9CA3AF;
            font-size: 0.85rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource
def get_pipeline() -> PipelineResult:
    """Run the streaming pipeline once per app worker and cache the indexed result."""
    return run_pipeline(db_path=":memory:", use_llm_summary=True)


def _render_overview(result: PipelineResult) -> None:
    st.markdown(
        f"""
        <div class="summary-banner">
            <div class="meta-muted">24-Hour Video Summary ({html.escape(result.summary_mode)} mode)</div>
            <div style="font-size:1.05rem; margin-top:0.35rem; line-height:1.5;">
                {html.escape(result.summary)}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    records = result.memory.all_records()
    min_batt = min((float(t["battery_pct"]) for t in result.telemetry), default=100.0)
    max_alt = max((float(t["altitude_m"]) for t in result.telemetry), default=0.0)

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Frames Analyzed", len(result.frames))
    c2.metric("Tracked Objects", len(records))
    c3.metric("Total Visits", sum(r.visit_count for r in records))
    c4.metric("Total Alerts", len(result.alerts))
    c5.metric("Min Battery / Max Alt", f"{min_batt:.0f}% / {max_alt:.0f}m")

    col_left, col_right = st.columns([1, 1.4])
    with col_left:
        st.subheader("Alerts by Severity")
        sev_df = pd.DataFrame(
            [
                {
                    "Severity": sev,
                    "Count": sum(1 for a in result.alerts if a.severity == sev),
                    "Color": SEVERITY_COLORS[sev],
                }
                for sev in SEVERITY_ORDER
            ]
        )
        chart = (
            alt.Chart(sev_df)
            .mark_bar(cornerRadiusTopRight=5, cornerRadiusBottomRight=5)
            .encode(
                x=alt.X("Count:Q", axis=alt.Axis(tickMinStep=1, title="Alert Count")),
                y=alt.Y("Severity:N", sort=SEVERITY_ORDER, title=None),
                color=alt.Color(
                    "Severity:N",
                    scale=alt.Scale(
                        domain=SEVERITY_ORDER,
                        range=[SEVERITY_COLORS[s] for s in SEVERITY_ORDER],
                    ),
                    legend=None,
                ),
                tooltip=["Severity", "Count"],
            )
            .properties(height=220)
        )
        st.altair_chart(chart, width="stretch")

    with col_right:
        st.subheader("Tracked Object Memory")
        mem_rows = [
            {
                "Object": r.label,
                "Type": r.object_type,
                "Visits": r.visit_count,
                "Frames": r.total_frames,
                "First Seen": r.first_seen[11:16],
                "Last Seen": r.last_seen[11:16],
                "Zone Dwell (frames)": ", ".join(
                    f"{z}: {cnt}" for z, cnt in r.dwell_frames_by_zone.items()
                ),
            }
            for r in records
        ]
        st.dataframe(pd.DataFrame(mem_rows), width="stretch", hide_index=True)


def _render_alerts(result: PipelineResult) -> None:
    st.subheader("Security & Telemetry Alerts")
    sev_filter = st.multiselect(
        "Filter by severity",
        options=SEVERITY_ORDER,
        default=SEVERITY_ORDER,
    )
    filtered = [a for a in result.alerts if a.severity in sev_filter]
    if not filtered:
        st.info("No alerts match the selected severity filter.")
        return

    for alert in filtered:
        color = SEVERITY_COLORS.get(alert.severity, "#9CA3AF")
        evidence = ", ".join(alert.evidence_frame_ids)
        st.markdown(
            f"""
            <div class="alert-card" style="border-left: 4px solid {color};">
                <div style="display:flex; justify-content:space-between; align-items:center; gap:0.5rem;">
                    <div>
                        <span class="sev-badge" style="background-color:{color};">{html.escape(alert.severity)}</span>
                        <strong style="margin-left:0.5rem;">{html.escape(alert.rule_name)}</strong>
                        <span class="meta-muted" style="margin-left:0.5rem;">• {html.escape(alert.zone)}</span>
                    </div>
                    <span class="meta-muted">{html.escape(alert.timestamp[11:16])} ({html.escape(alert.alert_id)})</span>
                </div>
                <div style="margin-top:0.5rem; font-size:0.98rem;">{html.escape(alert.message)}</div>
                <div class="meta-muted" style="margin-top:0.4rem;">
                    <strong>Evidence frames:</strong> {html.escape(evidence)}
                </div>
                <div style="margin-top:0.35rem; color:#BAE6FD; font-size:0.9rem;">
                    <strong>Recommended action:</strong> {html.escape(alert.recommended_action)}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def _render_logs(result: PipelineResult) -> None:
    st.subheader("Chronological Event Timeline")
    col1, col2 = st.columns([1, 1])
    with col1:
        levels = st.multiselect(
            "Log level",
            options=["ALERT", "DETECTION", "PATROL"],
            default=["ALERT", "DETECTION"],
        )
    with col2:
        all_zones = sorted({entry.zone for entry in result.logs})
        selected_zones = st.multiselect("Zone", options=all_zones, default=all_zones)

    filtered = [
        {
            "Time": e.timestamp[11:16],
            "Frame": e.frame_id,
            "Level": e.level,
            "Zone": e.zone,
            "Log Message": e.message,
        }
        for e in result.logs
        if e.level in levels and e.zone in selected_zones
    ]
    st.caption(f"Showing {len(filtered)} log entries")
    st.dataframe(pd.DataFrame(filtered), width="stretch", hide_index=True)


def _render_frame_index(result: PipelineResult) -> None:
    st.subheader("SQLite + FTS5 Frame Index")
    times = [f["timestamp"][11:16] for f in result.frames]
    object_options = ["All"] + sorted(
        {r.object_type for r in result.memory.all_records()}
        | {r.label for r in result.memory.all_records()}
    )

    c1, c2, c3 = st.columns([1.4, 1, 1.4])
    with c1:
        start_t, end_t = st.select_slider(
            "Time range (HH:MM)",
            options=times,
            value=(times[0], times[-1]),
        )
    with c2:
        obj_choice = st.selectbox("Filter by object", options=object_options)
    with c3:
        search_q = st.text_input(
            "Full-text search (FTS5)",
            placeholder="e.g. truck, white van, main gate, package",
        )

    time_frames = result.index.query_by_time(start_t, end_t)
    allowed_ids = {f["frame_id"] for f in time_frames}

    if obj_choice != "All":
        obj_frame_ids = {e["frame_id"] for e in result.index.query_by_object(obj_choice)}
        allowed_ids &= obj_frame_ids

    if search_q.strip():
        fts_ids = {f["frame_id"] for f in result.index.search_text(search_q)}
        allowed_ids &= fts_ids

    rows = [
        {
            "Frame ID": f["frame_id"],
            "Time": f["timestamp"][11:16],
            "Zone": f["zone"],
            "Description": f["description"],
            "Detections": ", ".join(
                f"{d['color']} {d['make_model']} ({d['object_type']})"
                for d in f["detections"]
            )
            or "None",
        }
        for f in time_frames
        if f["frame_id"] in allowed_ids
    ]
    st.caption(f"{len(rows)} matching frames")
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)


def _render_ask_agent(result: PipelineResult) -> None:
    st.subheader("Ask the Security Analyst Agent")
    provider, _ = get_llm_config()
    mode_label = (
        f"LLM tool-calling active ({provider})"
        if provider
        else "Offline rule-based tool router active (set ANTHROPIC_API_KEY or GEMINI_API_KEY to enable LLM)"
    )
    st.caption(mode_label)

    if "qa_history" not in st.session_state:
        st.session_state.qa_history = []

    st.markdown("**Try an example question:**")
    btn_cols = st.columns(3)
    queued_prompt: str | None = None
    for idx, q_text in enumerate(EXAMPLE_QUESTIONS):
        if btn_cols[idx % 3].button(q_text, key=f"example_q_{idx}", use_container_width=True):
            queued_prompt = q_text

    user_prompt = st.chat_input("Ask about objects, visits, alerts, telemetry, or times...")
    prompt = queued_prompt or user_prompt

    if prompt:
        resp = ask_agent(prompt, result, use_llm=True)
        st.session_state.qa_history.append(
            {
                "question": prompt,
                "answer": resp.answer,
                "tools": resp.tools_used,
                "mode": resp.mode,
            }
        )

    for turn in st.session_state.qa_history:
        with st.chat_message("user"):
            st.markdown(turn["question"])
        with st.chat_message("assistant"):
            st.markdown(turn["answer"])
            tools = ", ".join(turn["tools"]) if turn["tools"] else "none"
            st.caption(f"Mode: `{turn['mode']}` | Tools: `{tools}`")


def _render_telemetry(result: PipelineResult) -> None:
    st.subheader("Drone Telemetry & Anomaly Markers")
    tel_df = pd.DataFrame(result.telemetry)
    tel_df["dt"] = pd.to_datetime(tel_df["timestamp"])

    batt_alert_ids = {
        fid
        for a in result.alerts
        if a.rule_name == "low_battery"
        for fid in a.evidence_frame_ids
    }
    alt_alert_ids = {
        fid
        for a in result.alerts
        if a.rule_name == "abnormal_altitude"
        for fid in a.evidence_frame_ids
    }

    tel_df["low_battery_alert"] = tel_df["frame_id"].isin(batt_alert_ids)
    tel_df["altitude_alert"] = tel_df["frame_id"].isin(alt_alert_ids)

    # Altitude chart with 50m safe-ceiling line and red anomaly markers
    alt_line = (
        alt.Chart(tel_df)
        .mark_line(color="#38BDF8", strokeWidth=2.5)
        .encode(
            x=alt.X("dt:T", title="Time"),
            y=alt.Y("altitude_m:Q", title="Altitude (m)"),
            tooltip=["frame_id", "timestamp", "zone", "altitude_m"],
        )
    )
    alt_pts = (
        alt.Chart(tel_df[tel_df["altitude_alert"]])
        .mark_point(color="#EF4444", size=140, filled=True)
        .encode(
            x="dt:T",
            y="altitude_m:Q",
            tooltip=["frame_id", "timestamp", "zone", "altitude_m"],
        )
    )
    alt_rule = (
        alt.Chart(pd.DataFrame({"y": [50.0]}))
        .mark_rule(color="#F59E0B", strokeDash=[5, 5])
        .encode(y="y:Q")
    )
    st.markdown("**Altitude (m)** — dashed amber line = 50 m patrol ceiling; red dot = alert")
    st.altair_chart((alt_line + alt_rule + alt_pts).properties(height=260), width="stretch")

    # Battery chart with 20% threshold line and red low-battery markers
    batt_line = (
        alt.Chart(tel_df)
        .mark_line(color="#34D399", strokeWidth=2.5)
        .encode(
            x=alt.X("dt:T", title="Time"),
            y=alt.Y("battery_pct:Q", title="Battery (%)", scale=alt.Scale(domain=[0, 100])),
            tooltip=["frame_id", "timestamp", "zone", "battery_pct"],
        )
    )
    batt_pts = (
        alt.Chart(tel_df[tel_df["low_battery_alert"]])
        .mark_point(color="#EF4444", size=140, filled=True)
        .encode(
            x="dt:T",
            y="battery_pct:Q",
            tooltip=["frame_id", "timestamp", "zone", "battery_pct"],
        )
    )
    batt_rule = (
        alt.Chart(pd.DataFrame({"y": [20.0]}))
        .mark_rule(color="#EF4444", strokeDash=[5, 5])
        .encode(y="y:Q")
    )
    st.markdown("**Battery (%)** — dashed red line = 20% RTH threshold; red dots = low battery alerts")
    st.altair_chart((batt_line + batt_rule + batt_pts).properties(height=260), width="stretch")


def _render_architecture() -> None:
    st.subheader("Pipeline Architecture")
    st.code(ARCHITECTURE_DIAGRAM.strip("\n"), language="text")
    st.markdown(
        """
        **Design Highlights:**
        - **Deterministic Core, Optional LLM:** Object tracking, rule evaluation, SQLite FTS5 indexing, and intent-routed Q&A run offline without any API keys. Setting `ANTHROPIC_API_KEY` or `GEMINI_API_KEY` enables natural-language summarization and LLM tool-calling Q&A.
        - **Stateful Streaming Ingestion:** Frames and telemetry are sorted chronologically and streamed one at a time through `ObjectTracker` (`visit_gap_minutes=30`) and `RuleEngine` (episode deduplication prevents alert spam on consecutive frames).
        - **Embedded Storage:** SQLite + FTS5 provides zero-ops persistence and fast time, object, and full-text queries without an external vector DB service.
        """
    )


def main() -> None:
    _inject_styles()
    st.title("🛸 Drone Security Analyst Agent")
    st.caption("Autonomous 24-hour property surveillance stream analyzer • SQLite FTS5 • Rule + Optional LLM")

    result = get_pipeline()

    tabs = st.tabs(
        [
            "Overview",
            "Alerts",
            "Logs",
            "Frame Index",
            "Ask the Agent",
            "Telemetry",
            "Architecture",
        ]
    )
    with tabs[0]:
        _render_overview(result)
    with tabs[1]:
        _render_alerts(result)
    with tabs[2]:
        _render_logs(result)
    with tabs[3]:
        _render_frame_index(result)
    with tabs[4]:
        _render_ask_agent(result)
    with tabs[5]:
        _render_telemetry(result)
    with tabs[6]:
        _render_architecture()


if __name__ == "__main__":
    main()
