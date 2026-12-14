# Drone Security Analyst Agent — Engineering Report Draft

## 1. Problem & Feature Spec

Autonomous security drones generate continuous video frames and flight telemetry across 24-hour property patrols. Operators cannot manually scrub hours of footage to answer basic security questions ("Did anyone loiter at night?", "How many times did the blue truck enter?", "Did battery or altitude go out of bounds?").

### Core Requirements (3 Pillars)

1. **Streaming Event Ingestion & Object Memory (`agent/ingest.py`, `agent/memory.py`, `agent/logger.py`):**
   - Consume frames and telemetry in strict chronological order one frame at a time.
   - Maintain canonical object identity (`object_type + color + make_model`), first/last timestamps, zone dwell counts, and visit counting separated by configurable time gaps (`visit_gap_minutes=30`), plus human-readable timeline logs (`"Blue Ford F150 spotted at garage, 08:05."`).
2. **Real-Time Configurable Rule Engine (`agent/rules.py`):**
   - Detect high-precision security and flight-safety anomalies with severity levels (`CRITICAL`, `HIGH`, `MEDIUM`, `LOW`), evidence frame IDs, and recommended actions across 6 rules: night restricted-zone presence (22:00–05:00), multi-frame loitering (`>= 3` consecutive frames), unknown night perimeter vehicle, low battery (`< 20%`), abnormal altitude drift (`>= 15 m` delta or outside `[10 m, 50 m]`), and repeated vehicle visits (`>= 2`).
   - Suppress false positives (midday benign deliveries, single-frame daytime passersby) and deduplicate consecutive frames into single incident episodes.
3. **Searchable Index, Summary & Interactive Q&A (`agent/index.py`, `agent/summary.py`, `agent/qa.py`, `app.py`):**
   - Persist frames, events, alerts, telemetry, and an FTS5 full-text index in SQLite supporting `query_by_time`, `query_by_object`, and `search_text`.
   - Deliver a one-sentence executive summary, follow-up Q&A backed by index tools (LLM tool-calling when configured, rule-based routing offline), and a dark-mode 7-tab Streamlit dashboard.

---

## 2. Architecture & Data Flow

```text
data/frames.json + data/telemetry.json (60 frames across 24h)
        │
        ▼  chronological sort & pairing (agent/ingest.py)
Stream Processor (one frame at a time)
   ├──► ObjectTracker (agent/memory.py)  ──► visit counts, zone dwell, loitering streaks
   ├──► EventLogger   (agent/logger.py)  ──► "Blue Ford F150 spotted at garage, 08:05."
   └──► RuleEngine    (agent/rules.py)   ──► Alert objects + episode deduplication
        │
        ▼
SecurityIndex (agent/index.py — SQLite + FTS5)
   ├── Tables: frames, events, alerts, telemetry
   ├── FTS5  : frames_fts(frame_id UNINDEXED, description)
   └── Tools : query_by_time(), query_by_object(), search_text(), query_alerts()
        │
        ├──► summary.py ──► 1-sentence overview (LLM or template)
        ├──► qa.py      ──► Tool-calling agent (LLM or deterministic intent router)
        └──► app.py     ──► Streamlit dashboard (cached via @st.cache_resource)
```

---

## 3. Design Choices

### Deterministic Rules vs. LLM Reasoning
- **Rules for Ingestion, Memory, and Alerts:** Security alerting (loitering thresholds, night hours 22:00–05:00, `<20%` battery, altitude spikes) must be **deterministic, auditable, sub-millisecond, and zero-cost per frame**. Running an LLM on every frame would introduce latency, non-determinism, and unnecessary API cost while making threshold tuning brittle.
- **LLM Strictly Optional at the Presentation/Query Layer:** Anthropic or Gemini is used *only* for (a) turning structured stats into a fluent one-sentence overview and (b) translating free-form operator questions into SQLite/memory tool calls. When no key is present, template summarization and rule-based intent routing call the exact same index tools so 100% of core functionality works offline.
- **Minimal Dependency Footprint:** Calling Anthropic/Gemini REST endpoints with `requests` (already bundled with Streamlit) avoids heavy SDK dependencies and keeps `requirements.txt` to just `streamlit` and `pytest`.

### SQLite + FTS5 vs. External Vector Database
- **Why SQLite + FTS5 Now:** For a single property's 24-hour structured patrol log (~60–10,000 frames), SQLite requires zero external services, deploys natively on Streamlit Community Cloud, supports exact relational filtering (`timestamp BETWEEN ...`, `object_type = 'truck'`, severity joins), and provides built-in BM25 keyword ranking via FTS5.
- **Trade-off:** Pure FTS5 matches lexical tokens rather than semantic similarity (e.g., querying `"suspicious prowler"` won't match `"person pacing"` without synonyms or embeddings). We mitigate common queries via object-category aliases (`"vehicle"` -> truck/van) and stop-word cleanup (`"show all truck events"` -> `"truck"`).

---

## 4. How It Scales to Production (100 Drones)

To scale from 1 simulated drone stream to a 100-drone multi-site fleet:

1. **Live RTSP Ingestion & Keyframe Sampling:** Replace JSON batch replay with edge or regional ingest workers consuming RTSP/WebRTC streams, running lightweight motion/change detection and sampling keyframes (e.g., 1 fps on motion, 0.1 fps idle) instead of indexing redundant static frames.
2. **Decoupled Message Queue:** Publish sampled keyframes + MAVLink/telemetry packets to a partitioned message bus (Kafka / NATS / SQS) keyed by `site_id:drone_id` so frame ordering per drone is preserved while scaling consumers horizontally.
3. **Stateful Stream Workers:** Partition `ObjectTracker` and `RuleEngine` state in Redis or Flink keyed by `site_id:drone_id` (with TTLs on inactive tracks) so horizontal workers stay fault-tolerant.
4. **Vector Store + Object Storage:** Store raw JPEGs/clips in S3/GCS, write structured events/alerts to Postgres/TimescaleDB (partitioned by `site_id` and `date`), and index CLIP/VLM embeddings in pgvector/Qdrant partitioned by `site_id` for semantic search (`"person carrying ladder near fence"`).
5. **Per-Site Partitioning & RBAC:** Isolate databases, FTS/vector namespaces, and rule configs per customer site (`RuleConfig` per property) for tenant security and predictable query latency.

---

## 5. Testing

Automated verification uses `pytest` (`tests/test_pipeline.py` and `tests/test_app.py`), running against isolated temporary SQLite databases and Streamlit `AppTest`:

- **Ingestion & Memory:** Out-of-order stream sorting, `"Blue Ford F150"` log formatting with exact zone/time, `visit_count == 2` across morning (`08:00`) and afternoon (`16:00`) entries.
- **Alert Precision & False-Positive Suppression:** Midnight loitering (`00:00–00:10`, 6 frames) raises `CRITICAL` loitering + `HIGH` night restricted-zone alerts; unknown white van (`03:00`) raises `HIGH` perimeter alert; battery `<20%` (`18:30`) raises `HIGH` low-battery alert; altitude climb (`68.5 m` at `20:15`) raises `MEDIUM` alert; **both** midday delivery courier (`12:15`) and single-frame daytime gate passerby (`14:00`) produce **0 alerts**.
- **Index & Q&A:** `query_by_object("truck")`, `query_by_time`, `search_text("show all truck events")`, and `ask_agent` answers for truck count, tracked objects, and night alerts.
- **Dashboard Smoke Test:** `AppTest` verifies all 7 tabs render with zero exceptions and validates interactive chat + FTS5 filtering.

---

## 6. Example Outputs

Observed from running the offline pipeline on the 60-frame scenario:

- **One-Sentence Summary (template mode):**
  `Across 60 frames in 24 hours, the drone tracked 5 unique objects across 6 visits (including Unknown dark person, Unknown white van, Blue Ford F150 (2 visits)) and raised 6 alerts (1 critical, 3 high, 1 medium, 1 low), with telemetry reaching 16.0% minimum battery and 68.5 m peak altitude.`
- **Sample Timeline Logs:**
  - `Blue Ford F150 spotted at main gate, 08:00.`
  - `Blue Ford F150 spotted at driveway, 08:02.`
  - `Blue Ford F150 spotted at garage, 08:05.`
- **Alerts Raised:**
  - `[HIGH] person_restricted_night` (`00:00`, `main gate`) — evidence `frame_001`..`frame_006`
  - `[CRITICAL] loitering` (`00:02`, `main gate`) — `"Person loitering at main gate, 00:02"`
  - `[HIGH] unknown_vehicle_perimeter_night` (`03:00`, `perimeter fence`) — `"Unknown white van at perimeter fence during night hours, 03:00"`
  - `[LOW] repeated_vehicle_visits` (`16:00`, `main gate`) — `"Repeated vehicle visit: Blue Ford F150 entered 2 times today (main gate, 16:00)"`
  - `[HIGH] low_battery` (`18:30`, `perimeter fence`) — `"Low drone battery (18.5%) at perimeter fence, 18:30"`
  - `[MEDIUM] abnormal_altitude` (`20:15`, `backyard`) — `"Abnormal altitude drift (+38.0 m to 68.5 m) at backyard, 20:15"`
- **Sample Q&A (`"How many times did the truck enter?"`):**
  `**Blue Ford F150** (truck) entered **2** time(s) across 6 detection events: Visit 1 at 08:00–08:05 (main gate, driveway, garage); Visit 2 at 16:00–16:05 (main gate, driveway, garage).`

---

## 7. AI Tool Usage

- Used an AI coding assistant to scaffold the scenario generator, modular pipeline (`agent/`), Streamlit dashboard (`app.py`), pytest suite, and documentation within the 2-hour sprint window.
- All rule logic, edge cases (episode deduplication, altitude anomaly recovery, FTS5 stop-word sanitization, out-of-order stream sorting, Streamlit thread-safe SQLite locks), and tests were verified directly by executing `pytest` and `streamlit.testing.v1.AppTest`.

---

## 8. Limitations

- **Simulated Detections & Frames:** `data/frames.json` supplies pre-structured object detections and captions rather than running live computer vision on raw video frames.
- **Identity Continuity Assumptions:** Object re-identification relies on structured `(object_type, color, make_model)` attributes and a fixed 30-minute visit gap rather than visual embeddings or license plate OCR.
- **Offline Q&A Scope:** Without an LLM key, `qa.py` routes common security intents deterministically and falls back to FTS5 search; arbitrary complex multi-hop phrasings work best with an LLM key enabled.
- **Single-Drone In-Memory UI State:** The Streamlit demo caches a single `:memory:` SQLite index via `@st.cache_resource` rather than backing onto a persistent multi-tenant database.

---

## 9. Next Steps

1. **Real VLM Frame Captioning & Detection:** Plug a Vision-Language Model (e.g., Gemini Flash / Qwen-VL / YOLO + VLM) into `ingest.py` to turn raw RTSP keyframes into structured detections + rich descriptions.
2. **CLIP / Multimodal Embeddings:** Compute frame embeddings on keyframes and store them alongside SQLite/pgvector for semantic visual search (e.g., `"person carrying a ladder"`).
3. **Tracklet Smoothing & ALPR:** Add ByteTrack/DeepSORT visual re-ID + license plate recognition so vehicles of the same color/model are distinguished reliably.
4. **Replay & Thumbnail Preview:** Display annotated frame thumbnails alongside each alert card and Frame Index row in Streamlit.
