# Drone Security Analyst Agent

A lightweight, deployable prototype for autonomous 24-hour property drone surveillance analysis built with **Python 3.11**, **SQLite + FTS5**, **Streamlit**, and **pytest**.

Works **100% offline with zero API keys** via stateful object-tracking memory, a configurable rule engine, SQLite full-text search, and intent-routed Q&A. Optionally integrates with **Anthropic** (`ANTHROPIC_API_KEY`) or **Google Gemini** (`GEMINI_API_KEY`) strictly for the one-sentence video summary and free-form follow-up Q&A tool-calling.

## Project Structure

```text
├── app.py                   # Dark-themed 7-tab Streamlit dashboard (@st.cache_resource)
├── requirements.txt         # Minimal runtime dependencies (streamlit, pytest)
├── pyproject.toml           # Python >=3.11 and pytest configuration
├── .streamlit/config.toml   # Native Streamlit dark theme settings
├── data/
│   ├── scenario.py          # Deterministic 24-hour property scenario generator (60 frames)
│   ├── frames.json          # Simulated video frames with descriptions + detections
│   └── telemetry.json       # Matching drone altitude, battery %, speed, and zone telemetry
├── agent/
│   ├── ingest.py            # Chronological one-frame-at-a-time streaming pipeline
│   ├── memory.py            # ObjectTracker (identity, visit counts, zone dwell, streaks)
│   ├── rules.py             # Configurable RuleEngine with severity levels & episode dedup
│   ├── logger.py            # Human-readable timeline logs ("Blue Ford F150 spotted...")
│   ├── index.py             # SQLite tables (frames, events, alerts, telemetry) + FTS5
│   ├── summary.py           # One-sentence video summary (LLM or stats template)
│   ├── qa.py                # Follow-up Q&A via index tools (LLM tool-calling or rule router)
│   └── llm.py               # Optional Anthropic / Gemini REST client with graceful fallback
└── tests/
    ├── test_pipeline.py     # 11 pipeline, memory, rule, SQLite/FTS5, and Q&A tests
    └── test_app.py          # Streamlit AppTest dashboard smoke test
```

## Quick Start (Local)

### 1. Create a Python 3.11 environment and install dependencies

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

*(If using `uv`: `uv venv --python 3.11 .venv && uv pip install --python .venv\Scripts\python.exe -r requirements.txt`)*

### 2. Regenerate simulated data (optional — JSON fixtures are already included)

```bash
python -m data.scenario
```

### 3. Run tests

```bash
pytest -v
```

### 4. Run the Streamlit dashboard

```bash
streamlit run app.py
```

## Optional LLM Configuration

No API key is required. If you want LLM-generated summaries and LLM tool-calling in the **Ask the Agent** tab, configure either key:

- **Environment variable:**
  ```bash
  export ANTHROPIC_API_KEY="sk-ant-..."
  # or
  export GEMINI_API_KEY="AIza..."
  ```
- **Local Streamlit secrets** (`.streamlit/secrets.toml`, git-ignored):
  ```toml
  ANTHROPIC_API_KEY = "sk-ant-..."
  # or
  GEMINI_API_KEY = "AIza..."
  ```

If a key is missing, invalid, or offline, the pipeline automatically falls back to template summarization and rule-based tool routing.

## Deploy to Streamlit Community Cloud

1. Push this repository to GitHub (`.venv/` and `.streamlit/secrets.toml` are already excluded in `.gitignore`).
2. Open [share.streamlit.io](https://share.streamlit.io) and click **New app**.
3. Select your repository, branch, and set **Main file path** to `app.py`.
4. Under **Advanced settings**, select **Python 3.11** (optional: paste `ANTHROPIC_API_KEY` or `GEMINI_API_KEY` into **Secrets**).
5. Click **Deploy**.
