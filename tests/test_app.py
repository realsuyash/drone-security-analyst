"""Streamlit dashboard smoke tests using AppTest."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"


def test_dashboard_renders_and_handles_qa_and_search() -> None:
    """Verify app.py renders all tabs and executes Q&A + FTS5 search without error."""
    at = AppTest.from_file(APP_PATH, default_timeout=20).run()
    assert not at.exception
    assert len(at.metric) == 5

    # Click "How many times did the truck enter?" example button
    at.button("example_q_1").click().run()
    assert not at.exception
    assert len(at.chat_message) == 2
    assert "2" in at.chat_message[1].markdown[0].value

    # Run FTS5 search in Frame Index tab
    at.text_input[0].set_value("white van").run()
    assert not at.exception
    assert len(at.dataframe[2].value) == 2
