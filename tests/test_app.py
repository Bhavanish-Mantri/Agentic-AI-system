"""Smoke test for the Streamlit UI using Streamlit's AppTest."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_streamlit_app_renders() -> None:
    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(str(app_path))
    at.run(timeout=15)

    assert not at.exception
    titles = [t.value for t in at.title]
    assert "Autonomous Research Agent" in titles
    assert len(at.text_area) >= 1
    assert len(at.button) >= 1
