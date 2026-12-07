"""Headless UI tests using Streamlit's AppTest (no browser needed)."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app.py")


@pytest.fixture()
def app(paths, monkeypatch):
    monkeypatch.setenv("RECSYS_DATA_DIR", str(paths.data_dir))
    monkeypatch.setenv("RECSYS_ARTIFACT_DIR", str(paths.artifact_dir))
    return AppTest.from_file(APP, default_timeout=90).run()


def test_empty_state_renders_without_errors(app):
    assert not app.exception
    assert len(app.metric) == 4
    assert len(app.button) >= 1  # popular-track shortcuts
    assert any("synthetic" in i.value.lower() for i in app.info)


def test_selecting_a_track_shows_recommendations(app):
    app.button[0].click().run()
    assert not app.exception
    assert [t.label for t in app.tabs] == ["Recommendations", "Sound profile", "How it works"]
    assert len(app.get("download_button")) == 1


def test_no_match_shows_friendly_message(app):
    app.text_input(key="query").set_value("zzzz-no-such-track").run()
    assert not app.exception
    assert any("No tracks match" in i.value for i in app.info)


def test_missing_artifacts_show_setup_instructions(tmp_path, monkeypatch):
    monkeypatch.setenv("RECSYS_ARTIFACT_DIR", str(tmp_path / "nothing-here"))
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    assert any("isn't set up yet" in e.value for e in at.error)
