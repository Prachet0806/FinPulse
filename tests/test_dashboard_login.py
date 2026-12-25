from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "dashboard" / "app.py")
PROMPT = "Enter the access token to view portfolio data."


def test_login_handles_non_ascii_tokens(monkeypatch):
    monkeypatch.setenv("FINPULSE_DASHBOARD_TOKEN", "clé")
    app = AppTest.from_file(APP, default_timeout=60).run()
    app.sidebar.text_input[0].set_value("é").run()
    assert not app.exception
    assert [info.value for info in app.info] == [PROMPT]
    assert not app.metric

    app.sidebar.text_input[0].set_value("clé").run()
    assert not app.exception
    assert PROMPT not in [info.value for info in app.info]
