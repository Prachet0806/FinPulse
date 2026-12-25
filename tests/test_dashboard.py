import io
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from openpyxl import load_workbook
from streamlit.testing.v1 import AppTest
from test_training_inference_workflow import _historical_rows

import pipeline.model_bundle as model_bundle
from reporting.workbook import summary_workbook

APP = str(Path(__file__).resolve().parents[1] / "dashboard" / "app.py")


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    folder = tmp_path_factory.mktemp("trained")
    # Uncertain churn and higher bills, so that some offers are worth making.
    raw = _historical_rows(400)
    raw["Churn"] = np.where(np.random.default_rng(5).random(len(raw)) < 0.2, "Yes", "No")
    raw["MonthlyCharges"] *= 3
    raw["TotalCharges"] = raw["MonthlyCharges"] * raw["tenure"]
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(model_bundle, "BUNDLE_PATH", folder / "bundle.joblib")
        patch.setattr(model_bundle, "EVALUATION_PATH", folder / "evaluation.parquet")
        model_bundle.train_and_evaluate(raw)
        yield


@pytest.fixture
def app(trained, monkeypatch):
    monkeypatch.setenv("FINPULSE_DASHBOARD_TOKEN", "clé")
    return AppTest.from_file(APP, default_timeout=60).run()


def _login(app, token):
    app.text_input[0].set_value(token)
    return app.button[0].click().run()


def test_login_blocks_wrong_tokens_and_accepts_non_ascii_ones(app):
    _login(app, "é")
    assert not app.exception
    assert len(app.error) == 1
    assert not app.metric

    _login(app, "clé")
    assert not app.exception and not app.error
    assert app.metric
    assert not app.text_input


def test_what_if_replans_without_changing_the_headline(app):
    _login(app, "clé")
    before = {m.label: m.value for m in app.metric}
    assert before["Keep the current plan"] == before["Replan for this effect"] == before["Net value"]

    app.slider(key="effect").set_value(0).run()
    after = {m.label: m.value for m in app.metric}
    assert not app.error
    assert after["Net value"] == before["Net value"]
    assert after["Keep the current plan"].startswith("-$")
    assert (after["Replan for this effect"], after["Offers after replanning"]) == ("$0", "0")


def test_contact_list_fits_the_team_and_only_follows_the_segment_filter(app):
    _login(app, "clé")
    app.number_input(key="capacity").set_value(10).run()
    before = {m.label: m.value for m in app.metric}
    assert not app.error
    assert 0 < int(before["Customers to contact"]) <= 10

    offer = next(s for s in app.selectbox if s.label == "Offer")
    offer.set_value("No offer").run()
    assert {m.label: m.value for m in app.metric}["Leavers reached"] == before["Leavers reached"]
    offer.set_value("All customers").run()

    segment = next(s for s in app.selectbox if s.label == "Segment")
    segment.set_value(segment.options[1]).run()
    assert not app.error
    assert {m.label: m.value for m in app.metric}["Leavers reached"] != before["Leavers reached"]


def test_workbook_has_summaries_but_no_customers(trained):
    df = pd.read_parquet(model_bundle.EVALUATION_PATH)
    book = load_workbook(io.BytesIO(summary_workbook(df, "run")))
    assert book.sheetnames == ["About", "Churn drivers", "Driver ranking", "Segment profiles", "Offers",
                               "Outreach curve"]
    cells = {cell for sheet in book for row in sheet.iter_rows(values_only=True) for cell in row}
    assert "customerID" not in cells
    assert not cells & set(df["customerID"])


def test_filters_reach_the_headline_and_handle_an_empty_view(app):
    _login(app, "clé")
    reach = {m.label: m.value for m in app.metric}["Customers with an offer"]
    offer = next(s for s in app.selectbox if s.label == "Offer")

    offer.set_value("No offer").run()
    headline = {m.label: m.value for m in app.metric}
    assert int(reach) > 0
    assert headline["Customers with an offer"] == "0"
    assert headline["Return on spend"] == "N/A"
    assert not app.error

    app.slider[0].set_value(100).run()
    assert not app.error
    assert "No customers match" in app.info[0].value
    assert not app.metric
