"""The app (app.py = Trade Finder) and src/trade_finder.py. No network."""
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src import trade_finder as tf

ROOT = Path(__file__).resolve().parents[1]
PAGE = str(ROOT / "app.py")
HAVE_DATA = not tf.missing_files()


def test_money_and_tax_text():
    assert tf.money(3_537_479) == "$3.5M" and tf.money(-2_300_000) == "-$2.3M"
    assert tf.tax_text(9_000_000) == "+$9.0M" and tf.tax_text(-2_300_000) == "saves $2.3M"
    assert tf.money(float("nan")) == "—"


def test_team_names():
    assert tf.team_name("philadelphia-76ers") == "Philadelphia 76ers"
    assert tf.team_name("la-clippers") == "LA Clippers"
    assert tf.team_name("oklahoma-city-thunder") == "Oklahoma City Thunder"


def test_needs_view_labels_short_term():
    n = pd.DataFrame({"horizon": ["now", "now", "full_health"], "need": ["Rim protector", "rim_protector", "x"],
                      "reason": ["29 mpg out", "0 of 1", "y"], "short_term_only": [True, False, False]})
    v = tf.needs_view(n, "now")
    assert list(v["Lasts"]) == ["until return", "season"]
    assert v.loc[1, "Need"] == "Rim protector"
    assert len(tf.needs_view(n.iloc[:0], "now")) == 0


def test_missing_files_listed(tmp_path):
    assert "targets_okc_2026-27.csv" in tf.missing_files(folder=tmp_path)


@pytest.mark.skipif(not HAVE_DATA, reason="build steps 2-6 first")
def test_budget_matches_okc_numbers():
    b = tf.load()
    bud = tf.budget(b)
    assert bud["room_second_apron"] == 3_537_479
    assert round(bud["tax_bill"]) == 31_467_824


@pytest.mark.skipif(not HAVE_DATA, reason="build steps 2-6 first")
def test_page_runs_and_detail_works():
    at = AppTest.from_file(PAGE, default_timeout=120).run()
    assert not at.exception, at.exception
    assert [t.label for t in at.tabs] == ["Help now", "Upside bets", "Player detail"]
    assert len(at.metric) == 4
    for name in at.selectbox[0].options[:3]:
        at.selectbox[0].select(name).run()
        assert not at.exception, at.exception


def test_app_without_data_says_what_to_build(monkeypatch):
    monkeypatch.setattr(tf, "missing_files", lambda *a, **k: ["targets_okc_2026-27.csv"])
    at = AppTest.from_file(PAGE, default_timeout=60).run()
    assert not at.exception
    assert at.warning and "haven't been built" in at.warning[0].value


def test_quality_text():
    assert tf.quality_text(0.72, "Point-of-attack defender 89%") == \
        "72% (Point-of-attack defender 89%)"
    assert tf.quality_text(0.5, "") == "50%"
    assert tf.quality_text(float("nan"), "x") == "unknown"
