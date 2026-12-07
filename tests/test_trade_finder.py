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
    assert len(at.metric) == 3          # cap details (the header numbers are HTML)
    player = lambda: next(sb for sb in at.selectbox if sb.label == "Player")  # noqa: E731
    for name in player().options[:3]:
        player().select(name).run()
        assert not at.exception, at.exception


def test_app_without_data_says_what_to_build(monkeypatch):
    monkeypatch.setattr(tf, "league_ready", lambda *a, **k: False)
    monkeypatch.setattr(tf, "missing_files", lambda *a, **k: ["targets_okc_2026-27.csv"])
    at = AppTest.from_file(PAGE, default_timeout=60).run()
    assert not at.exception
    assert at.warning and "haven't been built" in at.warning[0].value


def test_quality_text():
    assert tf.quality_text(0.72, "Point-of-attack defender 89%") == \
        "72% (Point-of-attack defender 89%)"
    assert tf.quality_text(0.5, "") == "50%"
    assert tf.quality_text(float("nan"), "x") == "unknown"


def test_targets_view_shows_move_likelihood_when_present():
    t = pd.DataFrame({"player_name": ["A"], "team_slug": ["utah-jazz"], "team_record": ["5-18"],
                      "role": ["Spot-up spacer"], "def_primary": [""], "cap_hit": [3e6],
                      "price_tier": ["3 several second-round picks"], "route": ["x"],
                      "send_out": [""], "tax_change": [1e6], "fills": [""],
                      "quality_pct": [0.5], "skill_text": [""], "score": [0.7],
                      "move_likelihood": [0.24]})
    v = tf.targets_view(t)
    assert v.loc[0, "Moved last deadline"] == "24% of similar players"
    assert v.loc[0, "Price"] == "several second-round picks"
    assert tf.targets_view(t.drop(columns="move_likelihood")).loc[0, "Moved last deadline"] == ""


@pytest.mark.skipif(not HAVE_DATA, reason="build steps 2-6 first")
def test_weight_sliders_rerank_the_targets():
    b = tf.load()
    if not tf.can_rescore(b.targets):
        pytest.skip("targets file predates the score components; rerun src.targets")
    at = AppTest.from_file(PAGE, default_timeout=120).run()
    assert not at.exception, at.exception
    labels = [s.label for s in at.slider]
    assert "Need fit" in labels and "Cost: likely to move" in labels
    before = at.dataframe[2].value["Player"].tolist()
    need = next(s for s in at.slider if s.label == "Need fit")
    need.set_value(0).run()
    assert not at.exception, at.exception
    after = at.dataframe[2].value["Player"].tolist()
    assert sorted(before) == sorted(after) and before != after


def test_rescore_sorts_by_new_score():
    t = pd.DataFrame({"player_name": ["A", "B"], "need_score": [1.0, 0.0],
                      "skill_pct": [0.1, 0.9], "pie_pct": [0.1, 0.9],
                      "price_score": [0.5, 0.5], "tax_score": [0.5, 0.5],
                      "move_score": [0.5, 0.5]})
    assert tf.can_rescore(t)
    out = tf.rescore(t, {"need": 0, "quality": 100, "cost": 0}, {"skill": 70, "pie": 30},
                     {"price": 1, "tax": 1, "move": 1})
    assert list(out["player_name"]) == ["B", "A"]
    assert not tf.can_rescore(t.drop(columns="move_score"))


def test_keep_tiers_text_and_how_text():
    k = pd.DataFrame({"player_name": ["A", "B", "C"],
                      "tier": ["available", "untouchable", "prefer_keep"]})
    assert tf.keep_tiers_text(k) == {"Untouchable": "B", "Prefer to keep": "C",
                                     "Available": "A"}
    assert tf.how_text("salary matching", "A + B (from Dec 15)", "B", "possible now: x") == \
        "salary matching: send A + B (from Dec 15) · needs prefer-to-keep: B · possible now: x"
    assert tf.how_text("picks only (trade exception)", float("nan")) == \
        "picks only (trade exception)"


def test_tradable_picks_counts_owned_and_conditional_within_seven_drafts():
    p = pd.DataFrame({"year": [2027, 2028, 2029, 2034, 2027], "round": [2, 2, 1, 2, 1],
                      "status": ["owned", "conditional", "owned", "owned", "owned_elsewhere"]})
    assert tf.tradable_picks(p) == {"firsts": 1, "conditional firsts": 0, "seconds": 1,
                                    "conditional seconds": 1}
    assert tf.tradable_picks(None) == {}


# --- team picker (market map step 3) -------------------------------------------------------

LEAGUE = tf.league_ready()


@pytest.mark.skipif(not LEAGUE, reason="run python -m src.league_targets first")
def test_team_picker_switches_teams():
    at = AppTest.from_file(PAGE, default_timeout=120).run()
    assert not at.exception, at.exception
    team = next(sb for sb in at.selectbox if sb.label == "Team")
    assert team.value == "oklahoma-city-thunder" and len(team.options) == 30
    for slug in ("utah-jazz", "denver-nuggets", "brooklyn-nets"):
        next(sb for sb in at.selectbox if sb.label == "Team").set_value(slug).run()
        assert not at.exception, at.exception
        assert tf.load_team(slug).targets is not None


@pytest.mark.skipif(not LEAGUE, reason="run python -m src.league_targets first")
def test_load_team_okc_matches_budget_and_hides_own_core_elsewhere():
    b = tf.load_team("oklahoma-city-thunder")
    assert tf.budget(b)["room_second_apron"] == 3_537_479
    assert not (b.targets["team_slug"] == "oklahoma-city-thunder").any()
    assert set(b.outgoing["tier"]) == {"untouchable", "prefer_keep", "available"}
    uta = tf.load_team("utah-jazz")
    assert "Jared McCain" not in set(uta.targets["player_name"])   # OKC keeps him
    assert tf.tradable_picks(uta.picks) == {}


def test_exceptions_view_flags_old_exceptions():
    exc = pd.DataFrame({"team_slug": ["t", "t", "u"], "type": ["Traded Player"] * 3,
                        "created_from": ["A trade", "B trade", "C"],
                        "created": ["2026-07-19", "2026-02-04", "2026-07-01"],
                        "expires": ["2027-07-19", "2027-02-04", "2027-07-01"],
                        "available": [17_722_222, 2_449_522, 5], "note": ["", "", ""]})
    v = tf.exceptions_view(exc, "t")
    assert list(v["amount"]) == [17_722_222, 2_449_522]
    assert v.loc[0, "notes"] == "" and "1st apron" in v.loc[1, "notes"]
    assert tf.exceptions_view(None, "t").empty
