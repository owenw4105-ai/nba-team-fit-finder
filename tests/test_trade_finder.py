"""The app (app.py = Trade Finder) and src/trade_finder.py. No network."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src import trade_finder as tf
from src.data_ingestion import PROCESSED_DIR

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


def test_coverage_view_and_need_tags():
    cov = pd.DataFrame([
        {"horizon": "now", "label": "Shooting", "tier": "ok", "league_rank": 3, "teams": 30,
         "coverage": 120.0, "adequate_mpg": 96.0, "breakdown": "Spot-up 90 · Movement 5 mpg",
         "specialist_note": "limited: Movement", "contributors": "A 30 (90)"},
        {"horizon": "now", "label": "Rim protection", "tier": "need", "league_rank": 29,
         "teams": 30, "coverage": 4.0, "adequate_mpg": 24.0, "breakdown": np.nan,
         "specialist_note": np.nan, "contributors": "B 4 (50)"}])
    v = tf.coverage_view(cov, "now")
    assert list(v["Family"]) == ["Rim protection", "Shooting"]
    assert v.loc[0, "Status"] == "Need" and v.loc[0, "Covered"] == "4 / 24 mpg"
    assert v.loc[1, "Inside the family"] == "Spot-up 90 · Movement 5 mpg (limited: Movement)"
    assert len(tf.coverage_view(cov, "full_health")) == 0
    needs = pd.DataFrame({"need": ["Rim protection", "Shooting"],
                          "family": ["rim_protection", "shooting"],
                          "tier": ["need", "moderate"]})
    assert tf.need_tags(needs) == {"Rim protector"}
    nv = tf.needs_view(needs.assign(horizon="now", league_rank=[29, 20], teams=30,
                                    coverage=[4.0, 90.0], adequate_mpg=[24.0, 96.0],
                                    reason=["r1", "r2"]), "now")
    assert list(nv["Tier"]) == ["Need", "Weaker than most"] and nv.loc[0, "Rank"] == "29 of 30"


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
def test_page_runs_without_a_player_open():
    at = AppTest.from_file(PAGE, default_timeout=120).run()
    assert not at.exception, at.exception
    labels = [t.label for t in at.tabs]
    assert labels[-3:] == ["Help now", "Big swings", "Upside bets"]      # h7g
    if tf.coverage_table("oklahoma-city-thunder").shape[0]:     # h7b coverage expander
        assert labels[:2] == ["Right now", "When everyone is healthy"]
    html = " ".join(h.proto.body for h in at.get("html"))
    assert 'class="tile"' not in html and 'class="cardlink"' in html     # Targets page
    assert '<summary>Switch team</summary>' in html and 'class="pages"' in html
    assert 'class="cardlink" href="?team=oklahoma-city-thunder&amp;list=targets&amp;player=' \
        in html


@pytest.mark.skipif(not tf.league_ready(), reason="run python -m src.league_targets first")
def test_team_page():
    at = AppTest.from_file(PAGE, default_timeout=120)
    at.query_params.update({"team": "utah-jazz", "page": "team", "price": "12"})
    at.run()
    assert not at.exception, at.exception
    assert not [t.label for t in at.tabs]                # no target tabs on this page
    assert len(at.metric) == 3                           # cap details live here now
    html = " ".join(h.proto.body for h in at.get("html"))
    assert 'class="tile"' in html and 'class="strip"' in html and "Draft picks" in html
    assert "list=roster" in html and "page=team" in html and "price=12" in html
    assert at.query_params["page"] in ("team", ["team"])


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
    assert "Need fit" in labels and "Likely to move" in labels
    table = lambda: next(d for d in at.dataframe if "Moved last deadline" in d.value)  # noqa: E731
    before = table().value["Player"].tolist()
    need = next(s for s in at.slider if s.label == "Need fit")
    need.set_value(0).run()
    assert not at.exception, at.exception
    after = table().value["Player"].tolist()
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
                                     "Can be traded": "A"}         # h7l wording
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
    """The team comes from the URL (?team=slug), set by the logo picker; a bad slug
    falls back to OKC."""
    at = AppTest.from_file(PAGE, default_timeout=120).run()
    assert not at.exception, at.exception
    if not len(tf.standings()):          # no standings file: the old dropdown is used
        assert next(sb for sb in at.selectbox if sb.label == "Team").value == \
            "oklahoma-city-thunder"
        return
    assert not any(sb.label == "Team" for sb in at.selectbox)
    for slug in ("utah-jazz", "denver-nuggets", "brooklyn-nets", "not-a-team"):
        at = AppTest.from_file(PAGE, default_timeout=120)
        at.query_params["team"] = slug
        at.run()
        assert not at.exception, at.exception
        name = "Oklahoma City Thunder" if slug == "not-a-team" else tf.team_name(slug)
        assert any(name in h.proto.body for h in at.get("html")), slug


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


# --- team page (h1) -----------------------------------------------------------------------

def test_pick_team_from_url():
    valid = ["oklahoma-city-thunder", "utah-jazz"]
    assert tf.pick_team("utah-jazz", valid) == "utah-jazz"
    assert tf.pick_team(["utah-jazz"], valid) == "utah-jazz"
    assert tf.pick_team("not-a-team", valid) == "oklahoma-city-thunder"
    assert tf.pick_team(None, ["utah-jazz"]) == "utah-jazz"


def _standings():
    return pd.DataFrame({"team_slug": ["oklahoma-city-thunder"], "conference": ["West"],
                         "conference_rank": [2], "l10": ["7-3"], "streak": ["W 3"],
                         "ppg": [118.04], "opp_ppg": [109.0], "diff": [9.0]})


def test_team_strip():
    assert tf.team_strip(_standings(), "oklahoma-city-thunder") == [
        ("2nd", "in the West"), ("7-3", "last 10"), ("W3", "streak"), ("118.0", "points"),
        ("109.0", "allowed"), ("+9.0", "margin")]
    bare = _standings().assign(l10=pd.NA, streak=pd.NA, ppg=pd.NA, opp_ppg=pd.NA, diff=pd.NA)
    assert tf.team_strip(bare, "oklahoma-city-thunder") == [("2nd", "in the West")]
    assert tf.team_strip(pd.DataFrame(), "oklahoma-city-thunder") == []


def test_ordinal_and_short_date():
    assert [tf.ordinal(n) for n in (1, 2, 3, 4, 11, 12, 13, 21)] == \
        ["1st", "2nd", "3rd", "4th", "11th", "12th", "13th", "21st"]
    assert tf.short_date("2027-03-02") == "Mar 2" and tf.short_date("soon") == "soon"


def _values():
    row = lambda y, r, o, s, p, t=True, note="": dict(  # noqa: E731
        holder="OKC", year=y, round=r, original=o, status=s, p_pick=p, exp_slot=15.0,
        value=30.0 * p, tradable=t, note=note)
    return pd.DataFrame([
        row(2027, 1, "OKC", "owed", 0.0, False, "Owed to LAC | ..."),
        row(2027, 1, "DEN", "conditional", 0.6, True, "Conditional | If 6-30"),
        row(2027, 2, "SAC", "conditional", 0.01),
        row(2028, 1, "OKC", "swap", 1.0, True, "Swap rights | Or swap with DAL"),
        row(2028, 1, "DAL", "swap", 0.0, False, "Or swap with OKC"),
        row(2029, 1, "OKC", "owned", 1.0, False),
        row(2029, 2, "ORL", "swap", 1.0, True, "Least favorable of ORL and NOP"),
        {**row(2027, 1, "UTA", "owned", 1.0), "holder": "UTA"},
    ])


def test_pick_cells():
    c = tf.pick_cells(_values(), "oklahoma-city-thunder")
    assert [p["label"] for p in c[(2027, 1)]] == ["DEN", "Owed to LAC"]
    den = c[(2027, 1)][0]
    assert den["kind"] == "acquired" and den["conditional"] and den["p"] == 0.6
    assert (2027, 2) not in c                           # 1% pick left out
    assert [p["label"] for p in c[(2028, 1)]] == ["Own, swap with DAL"]   # mirror row hidden
    assert c[(2029, 1)][0]["locked"]                     # sure first, not tradable: Stepien
    assert c[(2029, 2)][0]["label"] == "ORL (swap)"


def test_pick_summary():
    s = tf.pick_summary(_values(), "oklahoma-city-thunder")
    assert (s["firsts"], s["seconds"], s["tradable_firsts"]) == (3, 1, 2)


def test_roster_view(tmp_path):
    rows = [("oklahoma-city-thunder", "active", "A Star", 1, "PG", 25, "2026-27", 40e6, "salary"),
            ("oklahoma-city-thunder", "active", "A Star", 1, "PG", 25, "2027-28", 42e6,
             "player_option"),
            ("oklahoma-city-thunder", "active", "B Bench", 2, "C", 30, "2026-27", 3e6, "salary"),
            ("oklahoma-city-thunder", "active", "C Twoway", 3, "SF", 22, "2026-27", None,
             "two_way"),
            ("oklahoma-city-thunder", "cap_hold", "D Gone", 4, "G", 31, "2026-27", 5e6, "ufa"),
            ("utah-jazz", "active", "E Elsewhere", 5, "G", 24, "2026-27", 9e6, "salary")]
    pd.DataFrame(rows, columns=["team_slug", "section", "player_name", "nba_player_id",
                                "position", "age", "season", "cap_hit", "status"]) \
        .to_csv(tmp_path / "salaries_2026-27.csv", index=False)
    pd.DataFrame({"team_slug": ["oklahoma-city-thunder"], "player_name": ["A Star"],
                  "tier": ["untouchable"]}).to_csv(tmp_path / "keep_tiers_2026-27.csv",
                                                   index=False)
    pd.DataFrame({"team_slug": ["oklahoma-city-thunder"], "player_name": ["B Bench"],
                  "status": ["out_long"], "est_return": ["2027-03-02"]}) \
        .to_csv(tmp_path / "injuries_2026-27.csv", index=False)
    stats = pd.DataFrame({"season": ["2026-27"] * 3, "player_id": [1, 2, 3],
                          "gp": [20, 10, 5], "mpg": [34.0, 12.0, 20.0], "pts": [30.1, 4.0, 8.0],
                          "reb": [5.0, 6.0, 2.0], "ast": [6.0, 1.0, 1.0]})
    r = tf.roster_view("oklahoma-city-thunder", folder=tmp_path, stats=stats)
    assert r["player_name"].tolist() == ["A Star", "B Bench", "C Twoway"]   # two-way last
    a = r.iloc[0]
    assert (a["through"], a["keep"], a["pts"]) == ("2027-28 (player option)", "Untouchable", 30.1)
    assert r.iloc[1]["injury"] == "Out, back ~Mar 2"
    assert r.iloc[2]["through"] == "two-way"
    t = tf.roster_table(r)
    assert t.loc[2, "Salary"] == "two-way" and t.loc[0, "Salary"] == "$40.0M"


# --- player viewer (h2) -------------------------------------------------------------------

def test_step_wraps_around():
    n = ["a", "b", "c"]
    assert tf.step(n, "a", 1) == "b" and tf.step(n, "c", 1) == "a"
    assert tf.step(n, "a", -1) == "c" and tf.step(n, "zzz", 1) == "a"
    assert tf.step([], "a", 1) is None


@pytest.mark.skipif(not LEAGUE, reason="run python -m src.league_targets first")
@pytest.mark.parametrize("kind", ["targets", "upside"])
def test_player_popup_opens_from_the_url_and_flips(kind):
    b = tf.load_team("oklahoma-city-thunder")
    pool = b.targets if kind == "targets" else b.upside
    pid = str(int(pool["nba_player_id"].dropna().iloc[0]))
    at = AppTest.from_file(PAGE, default_timeout=120)
    at.query_params.update({"team": "oklahoma-city-thunder", "list": kind, "player": pid})
    at.run()
    assert not at.exception, at.exception
    labels = [t.label for t in at.tabs]
    assert labels[-4:] == ["Overview", "Percentiles", "Season stats", "If this trade happens"]
    html = " ".join(h.value for h in at.get("html"))
    assert f"1 of {len(pool)}" in html                       # h7z: the pinned pop-up bar
    assert 'class="prof"' in html                            # h7z: the profile header
    next(x for x in at.button if x.label == "Next →").click().run()
    assert not at.exception, at.exception
    second = str(int(pool["nba_player_id"].dropna().iloc[1]))
    assert at.session_state["popup_for"][2] == second and at.query_params["player"] in (second, [second])


@pytest.mark.skipif(not LEAGUE, reason="run python -m src.league_targets first")
def test_filters_come_back_from_the_url():
    at = AppTest.from_file(PAGE, default_timeout=120)
    at.query_params.update({"team": "oklahoma-city-thunder", "price": "2", "maxsal": "10"})
    at.run()
    assert not at.exception, at.exception
    price = next(g for g in at.button_group if g.label == "Price")      # h7x: chips
    assert [v[0] for v in price.value] == ["2"]
    how = next(g for g in at.button_group if g.label == "How")
    assert len(how.value) == len(how.options)                          # URL had no "how"
    assert next(s for s in at.slider if s.label == "Max salary ($M)").value == 10.0
    assert at.query_params["price"] in ("2", ["2"]) and at.query_params["maxsal"] in ("10", ["10"])


@pytest.mark.skipif(not LEAGUE, reason="run python -m src.league_targets first")
def test_empty_price_chips_mean_no_players():
    at = AppTest.from_file(PAGE, default_timeout=120)
    at.query_params.update({"team": "oklahoma-city-thunder"})
    at.run()
    count = lambda: next(c.value for c in at.caption if "realistic players" in c.value)  # noqa
    assert not count().startswith("0 ")
    next(g for g in at.button_group if g.label == "Price").set_value([]).run()
    assert not at.exception, at.exception
    assert count().startswith("0 realistic players")


def test_outgoing_names():
    assert tf.outgoing_names("Kenrich Williams + Nikola Topic (from Jan 8)") == \
        ["Kenrich Williams", "Nikola Topic"]
    assert tf.outgoing_names("Mouhamed Gueye") == ["Mouhamed Gueye"]
    assert tf.outgoing_names(float("nan")) == [] and tf.outgoing_names("") == []


def test_percentile_rows_flip_lower_is_better():
    sk = pd.DataFrame({"player_id": [1, 2, 3, 4, 5], "m_tov_pct": [8.0, 10, 12, 14, 16],
                       "m_ast_pct": [30.0, 10, 20, 15, 25], "m_rel_ts": [None] * 5})
    minutes = pd.Series({1: 500, 2: 500, 3: 500, 4: 500, 5: 50})
    rows = {r["metric"]: r for r in tf.percentile_rows(1, sk, minutes)}
    assert set(rows) == {"tov_pct", "ast_pct"}          # no value -> no bar
    assert rows["ast_pct"]["pct"] == 88 and rows["ast_pct"]["n"] == 4   # player 5 left out
    assert rows["tov_pct"]["pct"] == 88                  # fewest turnovers = best
    assert rows["ast_pct"]["value"] == "30%" and rows["tov_pct"]["group"] == "Offense"
    assert tf.percentile_rows(99, sk) == [] and tf.percentile_rows(float("nan"), sk) == []


def test_percentile_rows_within_position_and_min_attempts():
    """h7a: a big is compared with bigs by default (Capela's blocks), and a shooting
    percentage on a handful of attempts gets no percentile."""
    sk = pd.DataFrame({"player_id": [1, 2, 3, 4, 5, 6],
                       "m_blk_per100": [3.0, 3.5, 4.0, 0.5, 0.4, 0.3],
                       "m_cs3_pct": [0.50, 0.30, 0.35, 0.38, 0.36, 0.40],
                       "a_cs3_pct": [4, 200, 200, 300, 300, 10]})
    groups = pd.Series({1: "big", 2: "big", 3: "big", 4: "guard", 5: "guard", 6: "guard"})
    within = {r["metric"]: r for r in tf.percentile_rows(1, sk, groups=groups)}
    every = {r["metric"]: r for r in tf.percentile_rows(1, sk, groups=groups, within=False)}
    assert within["blk_per100"]["pct"] == 17 and within["blk_per100"]["ref"] == "bigs"
    assert every["blk_per100"]["pct"] == 58 and every["blk_per100"]["ref"] == "all players"
    assert within["cs3_pct"]["pct"] is None and within["cs3_pct"]["small"] == 4
    assert within["cs3_pct"]["value"] == "50.0%"
    guard = {r["metric"]: r for r in tf.percentile_rows(4, sk, groups=groups)}
    assert guard["cs3_pct"]["n"] == 2                  # player 6 (10 att.) left out
    assert guard["cs3_pct"]["pct"] == 75
    old = {r["metric"]: r for r in tf.percentile_rows(1, sk)}   # no groups: all players
    assert old["blk_per100"]["ref"] == "all players"


def test_roles_line_and_evidence_note():
    from src.role_scores import ROLES
    r = pd.Series({k: float("nan") for k in ROLES} | {
        "rim_protection": 88.0, "rebounding": 70.0, "mobile_big": 50.0,
        "off_evidence": "Provisional", "off_mostly_prior": True,
        "def_evidence": "Established", "def_mostly_prior": False})
    assert tf.roles_line(r) == "Rim protection 88"      # rebounding isn't a headline role
    assert tf.evidence_note(r) == "offense: provisional (mostly 2024-25)"
    assert tf.roles_line(None) == "" and tf.evidence_note(None) == ""
    rs = pd.DataFrame([r.to_dict() | {"player_id": 7, "pos_group": "big"}])
    assert tf.role_score_row(rs, 7.0)["rim_protection"] == 88
    assert tf.role_score_row(rs, 8) is None and tf.role_score_row(rs, float("nan")) is None
    assert tf.position_groups(rs).to_dict() == {7: "big"}
    assert tf.position_groups(pd.DataFrame()) is None


@pytest.mark.skipif(not (PROCESSED_DIR / "role_scores_2026-27.csv").exists(),
                    reason="run python -m src.role_scores first")
def test_roster_view_has_role_lines():
    r = tf.roster_view("indiana-pacers")
    assert {"roles_line", "roles_note"} <= set(r.columns)
    assert (r["roles_line"] != "").sum() >= 8


def test_season_lines():
    st_ = pd.DataFrame({"season": ["2025-26", "2026-27"], "player_id": [7, 7],
                        "team": ["UTA", "OKC"], "gp": [70, 20], "mpg": [30.0, 25.0],
                        "pts": [20.0, 15.0], "reb": [5.0, 4.0], "ast": [3.0, 2.0],
                        "stl": [1.0, 1.0], "blk": [0.5, 0.5], "tov": [2.0, 1.0],
                        "fg_pct": [0.481, 0.5], "fg3a": [5.0, 4.0], "fg3_pct": [0.37, 0.4],
                        "ft_pct": [0.8, 0.9], "ts_pct": [0.6, 0.62],
                        "plus_minus": [None, None]})
    v = tf.season_lines(st_, 7)
    assert v["Season"].tolist() == ["2026-27", "2025-26"] and v.loc[1, "FG%"] == 48.1
    assert "+/-" not in v                                # empty column dropped
    assert not len(tf.season_lines(st_, 8)) and not len(tf.season_lines(pd.DataFrame(), 7))


def _bundle_for_preview():
    cap = pd.Series({"apron_salaries": 200_000_000, "tax_salaries": 195_000_000,
                     "standard_players": 3, "two_way_players": 1})
    empty = pd.DataFrame()
    return tf.Bundle(cap, empty, empty, empty, empty, empty, empty, empty, "2026-12-06")


def test_trade_preview_money_and_roster():
    roster = pd.DataFrame({"player_name": ["Star", "Bench A", "Bench B", "Two Way"],
                           "pos": ["PG", "C", "SF", "SG"], "mpg": [34.0, 12.0, 8.0, 5.0],
                           "cap_hit": [40e6, 5e6, 3e6, None],
                           "two_way": [False, False, False, True]})
    target = pd.Series({"player_name": "New Guy", "position": "SF", "mpg_now": 20.0,
                        "cap_hit": 9e6, "send_out": "Bench A + Bench B (from Jan 8)",
                        "route": "salary matching", "fills": "Spot-up spacer; Connector",
                        "send_picks": "2030 OKC 2nd"})
    p = tf.trade_preview(_bundle_for_preview(), target, roster)
    assert p["out"] == ["Bench A", "Bench B"] and not p["missing_out"]
    assert p["apron"] == (200_000_000, 201_000_000) and p["roster"] == (3, 2)
    assert p["after"]["player_name"].tolist() == ["Star", "New Guy"]
    assert p["before"]["leaving"].tolist() == [False, True, True]
    assert p["fills"] == ["Spot-up spacer", "Connector"] and p["picks"] == "2030 OKC 2nd"
    assert p["tax_bill"][1] >= p["tax_bill"][0]
    exc_target = target.drop("send_out")
    exc_target["route"] = "picks only (trade exception)"
    exc = tf.trade_preview(_bundle_for_preview(), exc_target, roster)
    assert exc["roster"] == (3, 4) and exc["apron"][1] == 209_000_000
    # h7e2: a waived player leaves the roster but his salary stays on the books
    exc_target["waive"] = "Bench B"
    w = tf.trade_preview(_bundle_for_preview(), exc_target, roster)
    assert w["roster"] == (3, 3) and w["apron"][1] == 209_000_000
    assert w["before"]["leaving"].tolist() == [False, False, True]


def test_trade_preview_missing_salary():
    """h7m (B4): Phoenix + a two-way target with no listed salary showed the tax bill
    dropping to $0. A two-way contract has no cap charge (counts as $0); any other missing
    salary is unknown, never $0."""
    roster = pd.DataFrame({"player_name": ["Star", "Bench A"], "pos": ["PG", "C"],
                           "mpg": [34.0, 12.0], "cap_hit": [40e6, 5e6],
                           "two_way": [False, False]})
    b = _bundle_for_preview()
    b.team_cap = b.team_cap.copy()
    b.team_cap["tax_salaries"] = 210_000_000          # a taxpayer, like Phoenix
    two_way = pd.Series({"player_name": "Kent", "position": "F", "mpg_now": 8.0,
                         "cap_hit": float("nan"), "route": "two-way slot"})
    p = tf.trade_preview(b, two_way, roster)
    assert p["apron"] == (200_000_000, 200_000_000)
    assert p["tax_bill"][1] == p["tax_bill"][0] > 0 and p["roster"] == (3, 3)
    unknown = pd.Series({"player_name": "Mystery", "position": "G", "mpg_now": 15.0,
                         "cap_hit": float("nan"), "route": "picks only (trade exception)"})
    u = tf.trade_preview(b, unknown, roster)
    assert u["apron"][1] is None and u["tax_bill"][1] is None and u["in_salary"] is None
    assert u["room_second_apron"][1] is None and u["tax_bill"][0] > 0
    assert tf.incoming_charge(pd.Series({"cap_hit": None, "route": "two-way slot"})) == (0.0, True)
    assert tf.incoming_charge(pd.Series({"cap_hit": 0.0, "route": "salary matching"})) == (0.0, True)
    assert tf.incoming_charge(pd.Series({"cap_hit": None, "route": "salary matching"}))[1] is False


def test_url_state_round_trip():
    tiers = ["1 minimum", "2 one or two seconds", "3 several seconds"]
    routes = ["picks only (trade exception)", "salary matching", "two-way slot"]
    assert tf.encode_state(tiers, tiers, routes, routes, 50, 50, [1, 2], [1, 2]) == {}
    st_ = tf.encode_state(tiers[1:], tiers, routes[:2], routes, 12.5, 50, [5, 2], [1, 2])
    assert st_ == {"price": "23", "how": "0,1", "maxsal": "12.5", "w": "5-2"}
    assert tf.decode_price(st_["price"], tiers) == tiers[1:]
    assert tf.decode_how(st_["how"], routes) == routes[:2]
    assert tf.decode_maxsal(st_["maxsal"], 50, 50) == 12.5
    assert tf.decode_maxsal("junk", 50, 50) == 50 and tf.decode_maxsal("99", 50, 50) == 50
    assert tf.decode_weights("5-2", [1, 2]) == [5, 2]
    assert tf.decode_weights("5-2-3", [1, 2]) == [1, 2] and tf.decode_weights(None, [1]) == [1]
    assert tf.decode_price(None, tiers) == tiers and tf.decode_price("none", tiers) == []
    assert tf.encode_state([], tiers, routes, routes, 50, 50)["price"] == "none"


def test_player_link_and_find():
    assert tf.player_link("utah-jazz", 1630541.0, "targets", {"price": "23"}) == \
        "?team=utah-jazz&list=targets&player=1630541&price=23"
    assert tf.player_link("utah-jazz", float("nan"), "targets", {}) == ""
    pool = pd.DataFrame({"nba_player_id": [5.0, None, 7.0]})
    assert tf.find_player(pool, "7") == 2 and tf.find_player(pool, "9") is None
    assert tf.find_player(pool, None) is None


@pytest.mark.skipif(not LEAGUE, reason="run python -m src.league_targets first")
@pytest.mark.parametrize("team", ["oklahoma-city-thunder", "portland-trail-blazers"])
def test_big_swings_popup_has_an_overview(team):
    """Big swings players aren't in the team's target file; the Overview comes from the
    swings row itself instead of 'No details for this player.'"""
    sw = tf.swings_for(team, tf.league_swings())
    if not len(sw):
        pytest.skip("no big swings for this team")
    row = sw.iloc[0]
    at = AppTest.from_file(PAGE, default_timeout=120)
    at.query_params.update({"team": team, "list": "swings",
                            "player": str(int(row["nba_player_id"]))})
    at.run()
    assert not at.exception, at.exception
    text = " ".join(h.value for h in at.get("html"))               # h7z: Overview panels
    assert "<dt>Team</dt><dd>" + tf.team_name(row["team_slug"]) in text
    assert "<dt>Estimated price</dt><dd>" + str(row["price_tier"])[2:] in text
    assert "<dt>Big swings price</dt><dd>real asset" in text      # labelled apart (h7z)
    assert "<dt>Season minutes</dt>" in text
    assert "<dt>Offense</dt>" in text
    assert not any("No details for this player" in c.value for c in at.caption)


@pytest.mark.skipif(not LEAGUE, reason="run python -m src.league_targets first")
def test_roster_popup_has_no_trade_tab():
    r = tf.roster_view("oklahoma-city-thunder")
    pid = str(int(r["player_id"].dropna().iloc[0]))
    at = AppTest.from_file(PAGE, default_timeout=120)
    at.query_params.update({"team": "oklahoma-city-thunder", "list": "roster", "player": pid})
    at.run()
    assert not at.exception, at.exception
    labels = [t.label for t in at.tabs]
    assert labels[-2:] == ["Percentiles", "Season stats"] and "If this trade happens" not in labels


def _roster_frame():
    return pd.DataFrame({
        "player_name": [f"P{i}" for i in range(14)],
        "mpg": [30 - i for i in range(14)],
        "injury": ["", "Out, back ~Mar 2", "Day-to-day"] + [""] * 11,
        "two_way": [False] * 12 + [True, True]})


def test_roster_groups():
    g = tf.roster_groups(_roster_frame())
    assert g["rotation"]["player_name"].tolist() == ["P0", "P2", "P3", "P4", "P5", "P6", "P7",
                                                     "P8", "P9"]     # day-to-day still plays
    assert g["bench"]["player_name"].tolist() == ["P10", "P11"]
    assert g["out"]["player_name"].tolist() == ["P1"]
    assert g["two_way"]["player_name"].tolist() == ["P12", "P13"]


def test_short_through():
    assert tf.short_through("2030-31 (player option)") == "thru '31 PO"
    assert tf.short_through("2028-29 (team option)") == "thru '29 TO"
    assert tf.short_through("2027-28") == "thru '28"
    assert tf.short_through("two-way") == "two-way" and tf.short_through(None) == ""


def test_standings_window_stays_inside_the_conference():
    st_ = pd.DataFrame({"team_slug": [f"t{i}" for i in range(15)] + ["east"],
                        "conference": ["West"] * 15 + ["East"],
                        "conference_rank": list(range(1, 16)) + [1]})
    assert tf.standings_window(st_, "t7")["team_slug"].tolist() == ["t5", "t6", "t7", "t8", "t9"]
    assert tf.standings_window(st_, "t0")["team_slug"].tolist() == ["t0", "t1", "t2", "t3", "t4"]
    assert tf.standings_window(st_, "t14")["conference_rank"].tolist() == [11, 12, 13, 14, 15]
    assert not len(tf.standings_window(st_, "nope"))


def test_pages_and_url_filters():
    assert tf.pick_page("team") == "team" and tf.pick_page(["team"]) == "team"
    assert tf.pick_page("junk") == "targets" and tf.pick_page(None) == "targets"
    assert tf.url_filters({"team": "x", "price": "2", "w": "1-2", "player": "5"}) == \
        {"price": "2", "w": "1-2"}


@pytest.mark.skipif(not LEAGUE, reason="run python -m src.league_targets first")
def test_targets_from_url_matches_the_page_filters():
    t = tf.load_team("oklahoma-city-thunder").targets
    assert len(tf.targets_from_url(t, {})) == len(t)
    cheap = tf.targets_from_url(t, {"maxsal": "5"})
    assert len(cheap) and (cheap["cap_hit"] <= 5e6).all()
    only2 = tf.targets_from_url(t, {"price": "2"})
    assert set(s[0] for s in only2["price_tier"]) == {"2"}



def _league():
    rows = []
    for b in ("a", "b", "c"):
        for pid, sc in ((1, .9), (2, .8), (3, .7 if b == "a" else .1)):
            rows.append({"buyer": b, "nba_player_id": float(pid), "score": sc,
                         "player_name": f"P{pid}", "team_slug": "utah-jazz", "cap_hit": 2e6,
                         "price_tier": "1 minimum", "role": "Big", "route": "salary matching"})
    return pd.DataFrame(rows)


def test_demand_counts_and_most_in_demand():
    d = tf.demand_counts(_league(), n=2)
    assert d.to_dict() == {1: 3, 2: 3}                     # P3 is only a's #3
    assert tf.demand_counts(_league(), n=3)[3] == 3
    m = tf.most_in_demand(_league(), n=2)
    assert m["Player"].tolist() == ["P1", "P2"] and m.loc[0, "Top-10 target for"] == "3 teams"
    assert m.loc[0, "Team"] == "Utah Jazz" and m.loc[0, "Price"] == "minimum"


def test_team_specific_and_two_way_order():
    t = pd.DataFrame({"nba_player_id": [1.0, 2.0, 3.0, 4.0], "score": [.80, .78, .60, .95],
                      "route": ["salary matching"] * 3 + ["two-way slot"]})
    demand = pd.Series({1: 30, 2: 1})
    out = tf.order_targets(t, demand, own_top={1})
    assert out["nba_player_id"].tolist() == [1.0, 2.0, 3.0, 4.0]     # two-way last
    assert out["demand"].tolist() == [30, 1, 0, 0] and out["demand_other"].tolist() == [29, 1, 0, 0]
    ts = tf.order_targets(t, demand, own_top={1}, team_specific_on=True)
    assert ts["nba_player_id"].tolist() == [2.0, 3.0, 1.0, 4.0]      # .80 - .25 (all 30 teams) drops
    assert ts["score"].tolist() == [.78, .60, .80, .95]               # scores themselves unchanged


@pytest.mark.skipif(not LEAGUE, reason="run python -m src.league_targets first")
def test_team_specific_toggle_from_the_url():
    at = AppTest.from_file(PAGE, default_timeout=120)
    at.query_params.update({"team": "oklahoma-city-thunder", "ts": "1"})
    at.run()
    assert not at.exception, at.exception
    tog = next(x for x in at.toggle if x.label.startswith("Team-specific"))
    assert tog.value and at.query_params["ts"] in ("1", ["1"])
    tog.set_value(False).run()
    assert "ts" not in at.query_params


@pytest.mark.skipif(not LEAGUE, reason="run python -m src.league_targets first")
def test_popup_close_button_closes_it():
    b = tf.load_team("oklahoma-city-thunder")
    pid = str(int(b.targets["nba_player_id"].dropna().iloc[0]))
    at = AppTest.from_file(PAGE, default_timeout=120)
    at.query_params.update({"team": "oklahoma-city-thunder", "list": "targets", "player": pid})
    at.run()
    next(x for x in at.button if x.label == "Close").click().run()
    assert not at.exception, at.exception
    assert at.session_state["popup_for"] is None
    assert "player" not in at.query_params and "list" not in at.query_params


def test_package_wording_matches_the_readme():
    b = tf.load_team("oklahoma-city-thunder") if LEAGUE else tf.load()
    texts = [tf.player_detail(b, n).get("packages", "") for n in b.targets["player_name"]]
    with_packages = [t for t in texts if t]
    assert with_packages, "no target lists any packages"
    assert all("passing the tool's implemented cap checks" in t for t in with_packages)
    assert not any("legal" in t for t in texts)


@pytest.mark.skipif(not LEAGUE, reason="run python -m src.league_targets first")
def test_salary_columns_sort_as_numbers():
    at = AppTest.from_file(PAGE, default_timeout=120)
    at.query_params.update({"team": "oklahoma-city-thunder"})
    at.run()
    assert not at.exception, at.exception
    for d in at.dataframe:
        if "Salary" in d.value:
            assert pd.api.types.is_float_dtype(d.value["Salary"]), list(d.value.columns)[:4]
    t = next(d.value for d in at.dataframe if "Moved last deadline" in d.value)
    b = tf.load_team("oklahoma-city-thunder")
    assert t["Salary"].notna().all() and t["Salary"].max() < 100   # $M, not dollars


# --- h7z2: Who could call (a seller's tab) ---------------------------------------------------

def _calls_league():
    """Four buyers; the seller is utah-jazz. Ties in score are broken by player id."""
    rows = []
    for buyer, picks in {"atlanta-hawks": [(1, .9), (9, .8), (2, .7)],
                         "boston-celtics": [(2, .9), (1, .9), (8, .5)],
                         "chicago-bulls": [(8, .9), (2, .4)],
                         "utah-jazz": [(1, .99)]}.items():          # a team's own row: ignored
        for pid, sc in picks:
            rows.append({"buyer": buyer, "nba_player_id": float(pid), "score": sc,
                         "player_name": f"P{pid}", "cap_hit": 3e6, "age": 24.0,
                         "price_tier": "3 several seconds", "role": "Big",
                         "team_record": "10-20",
                         "team_slug": "utah-jazz" if pid in (1, 2) else "denver-nuggets"})
    return pd.DataFrame(rows)


def test_who_could_call_counts_ranks_and_order():
    c = tf.who_could_call(_calls_league(), "utah-jazz", n=2)
    # BOS has P1 and P2 tied at .9: the lower id ranks first. ATL's #3 (P2) is outside the top 2.
    assert c["player_name"].tolist() == ["P1", "P2"]          # both 2 teams; P1's best rank wins
    p1, p2 = c.iloc[0], c.iloc[1]
    assert p1["n_teams"] == 2 and p1["teams"] == [("atlanta-hawks", 1), ("boston-celtics", 1)]
    assert p2["n_teams"] == 2 and p2["teams"] == [("boston-celtics", 2), ("chicago-bulls", 2)]
    assert all(b != "utah-jazz" for ts in c["teams"] for b, _ in ts)


def test_who_could_call_is_deterministic_and_uses_default_order():
    lg = _calls_league()
    a = tf.who_could_call(lg, "utah-jazz", n=3)
    b = tf.who_could_call(lg.sample(frac=1, random_state=7), "utah-jazz", n=3)
    pd.testing.assert_frame_equal(a, b)
    # n_teams agrees with the league demand counts (same default top n)
    d = tf.demand_counts(lg[lg["buyer"] != "utah-jazz"], n=3)
    assert {int(r.nba_player_id): r.n_teams for r in a.itertuples()} == {
        k: v for k, v in d.items() if k in (1, 2)}


def test_who_could_call_ties_within_a_list_go_by_id():
    rows = [{"buyer": "atlanta-hawks", "nba_player_id": float(p), "score": .5,
             "player_name": nm, "team_slug": "utah-jazz"}
            for p, nm in ((7, "Bo"), (3, "Al"), (5, "Al"))]
    c = tf.who_could_call(pd.DataFrame(rows), "utah-jazz", n=10)
    # tied scores in one list: ranked by id, so ids 3, 5, 7 rank 1, 2, 3
    assert c["nba_player_id"].tolist() == [3, 5, 7]


def test_who_could_call_empty_inputs():
    assert list(tf.who_could_call(pd.DataFrame(), "utah-jazz").columns) == tf.CALL_COLS
    assert not len(tf.who_could_call(_calls_league(), "miami-heat"))


def test_calls_pool_keeps_card_order_and_drops_unknown_players():
    calls = pd.DataFrame({"nba_player_id": [5, 2, 9]})
    roster = pd.DataFrame({"nba_player_id": [2, 5, 7], "player_name": ["B", "E", "G"]})
    assert tf.calls_pool(calls, roster)["player_name"].tolist() == ["E", "B"]
    assert not len(tf.calls_pool(calls.iloc[0:0], roster))


def test_calls_table_columns():
    c = tf.who_could_call(_calls_league(), "utah-jazz", n=2)
    t = tf.calls_table(c)
    assert t.columns.tolist() == ["Player", "Age", "Salary", "Estimated price", "Top-10 for",
                                  "Teams (their rank)"]
    assert t.loc[0, "Teams (their rank)"] == "ATL #1, BOS #1"
    assert t.loc[0, "Salary"] == 3.0 and t.loc[0, "Estimated price"] == "Several seconds"


@pytest.mark.skipif(not LEAGUE, reason="run python -m src.league_targets first")
def test_seller_tab_is_who_could_call_and_buyer_keeps_big_swings():
    sellers = [s for s in tf.league_targets()["team_slug"].dropna().unique()
               if tf.team_meta(s).get("posture") == "seller"]
    seller = sorted(sellers)[0]
    for slug, want, other in ((seller, "Who could call", "Big swings"),
                              ("oklahoma-city-thunder", "Big swings", "Who could call")):
        at = AppTest.from_file(PAGE, default_timeout=180)
        at.query_params["team"] = slug
        at.run()
        assert not at.exception, at.exception
        labels = [t.label for t in at.tabs]
        assert want in labels and other not in labels
    html = " ".join(h.value for h in at.get("html"))
    assert 'class="card call"' not in html


@pytest.mark.skipif(not LEAGUE, reason="run python -m src.league_targets first")
def test_who_could_call_popup_is_the_sellers_own_player():
    lt = tf.league_targets()
    seller = next(s for s in sorted(lt["team_slug"].dropna().unique())
                  if tf.team_meta(s).get("posture") == "seller"
                  and len(tf.who_could_call(lt, s)))
    c = tf.who_could_call(lt, seller)
    pid = int(c["nba_player_id"].iloc[0])
    at = AppTest.from_file(PAGE, default_timeout=180)
    at.query_params.update({"team": seller, "list": "calls", "player": str(pid)})
    at.run()
    assert not at.exception, at.exception
    labels = [t.label for t in at.tabs]
    assert "If this trade happens" not in labels and "Season stats" in labels
    html = " ".join(h.value for h in at.get("html"))
    assert "who could call" in html and 'class="card call"' in html
    # the team chip opens him on that team's own list, as a target
    buyer, _ = c["teams"].iloc[0][0]
    at = AppTest.from_file(PAGE, default_timeout=180)
    at.query_params.update({"team": buyer, "list": "targets", "player": str(pid)})
    at.run()
    assert not at.exception, at.exception
    assert "If this trade happens" in [t.label for t in at.tabs]
    assert not any("isn't in the list" in w.value for w in at.warning)


def test_call_card_links_and_wording():
    from src import ui
    r = tf.who_could_call(_calls_league(), "utah-jazz", n=2).iloc[0]
    html = ui.call_card(r, {"atlanta-hawks": 1610612737}, "?team=utah-jazz&list=calls&player=1",
                        lambda b, row: f"?team={b}&list=targets&player=1", tf.team_name)
    assert html.count('class="cchip"') == 2 and "?team=atlanta-hawks&amp;list=targets" in html
    assert "Top-10 target for 2 other teams" in html and "Atlanta Hawks ranks him 1st" in html
    assert 'class="open" href="?team=utah-jazz&amp;list=calls&amp;player=1"' in html
    assert "Several seconds" in html and "estimated price" in html
    assert 'class="cardlink"' not in html                     # chips are links: no card link
    bare = ui.call_card(r, {}, "", lambda b, row: "")
    assert "<a " not in bare and "Full view" not in bare


def test_who_could_call_players_tied_on_teams_and_rank_go_by_name_then_id():
    rows = [{"buyer": b, "nba_player_id": float(p), "score": .5, "player_name": nm,
             "team_slug": "utah-jazz"}
            for b, p, nm in (("atlanta-hawks", 9, "Zed"), ("boston-celtics", 4, "Amy"),
                             ("chicago-bulls", 8, "Amy"), ("denver-nuggets", 6, "Amy"))]
    c = tf.who_could_call(pd.DataFrame(rows), "utah-jazz")
    assert c["nba_player_id"].tolist() == [4, 6, 8, 9]      # each 1 team, #1: name, then id


# --- h7z2: Who could call, Stars and Upside sections ------------------------------------------

def _swings_league():
    rows = []
    for buyer, picks in {"atlanta-hawks": [(1, .9), (7, .8), (2, .6)],
                         "boston-celtics": [(2, .7), (1, .5)],
                         "utah-jazz": [(1, .99)]}.items():
        for pid, sc in picks:
            rows.append({"buyer": buyer, "nba_player_id": float(pid), "score": sc,
                         "player_name": f"P{pid}", "cap_hit": 30e6, "age": 29.0,
                         "price_tier": "4 protected first", "role": "Wing",
                         "team_record": "10-20",
                         "team_slug": "utah-jazz" if pid in (1, 2) else "denver-nuggets"})
    return pd.DataFrame(rows)


def test_stars_section_counts_whole_big_swings_lists_with_ranks():
    c = tf.who_could_call_stars(_swings_league(), "utah-jazz")
    assert c["player_name"].tolist() == ["P1", "P2"]            # 2 teams each; P1 best #1
    assert c.iloc[0]["teams"] == [("atlanta-hawks", 1), ("boston-celtics", 2)]
    assert c.iloc[1]["teams"] == [("boston-celtics", 1), ("atlanta-hawks", 3)]  # whole list
    assert (c["star_price"] == tf.STAR_PRICE_TEXT).all()
    assert not len(tf.who_could_call_stars(pd.DataFrame(), "utah-jazz"))


def test_upside_section_keeps_count_and_reason_only():
    rows = [{"buyer": b, "nba_player_id": float(p), "upside_score": sc, "player_name": nm,
             "team_slug": "utah-jazz", "why": "age 20; #5 pick (2025); 25 mpg"}
            for b, p, nm, sc in (("atlanta-hawks", 3, "Cy", .9), ("boston-celtics", 3, "Cy", .2),
                                 ("atlanta-hawks", 4, "Al", .1), ("utah-jazz", 5, "Ed", .9))]
    u = tf.who_could_call_upside(pd.DataFrame(rows), "utah-jazz")
    assert u["player_name"].tolist() == ["Cy", "Al"] and u["n_teams"].tolist() == [2, 1]
    assert "best_rank" not in u and u.loc[0, "why"].startswith("age 20")
    assert list(tf.who_could_call_upside(pd.DataFrame(), "utah-jazz").columns) == \
        tf.UPSIDE_CALL_COLS


def test_calls_pool_joins_sections_in_order_once_each():
    roster = pd.DataFrame({"nba_player_id": [1, 2, 3, 4], "player_name": list("ABCD")})
    secs = [pd.DataFrame({"nba_player_id": [3]}), pd.DataFrame({"nba_player_id": [1, 3]}),
            pd.DataFrame({"nba_player_id": [4, 9]})]
    assert tf.calls_pool(secs, roster)["player_name"].tolist() == ["C", "A", "D"]
    assert not len(tf.calls_pool([pd.DataFrame(), pd.DataFrame()], roster))


def test_upside_call_card_has_no_chips_and_says_eligibility_not_demand():
    from src import ui
    r = pd.Series({"nba_player_id": 3, "player_name": "Cy", "team_slug": "utah-jazz",
                   "team_record": "10-20", "age": 20.0, "cap_hit": 4e6, "draft_year": 2025,
                   "draft_number": 5, "future_years_with_salary": 2,
                   "why": "age 20; #5 pick (2025); 25 mpg", "n_teams": 29, "teams": []})
    h = ui.upside_call_card(r, {}, "?team=utah-jazz&list=calls&player=3")
    assert "On 29 other teams' upside lists" in h and 'class="cchip"' not in h
    assert "#5 pick (2025)" in h and "Full view" in h and "Top-10" not in h
    assert "On 1 other team's upside list" in ui.upside_call_card(r.copy().set_axis(r.index)
                                                                  .replace({29: 1}), {}, "")


def test_stars_card_uses_big_swings_wording_and_price():
    from src import ui
    r = tf.who_could_call_stars(_swings_league(), "utah-jazz").iloc[0]
    h = ui.call_card(r, {}, "", lambda b, row: f"?team={b}&list=swings&player=1", tf.team_name,
                     list_name="Big swings list", price=tf.STAR_PRICE_TEXT,
                     price_note=tf.STAR_PRICE_NOTE,
                     count_line="On 2 other teams' Big swings lists")
    assert "Atlanta Hawks ranks him 1st on its Big swings list" in h
    assert "list=swings" in h and "Real asset" in h and "firsts or young players" in h
    assert "Top-10" not in h


@pytest.mark.skipif(not LEAGUE, reason="run python -m src.league_targets first")
def test_star_ranks_match_each_buyers_big_swings_page():
    sw = tf.league_swings()
    sellers = sorted(sw["team_slug"].dropna().unique())
    checked = 0
    for seller in sellers:
        for _, r in tf.who_could_call_stars(sw, seller).iterrows():
            for buyer, k in r["teams"]:
                page = tf.swings_for(buyer, sw)
                assert tf.find_player(page, r["nba_player_id"]) == k - 1
                checked += 1
    assert checked > 0


@pytest.mark.skipif(not LEAGUE, reason="run python -m src.league_targets first")
def test_seller_tab_has_three_sections_and_star_chip_opens_big_swings():
    sw = tf.league_swings()
    seller = next(s for s in sorted(sw["team_slug"].dropna().unique())
                  if tf.team_meta(s).get("posture") == "seller"
                  and len(tf.who_could_call_stars(sw, s)))
    at = AppTest.from_file(PAGE, default_timeout=180)
    at.query_params["team"] = seller
    at.run()
    assert not at.exception, at.exception
    html = " ".join(h.value for h in at.get("html"))
    for h in ("<h3>Stars</h3>", "<h3>Help now</h3>", "<h3>Upside</h3>"):
        assert h in html
    assert "list=swings" in html and "firsts or young players" in html
    star = tf.who_could_call_stars(sw, seller).iloc[0]
    buyer, _ = star["teams"][0]
    at = AppTest.from_file(PAGE, default_timeout=180)
    at.query_params.update({"team": buyer, "list": "swings",
                            "player": str(int(star["nba_player_id"]))})
    at.run()
    assert not at.exception, at.exception
    assert not any("isn't in the list" in w.value for w in at.warning)
    assert star["player_name"] in " ".join(h.value for h in at.get("html"))
