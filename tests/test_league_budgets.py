"""Budgets and keep tiers for all 30 teams (src/league_budgets.py) and the trade-exceptions
page parser (src/trade_exceptions.py). Small made-up tables plus real-data checks when the
files exist. No network."""
from datetime import date

import pandas as pd
import pytest

from src import availability as av
from src import league_budgets as lb
from src import trade_exceptions as te
from src.cap_config import cap_year
from src.cap_rules import check_trade
from src.data_ingestion import PROCESSED_DIR

CY = cap_year("2026-27")
AS_OF = date(2026, 12, 6)


def p(**kw):
    base = {"cap_hit": 5_000_000, "minutes_rank": 8, "trade_restriction": None,
            "draft_year": 2020, "draft_round": 1, "draft_number": 20, "mpg_now": 18.0}
    base.update(kw)
    return pd.Series(base)


# --- automatic keep tiers -------------------------------------------------------------------

@pytest.mark.parametrize("kw,tier", [
    ({"trade_restriction": "Poison pill until Jul 1, 2027"}, av.KEEP_UNTOUCHABLE),
    ({"cap_hit": 40_000_000}, av.KEEP_UNTOUCHABLE),           # >= 20% of the cap
    ({"minutes_rank": 3}, av.KEEP_UNTOUCHABLE),
    ({"draft_year": 2024, "draft_number": 6}, av.KEEP_PREFER),
    ({"draft_year": 2022, "draft_number": 6}, av.KEEP_AVAILABLE),   # 5 drafts ago
    ({"draft_year": 2026, "draft_number": 16, "mpg_now": 19.7}, av.KEEP_PREFER),
    ({"draft_year": 2026, "draft_number": 16, "mpg_now": 8.0}, av.KEEP_AVAILABLE),
    ({"draft_year": 2026, "draft_round": 2, "draft_number": 40}, av.KEEP_AVAILABLE),
    ({}, av.KEEP_AVAILABLE),
])
def test_auto_tier(kw, tier):
    assert lb.auto_tier(p(**kw), CY, 2026)[0] == tier


def roster():
    return pd.DataFrame({
        "team_slug": ["okc"] * 3 + ["uta"] * 2,
        "player_name": ["Star", "Kid", "Vet", "A", "B"], "nba_player_id": [1, 2, 3, 4, 5],
        "cap_hit": [40e6, 5e6, 9e6, 8e6, 3e6], "mpg_now": [34.0, 10.0, 20.0, 30.0, 12.0],
        "minutes_rank": [1, 9, 5, 1, 7], "trade_restriction": [None] * 5,
        "draft_year": [2018, 2024, 2015, 2019, 2023], "draft_round": [1] * 5,
        "draft_number": [11, 9, 30, 5, 25]})


def test_keep_tiers_manual_file_overrides_auto(tmp_path, monkeypatch):
    monkeypatch.setattr(lb, "MANUAL_PREFIX", {"okc": "okc"})
    (tmp_path / "okc_keep_tiers.csv").write_text(
        "player_name,tier,no_aggregate_until,note\nVet,prefer_keep,,Owen\n"
        "Kid,available,2027-01-08,just acquired\n", encoding="utf-8")
    k = lb.keep_tiers(roster(), CY, "2026-27", manual_dir=tmp_path).set_index("player_name")
    assert k.loc["Star", "tier"] == av.KEEP_UNTOUCHABLE and k.loc["Star", "source"] == "auto"
    assert k.loc["Vet", "tier"] == av.KEEP_PREFER and k.loc["Vet", "source"] == "manual"
    assert k.loc["Kid", "no_aggregate_until"] == "2027-01-08"
    assert k.loc["A", "tier"] == av.KEEP_UNTOUCHABLE                  # top minutes on UTA


def team_cap(apron):
    return pd.DataFrame({"team_slug": ["okc"], "cap_allocations": [apron + 1_000_000],
                         "tax_salaries": [apron - 500_000], "apron_salaries": [apron],
                         "standard_players": [15], "two_way_players": [2]})


def exceptions():
    return pd.DataFrame({
        "team_slug": ["okc"] * 4,
        "type": ["Traded Player", "Traded Player", "Traded Player", "Disabled Player"],
        "created_from": ["Big", "Old", "Used up", "DPE"],
        "created": ["2026-07-19", "2025-12-01", "2026-07-06", "2026-03-10"],
        "expires": ["2027-07-19", "2026-12-01", "2027-07-06", "2027-03-10"],
        "available": [17_722_222, 5_000_000, 0, 1_700_000]})


def test_team_budget_line_exceptions_and_outgoing(monkeypatch):
    monkeypatch.setattr(lb, "MANUAL_PREFIX", {})
    tiers = lb.keep_tiers(roster(), CY, "2026-27")
    b = lb.team_budget("okc", team_cap(218_148_521), tiers, exceptions(), CY, AS_OF)
    assert b.budget_line == CY.second_apron
    assert [e.label for e in b.exceptions] == ["Big"]   # expired, used-up and DPE left out
    assert {n for n, _, _ in b.outgoing} == {"Kid", "Vet"}           # no untouchable
    assert b.tiers == {"Kid": av.KEEP_PREFER, "Vet": av.KEEP_AVAILABLE}
    assert b.two_way_open == 1 and b.minutes["Vet"] == 20.0
    over = lb.team_budget("okc", team_cap(CY.second_apron + 5_000_000), tiers, None, CY,
                          AS_OF)
    assert over.budget_line == CY.second_apron + 5_000_000           # can't add salary
    r = av.okc_route(pd.Series({"cap_hit": 3_000_000, "status": "salary"}), b, CY, AS_OF)
    # h7e2: the roster is full (15) and Vet plays 20 mpg, so nobody can be waived: the
    # one-for-one beats absorbing him into the exception
    assert r["route"] == av.ROUTE_MATCH and r["send_out"] == "Vet"
    room = lb.team_budget("okc", team_cap(218_148_521).assign(standard_players=14), tiers,
                          exceptions(), CY, AS_OF)
    r = av.okc_route(pd.Series({"cap_hit": 3_000_000, "status": "salary"}), room, CY, AS_OF)
    assert r["route"] == av.ROUTE_TPE and r["waive"] == ""


def test_budgets_table_one_row_per_team(monkeypatch):
    monkeypatch.setattr(lb, "MANUAL_PREFIX", {})
    tiers = lb.keep_tiers(roster(), CY, "2026-27")
    st = pd.DataFrame({"team_slug": ["okc"], "wins": [11], "losses": [11], "win_pct": [0.5]})
    t = lb.budgets_table(team_cap(218_148_521), st, tiers, exceptions(), CY, AS_OF)
    row = t.iloc[0]
    assert len(t) == 1 and row["record"] == "11-11" and row["posture"] == "middle"
    assert row["room_to_line"] == CY.second_apron - 218_148_521
    assert row["n_exceptions"] == 1 and row["largest_exception"] == 17_722_222
    assert (row["untouchable"], row["prefer_keep"], row["available"]) == (1, 1, 1)


# --- trade-exceptions page parser -----------------------------------------------------------

PAGE = """<table><tbody>
<tr><td><a class="link" href="x" title="LA&#x20;Clippers">LAC</a></td>
<td><span>Traded Player</span></td><td>Kobe Brown trade with IND</td>
<td>Feb 5, 2027<small>Fri</small></td><td>$2,654,880</td><td>$2,654,880</td></tr>
<tr><td><a class="link" href="x" title="Denver Nuggets">DEN</a></td>
<td>Traded Player</td><td>Payton Watson trade with CLE - unusable if over 2nd Apron</td>
<td>Aug 20, 2027</td><td>$10,232,558</td><td>$9,000,000</td></tr>
</tbody></table>"""


def test_parse_trade_exceptions_page():
    df = te.parse(PAGE).set_index("team")
    assert df.loc["LAC", "team_slug"] == "la-clippers"
    assert df.loc["LAC", "created"] == date(2026, 2, 5)              # expiry minus a year
    assert df.loc["DEN", "available"] == 9_000_000
    assert df.loc["DEN", "note"] == "unusable if over 2nd apron"
    assert df.loc["DEN", "created_from"] == "Payton Watson trade with CLE"
    with pytest.raises(ValueError):
        te.parse("<html>nothing here</html>")


# --- real data ------------------------------------------------------------------------------

TE_FILE = PROCESSED_DIR / "trade_exceptions_2026-27.csv"


@pytest.mark.skipif(not TE_FILE.exists(), reason="run src.trade_exceptions --build first")
def test_real_okc_exceptions_match_hand_entered_file():
    league = pd.read_csv(TE_FILE)
    okc = league[league["team_slug"] == "oklahoma-city-thunder"]
    manual = pd.read_csv(av.MANUAL_DIR / "okc_trade_exceptions.csv")
    assert set(manual["amount"]) <= set(okc["available"])
    # last February's exception: created before the offseason, so it hard-caps OKC at the
    # first apron, which OKC is already above: unusable
    dieng = okc[okc["created_from"].str.contains("Dieng")].iloc[0]
    tc = pd.read_csv(PROCESSED_DIR / "team_cap_2026-27.csv")
    st = pd.read_csv(PROCESSED_DIR / "standings_2026-27.csv")
    tiers = pd.read_csv(PROCESSED_DIR / "keep_tiers_2026-27.csv") if (
        PROCESSED_DIR / "keep_tiers_2026-27.csv").exists() else None
    if tiers is None:
        pytest.skip("run src.league_budgets first")
    b = lb.team_budget("oklahoma-city-thunder", tc, tiers, league, CY, AS_OF)
    tpe = next(e for e in b.exceptions if "Dieng" in e.label)
    assert not check_trade(b.cap, [], [int(dieng["available"])], CY, tpe=tpe).legal
    assert len(lb.budgets_table(tc, st, tiers, league, CY, AS_OF)) == 30
