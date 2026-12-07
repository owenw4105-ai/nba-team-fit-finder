"""Deal-shaped packages and the comparables backtest (src/comparables.py), the starter keep
rule (src/league_budgets.py) and the salary-filler preference (src/availability.py).
Small made-up tables; real-data checks when the files exist. No network."""
from datetime import date

import pandas as pd
import pytest

from src import availability as av
from src import comparables as cp
from src import league_budgets as lb
from src.cap_config import cap_year
from src.cap_rules import TeamCap
from src.data_ingestion import PROCESSED_DIR

CY = cap_year("2026-27")


# --- last deadline's deals -----------------------------------------------------------------
def trade_rows():
    rows = [
        # T1: A buys Star from B with a 1st + a 2nd, B takes back Filler
        ("T1", "B", "A", "player", "Star", None, None, None, ""),
        ("T1", "A", "B", "player", "Filler", None, None, None, ""),
        ("T1", "A", "B", "pick", None, 2026, 1, "A", "none"),
        ("T1", "A", "B", "pick", None, 2028, 2, "A", "none"),
        # T2: C takes Role into an exception for one 2nd
        ("T2", "D", "C", "player", "Role", None, None, None, ""),
        ("T2", "C", "D", "pick", None, 2030, 2, "C", "none"),
        # T3: player for player
        ("T3", "E", "F", "player", "Vet", None, None, None, ""),
        ("T3", "F", "E", "player", "Other", None, None, None, ""),
    ]
    cols = ["trade_id", "from_team", "to_team", "asset_type", "player_name", "pick_year",
            "pick_round", "pick_original_team", "pick_protections"]
    return pd.DataFrame(rows, columns=cols)


def moves():
    names = ["Star", "Filler", "Role", "Vet", "Other"]
    return pd.DataFrame({
        "player_name": names, "traded": True,
        "team_posture": ["seller", "contender", "seller", "middle", "middle"],
        "age": [28, 30, 31, 33, 27], "mpg": [30, 12, 18, 20, 20],
        "pie": [0.12, 0.07, 0.08, 0.09, 0.09],
        "cap_hit_2025_26": [30e6, 8e6, 5e6, 10e6, 10e6]})


def test_asset_points_values_rounds_years_and_protections():
    first = cp.asset_points(pd.Series({"asset_type": "pick", "pick_year": 2026,
                                       "pick_round": 1, "pick_protections": "none"}))
    later = cp.asset_points(pd.Series({"asset_type": "pick", "pick_year": 2030,
                                       "pick_round": 1, "pick_protections": "none"}))
    prot = cp.asset_points(pd.Series({"asset_type": "pick", "pick_year": 2026,
                                      "pick_round": 1, "pick_protections": "top-4 protected"}))
    second = cp.asset_points(pd.Series({"asset_type": "pick", "pick_year": 2026,
                                        "pick_round": 2, "pick_protections": "none"}))
    assert first == pytest.approx(cp.FIRST_AVG) and later < first and prot < first
    assert second == pytest.approx(cp.SECOND_AVG)
    assert cp.asset_points(pd.Series({"asset_type": "cash"})) == cp.CASH_POINTS


def test_first_value_uses_the_original_teams_record_for_this_june():
    ranks = {"BAD": 30, "GOOD": 1}
    assert cp.first_value("BAD", 0, ranks) > cp.first_value("GOOD", 0, ranks)
    assert cp.first_value("GOOD", 3, ranks) == cp.FIRST_AVG


def test_past_prices_drops_the_take_back_half():
    p = cp.past_prices(trade_rows(), moves()).set_index("player_name")
    assert p.loc["Star", "price_points"] > 30
    assert "Filler" not in p.index                       # what B took back for Star
    assert p.loc["Role", "price_points"] > 0
    assert p.loc["Vet", "price_points"] == 0 and p.loc["Other", "price_points"] == 0
    assert cp.deal_text(p.reset_index().iloc[0]) == "Star to A for Filler + 1 first + 1 second"


def test_deal_sides_keep_the_side_that_paid():
    s = cp.deal_sides(trade_rows()).set_index(["trade_id", "team"])
    assert ("T1", "B") not in s.index                    # B received picks: the seller
    assert s.loc[("T1", "A"), "sweetener"] == cp.FIRST
    assert s.loc[("T1", "A"), "players_out"] == 1
    assert s.loc[("T2", "C"), "sweetener"] == cp.ONE_SECOND
    assert s.loc[("T2", "C"), "players_out"] == 0
    assert s.loc[("T3", "F"), "sweetener"] == cp.NONE
    assert s.loc[("T2", "C"), "text"] == "Role to C for 1 second"


# --- packages ------------------------------------------------------------------------------
@pytest.mark.parametrize("tier,sends,kind", [
    (av.TIER_MINIMUM, True, cp.NONE), (av.TIER_MINIMUM, False, cp.NONE),
    (av.TIER_SECONDS, True, cp.NONE), (av.TIER_SECONDS, False, cp.ONE_SECOND),
    (av.TIER_SEVERAL, True, cp.ONE_SECOND), (av.TIER_FIRST, True, cp.FIRST)])
def test_sweetener_for(tier, sends, kind):
    assert cp.sweetener_for(tier, sends) == kind


def picks(*rows):
    return pd.DataFrame(rows, columns=["year", "round", "original", "value"])


def test_choose_picks_uses_the_cheapest_and_says_when_short():
    p = picks((2028, 2, "OKC", 3.5), (2032, 2, "OKC", 2.6), (2030, 1, "OKC", 30.0))
    assert cp.choose_picks(cp.NONE, p) == ("", "")
    assert cp.choose_picks(cp.ONE_SECOND, p)[0] == "2032 OKC 2nd"
    assert cp.choose_picks(cp.TWO_SECONDS, p)[0] == "2028 OKC 2nd + 2032 OKC 2nd"
    text, note = cp.choose_picks(cp.FIRST, p)
    assert text == "2030 OKC 1st" and "protections" in note
    text, note = cp.choose_picks(cp.FIRST, picks((2028, 2, "OKC", 3.5)))
    assert "hard to pay" in note
    assert cp.choose_picks(cp.ONE_SECOND, picks())[1].startswith("no tradable seconds")


def test_buyer_picks_skip_unlikely_and_stepien_blocked_picks():
    v = pd.DataFrame({"holder": "OKC", "year": [2027, 2028, 2029, 2030],
                      "round": [2, 2, 1, 1], "original": "OKC",
                      "value": [4.0, 3.0, 30.0, 28.0], "p_pick": [1.0, 0.2, 1.0, 1.0],
                      "tradable": [True, True, False, True],
                      "method": ["owned", "range", "owned", "owned"]})
    b = cp.buyer_picks(v, "oklahoma-city-thunder")
    assert list(zip(b["year"], b["round"])) == [(2027, 2), (2030, 1)]


def test_plausibility_labels():
    assert cp.plausibility(cp.NONE, 1, "", "") == cp.CONVENTIONAL
    assert cp.plausibility(cp.ONE_SECOND, 2, "Sorber", "") == cp.AGGRESSIVE
    assert cp.plausibility(cp.FIRST, 1, "", "a first, likely with protections") == cp.AGGRESSIVE
    assert cp.plausibility(cp.ONE_SECOND, 3, "", "") == cp.STRETCH
    assert cp.plausibility(cp.FIRST, 1, "", "no tradable first and few seconds: hard to pay "
                                            "this price") == cp.STRETCH


def test_add_packages_end_to_end():
    a = pd.DataFrame({
        "player_name": ["Min", "Role", "Prospect"],
        "price_tier": [av.TIER_MINIMUM, av.TIER_SEVERAL, av.TIER_FIRST],
        "send_out": ["Topic", "Kenrich + Topic (from Dec 15)", ""],
        "uses_keep": ["", "", ""]})
    v = pd.DataFrame({"holder": "OKC", "year": [2032, 2033], "round": [2, 1],
                      "original": "OKC", "value": [2.6, 24.0], "p_pick": 1.0,
                      "tradable": True, "method": "owned"})
    out = cp.add_packages(a, v, "oklahoma-city-thunder", cp.deal_sides(trade_rows()))
    out = out.set_index("player_name")
    assert out.loc["Min", "deal_shape"] == "1 player"
    assert out.loc["Role", "deal_shape"] == "2 players + 1 second"
    assert out.loc["Role", "send_picks"] == "2032 OKC 2nd"
    assert out.loc["Prospect", "deal_shape"] == "no players (trade exception) + first"
    assert out.loc["Prospect", "plausibility"] == cp.AGGRESSIVE
    assert out.loc["Min", "precedents"].startswith("1 of last deadline's 3 deals")
    assert out.loc["Role", "precedents"] == "no deal at last deadline had this shape"


# --- keep tiers and salary filler ----------------------------------------------------------
def test_starter_rule_only_on_teams_that_arent_selling():
    r = pd.Series({"minutes_rank": 4, "cap_hit": 10e6, "trade_restriction": None,
                   "draft_year": None, "draft_number": None, "mpg_now": 25})
    assert lb.auto_tier(r.copy(), CY, 2026)[0] == av.KEEP_AVAILABLE        # no posture
    assert lb.auto_tier(pd.concat([r, pd.Series({"posture": "buyer"})]), CY,
                        2026)[0] == av.KEEP_PREFER
    assert lb.auto_tier(pd.concat([r, pd.Series({"posture": "seller"})]), CY,
                        2026)[0] == av.KEEP_AVAILABLE


def test_salary_filler_prefers_the_smaller_role_and_shorter_deal():
    cap = TeamCap("x", 150_000_000, 150_000_000, 150_000_000, 14)
    b = av.Budget("x", cap, (), (("Starter", 10_000_000, None), ("Bench", 10_000_000, None),
                                 ("Bench2", 10_000_000, None)),
                  CY.second_apron, 0, {}, {}, {"Starter": 30.0, "Bench": 8.0, "Bench2": 9.0},
                  {"Starter": 0, "Bench": 3, "Bench2": 0})
    r = pd.Series({"cap_hit": 9_000_000, "status": "salary"})
    out = av.okc_route(r, b, CY, date(2026, 12, 6))
    assert out["send_out"] == "Bench2"          # same 5-mpg step as Bench, shorter deal


# --- real data -----------------------------------------------------------------------------
TRADES = PROCESSED_DIR.parent / "manual" / "deadline_trades_2025-26.csv"
MOVES = PROCESSED_DIR / "deadline_moves_2025-26.csv"


@pytest.mark.skipif(not (TRADES.exists() and MOVES.exists()), reason="deadline data missing")
def test_real_deal_sides_and_backtest_run():
    sides = cp.deal_sides(pd.read_csv(TRADES))
    assert sides["trade_id"].nunique() >= 20
    shares = sides["sweetener"].value_counts(normalize=True)
    assert shares.get(cp.NONE, 0) + shares.get(cp.CASH, 0) > 0.3     # many deals: no pick
    pool = cp.past_prices(pd.read_csv(TRADES), pd.read_csv(MOVES))
    s = cp.backtest_summary(cp.backtest(pool.head(15)))
    assert s["deals"] == 15 and -1 <= s["rank_corr"] <= 1
