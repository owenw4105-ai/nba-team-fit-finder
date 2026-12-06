"""Availability rules (src/availability.py) on small synthetic tables, plus checks on the
committed real data when present. No network."""
from datetime import date

import pandas as pd
import pytest

from src import availability as av
from src.cap_config import cap_year
from src.cap_rules import TeamCap, TradeException
from src.data_ingestion import PROCESSED_DIR

CY = cap_year("2026-27")
AS_OF = date(2026, 12, 6)


def row(**kw):
    base = {"status": "salary", "cap_hit": 3_000_000, "age": 25, "games_now": 15,
            "mpg_now": 20.0, "mpg_last": 20.0, "pie_last": 9.0, "posture": "middle",
            "team_record": "10-10"}
    base.update(kw)
    return pd.Series(base)


# --- price tiers -------------------------------------------------------------------------------

def test_two_way_and_non_guaranteed_are_minimum():
    assert av.price_tier(row(status="two_way", cap_hit=None))[0] == av.TIER_MINIMUM
    assert av.price_tier(row(status="non_guaranteed", cap_hit=0))[0] == av.TIER_MINIMUM


def test_clifford_shape_is_second_round_tier():
    # Clifford before the trade: $3.26M rookie deal, ~25 mpg last season, out of the
    # Kings' rotation this season, Kings 2-19. (Pre-trade mpg is illustrative.)
    t, why = av.price_tier(row(cap_hit=3_263_400, age=24, mpg_now=8.0, mpg_last=25.1,
                               pie_last=6.2, posture="seller", team_record="2-19"))
    assert t == av.TIER_SECONDS
    assert "minutes down sharply" in why and "outside the rotation" in why


def test_seller_bench_player_goes_for_seconds_but_seller_starter_does_not():
    assert av.price_tier(row(posture="seller", mpg_now=16.0))[0] == av.TIER_SECONDS
    assert av.price_tier(row(posture="seller", mpg_now=26.0, mpg_last=26.0))[0] == av.TIER_FIRST


def test_last_season_starter_not_cheap_unless_minutes_collapsed():
    assert av.price_tier(row(mpg_now=25.0, mpg_last=32.0))[0] == av.TIER_FIRST
    assert av.price_tier(row(mpg_now=10.0, mpg_last=32.0))[0] == av.TIER_SECONDS


def test_big_contract_starter_or_high_pie_is_real_asset():
    assert av.price_tier(row(cap_hit=20_000_000))[0] == av.TIER_ASSET
    assert av.price_tier(row(mpg_now=30.0, mpg_last=30.0))[0] == av.TIER_ASSET
    assert av.price_tier(row(pie_last=13.0))[0] == av.TIER_ASSET


def test_young_player_who_plays_gets_prospect_premium():
    assert av.price_tier(row(age=21, mpg_now=18.0, mpg_last=10.0))[0] == av.TIER_FIRST


def test_team_posture():
    assert av.team_posture(0.30) == "seller"
    assert av.team_posture(0.50) == "middle"
    assert av.team_posture(0.70) == "buyer"
    assert av.team_posture(float("nan")) == "unknown"


def test_restriction_date_parsing():
    assert av._restriction_date("Can't trade until Dec 15, 2026") == date(2026, 12, 15)
    assert av._restriction_date("Poison pill until Jul 1, 2027") == date(2027, 7, 1)
    assert av._restriction_date(None) is None


# --- routes for OKC --------------------------------------------------------------------------------

OKC_NOW = TeamCap("okc", 219_833_637, 217_648_521, 218_148_521, standard_roster=15)
WIGGINS_LEFT = TradeException(5_764_638, date(2026, 7, 6), "Wiggins remainder")
DORT = TradeException(17_722_222, date(2026, 7, 19), "Dort")


def budget(cap=OKC_NOW, tpes=(WIGGINS_LEFT, DORT), outgoing=()):
    return av.Budget("okc", cap, tpes, outgoing, CY.second_apron, two_way_open=0)


def test_small_salary_fits_picks_only_and_needs_roster_spot():
    r = av.okc_route(row(cap_hit=2_400_000), budget(), CY, AS_OF)
    assert r["route"] == av.ROUTE_TPE
    assert "waive" in r["roster_note"]
    assert r["tax_change"] > 0


def test_budget_line_blocks_big_absorb_even_with_big_exception():
    # $5M fits the Dort exception but would put OKC over the second apron
    r = av.okc_route(row(cap_hit=5_000_000), budget(), CY, AS_OF)
    assert r["route"] == av.ROUTE_NONE


def test_matching_uses_listed_outgoing_players_and_respects_trade_dates():
    out = (("Kenrich Williams", 5_000_000, date(2026, 12, 15)),
           ("Nikola Topic", 5_429_760, None))
    r = av.okc_route(row(cap_hit=5_000_000), budget(outgoing=out), CY, AS_OF)
    assert r["route"] == av.ROUTE_MATCH and r["send_out"] == "Nikola Topic"
    r = av.okc_route(row(cap_hit=10_000_000), budget(outgoing=out), CY, AS_OF)
    assert r["route"] == av.ROUTE_NONE and "Kenrich Williams (Dec 15)" in r["route_note"]
    r = av.okc_route(row(cap_hit=10_000_000), budget(outgoing=out), CY, date(2026, 12, 16))
    assert r["route"] == av.ROUTE_MATCH and r["send_out"] == "Kenrich Williams + Nikola Topic"


def test_clifford_route_before_the_trade():
    # OKC before Clifford: $3,263,400 less on the books, full Wiggins exception.
    before = TeamCap("okc", 219_833_637 - 3_263_400, 217_648_521 - 3_263_400,
                     218_148_521 - 3_263_400, standard_roster=15)
    wiggins = TradeException(9_028_038, date(2026, 7, 6), "Wiggins")
    r = av.okc_route(row(cap_hit=3_263_400), budget(cap=before, tpes=(wiggins,)), CY, AS_OF)
    assert r["route"] == av.ROUTE_TPE
    assert r["tax_change"] == pytest.approx(11_421_900, abs=1)


def test_two_way_needs_open_slot():
    r = av.okc_route(row(status="two_way", cap_hit=None), budget(), CY, AS_OF)
    assert r["route"] == av.ROUTE_NONE and "3/3" in r["roster_note"]


# --- real data -----------------------------------------------------------------------------------

REAL = [PROCESSED_DIR / f for f in ("salaries_2026-27.csv", "team_cap_2026-27.csv",
                                    "players_2026-27_to_date.csv", "standings_2026-27.csv",
                                    "league_players_2025-26.csv")]


@pytest.mark.skipif(not all(p.exists() for p in REAL), reason="needs the 2026-27 data files")
def test_real_okc_budget_and_output():
    rd = lambda p: pd.read_csv(p)  # noqa: E731
    salaries, team_cap, current, standings, last = map(rd, REAL)
    b = av.load_budget("oklahoma-city-thunder", salaries, team_cap, CY)
    assert b.budget_line - b.cap.apron_salary == 3_537_479
    assert {n for n, _, _ in b.outgoing} == {"Kenrich Williams", "Nikola Topic",
                                             "Thomas Sorber"}
    out = av.build("oklahoma-city-thunder", "2026-27", salaries, team_cap, current, last,
                   standings, b, AS_OF)
    assert not (out["team_slug"] == "oklahoma-city-thunder").any()
    assert out["player_name"].is_unique or out.duplicated(["player_name", "team_slug"]).sum() == 0
    real = out[out["realistic"]]
    assert len(real) > 0
    assert (real["route"] != av.ROUTE_NONE).all() and real["tradable_now"].all()
    # nobody realistic pushes OKC over the second apron
    assert not real["route_note"].str.contains("won't fit").any()
