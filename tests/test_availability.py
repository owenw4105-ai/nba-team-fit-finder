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


def test_seller_bench_player_goes_for_seconds_rotation_player_for_several():
    assert av.price_tier(row(posture="seller", mpg_now=16.0))[0] == av.TIER_SECONDS
    assert av.price_tier(row(posture="seller", mpg_now=26.0, mpg_last=26.0))[0] == \
        av.TIER_SEVERAL


def test_rotation_player_costs_several_seconds_not_a_first():
    # 2025-26 deadline: Dosunmu (26 mpg) went for 3 seconds, Alvarado for 2
    t, why = av.price_tier(row(mpg_now=24.0, mpg_last=24.0, cap_hit=8_000_000))
    assert t == av.TIER_SEVERAL and "not firsts" in why[-1]
    assert av.price_tier(row(mpg_now=25.0, mpg_last=32.0))[0] == av.TIER_SEVERAL
    assert av.price_tier(row(mpg_now=10.0, mpg_last=32.0))[0] == av.TIER_SECONDS


def test_big_contract_or_high_pie_is_real_asset_cheap_starter_is_a_first():
    assert av.price_tier(row(cap_hit=20_000_000))[0] == av.TIER_ASSET
    assert av.price_tier(row(pie_last=13.0))[0] == av.TIER_ASSET
    assert av.price_tier(row(mpg_now=30.0, mpg_last=30.0))[0] == av.TIER_FIRST
    # young starter on a rookie deal: a core piece, not a protected first
    assert av.price_tier(row(age=21, mpg_now=31.0, mpg_last=20.0))[0] == av.TIER_ASSET


def test_tiers_sort_in_price_order():
    tiers = [av.TIER_MINIMUM, av.TIER_SECONDS, av.TIER_SEVERAL, av.TIER_FIRST, av.TIER_ASSET]
    assert tiers == sorted(tiers)
    assert av.TIER_ASSET not in av.REALISTIC_TIERS


# --- availability (2025-26 deadline evidence) ---------------------------------------------------

def test_contender_core_is_untouchable():
    r = row(posture="buyer", team_minutes_rank=2)
    assert av.availability_status(r, av.RULES, 2026) == av.UNTOUCHABLE
    assert av.availability_status(row(posture="middle", team_minutes_rank=2),
                                  av.RULES, 2026) == av.AVAILABLE
    assert av.availability_status(row(posture="buyer", team_minutes_rank=4),
                                  av.RULES, 2026) == av.AVAILABLE


def test_recent_high_pick_unlikely_unless_seller():
    pick = dict(draft_year=2024, draft_number=6, team_minutes_rank=8)
    assert av.availability_status(row(posture="middle", **pick), av.RULES, 2026) == av.UNLIKELY
    assert av.availability_status(row(posture="seller", **pick), av.RULES, 2026) == \
        av.AVAILABLE
    old = dict(draft_year=2022, draft_number=6, team_minutes_rank=8)   # 5 drafts ago
    assert av.availability_status(row(posture="middle", **old), av.RULES, 2026) == \
        av.AVAILABLE
    late = dict(draft_year=2025, draft_number=11, team_minutes_rank=8)
    assert av.availability_status(row(posture="buyer", **late), av.RULES, 2026) == \
        av.AVAILABLE


def test_move_likelihood_shrinks_small_groups():
    moves = pd.DataFrame({
        "team_posture": ["seller"] * 4 + ["contender"] * 16,
        "age_band": ["32+"] * 4 + ["24-27"] * 16,
        "traded": [True, True, True, False] + [False] * 15 + [True]})
    rates = av.move_rates(moves, prior=20)
    overall = 4 / 20
    assert rates["overall"] == pytest.approx(overall)
    assert rates[("seller", "32+")] == pytest.approx((3 + 20 * overall) / 24)
    assert av.move_likelihood("buyer", 25, rates) == pytest.approx((1 + 20 * overall) / 36)
    assert av.move_likelihood("middle", 30, rates) == pytest.approx(overall)   # no data
    assert pd.isna(av.move_likelihood("seller", 33, {}))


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
    # step c8: a package that becomes legal before the deadline counts, with its date
    r = av.okc_route(row(cap_hit=10_000_000), budget(outgoing=out), CY, AS_OF)
    assert r["route"] == av.ROUTE_MATCH
    assert r["send_out"] == "Kenrich Williams + Nikola Topic (from Dec 15)"
    assert r["available_from"] == "2026-12-15" and r["now_option"] == ""
    r = av.okc_route(row(cap_hit=10_000_000), budget(outgoing=out), CY, date(2026, 12, 16))
    assert r["route"] == av.ROUTE_MATCH and r["send_out"] == "Kenrich Williams + Nikola Topic"
    # after the deadline nothing counts
    late = (("Kenrich Williams", 5_000_000, date(2027, 3, 1)), ("Nikola Topic", 5_429_760, None))
    r = av.okc_route(row(cap_hit=10_000_000), budget(outgoing=late), CY, AS_OF)
    assert r["route"] == av.ROUTE_NONE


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
    names = {n for n, _, _ in b.outgoing}
    if (av.MANUAL_DIR / "okc_keep_tiers.csv").exists():      # step c8
        assert {"Kenrich Williams", "Nikola Topic", "Thomas Sorber", "Nique Clifford"} <= names
        assert not names & {"Shai Gilgeous-Alexander", "Chet Holmgren", "Jared McCain",
                            "Cason Wallace"}
        assert b.tiers["Thomas Sorber"] == av.KEEP_PREFER
        assert b.no_aggregate["Nique Clifford"] == date(2027, 1, 8)
    else:
        assert names == {"Kenrich Williams", "Nikola Topic", "Thomas Sorber"}
    out = av.build("oklahoma-city-thunder", "2026-27", salaries, team_cap, current, last,
                   standings, b, AS_OF)
    assert not (out["team_slug"] == "oklahoma-city-thunder").any()
    assert out["player_name"].is_unique or out.duplicated(["player_name", "team_slug"]).sum() == 0
    real = out[out["realistic"]]
    assert len(real) > 0
    assert (real["route"] != av.ROUTE_NONE).all() and real["tradable_now"].all()
    # nobody realistic pushes OKC over the second apron
    assert not real["route_note"].str.contains("won't fit").any()


# --- packages and keep tiers (step c8) ---------------------------------------------------------

def keep_budget(outgoing, tiers=None, no_agg=None, minutes=None, tpes=()):
    return av.Budget("okc", OKC_NOW, tpes, outgoing, CY.second_apron, 0,
                     tiers or {}, no_agg or {}, minutes or {})


def test_package_avoids_prefer_to_keep_players_when_possible():
    out = (("Caruso", 19_550_160, None), ("Topic", 5_429_760, None),
           ("Clifford", 3_263_400, None))
    tiers = {"Caruso": av.KEEP_PREFER, "Topic": av.KEEP_AVAILABLE,
             "Clifford": av.KEEP_AVAILABLE}
    r = av.okc_route(row(cap_hit=8_000_000), keep_budget(out, tiers), CY, AS_OF)
    assert r["send_out"] == "Topic + Clifford" and r["uses_keep"] == ""
    assert r["n_packages"] >= 2 and "Caruso" in r["other_packages"]


def test_keep_player_with_fewest_minutes_goes_first():
    out = (("Caruso", 9_000_000, None), ("Sorber", 9_000_000, None))
    tiers = {"Caruso": av.KEEP_PREFER, "Sorber": av.KEEP_PREFER}
    r = av.okc_route(row(cap_hit=8_000_000),
                     keep_budget(out, tiers, minutes={"Caruso": 21.0, "Sorber": 0.0}),
                     CY, AS_OF)
    assert r["send_out"] == "Sorber" and r["uses_keep"] == "Sorber"


def test_recently_acquired_player_cannot_be_aggregated_until_date():
    out = (("Topic", 5_429_760, None), ("Clifford", 3_263_400, None))
    b = keep_budget(out, no_agg={"Clifford": date(2027, 1, 8)})
    r = av.okc_route(row(cap_hit=8_000_000), b, CY, AS_OF)
    assert r["send_out"] == "Topic + Clifford (from Jan 8)"
    r = av.okc_route(row(cap_hit=3_000_000), b, CY, AS_OF)     # one-for-one is fine now
    assert r["available_from"] == ""


def test_waiting_package_shows_what_is_possible_now():
    out = (("Kenrich", 5_000_000, date(2026, 12, 15)), ("Topic", 5_429_760, None),
           ("Sorber", 4_887_720, None))
    tiers = {"Sorber": av.KEEP_PREFER}
    r = av.okc_route(row(cap_hit=9_000_000), keep_budget(out, tiers), CY, AS_OF)
    assert r["send_out"] == "Kenrich + Topic (from Dec 15)"
    assert r["now_option"] == ("possible now: send Topic + Sorber "
                               "(needs prefer-to-keep: Sorber)")


def test_load_budget_reads_keep_tiers(tmp_path):
    (tmp_path / "okc_keep_tiers.csv").write_text(
        "player_name,tier,no_aggregate_until,note\n"
        "Star,untouchable,,\nVet,prefer_keep,,\nKid,available,2027-01-08,\n"
        "Pill,available,,\n", encoding="utf-8")
    sal = pd.DataFrame({
        "team_slug": ["okc"] * 4, "section": ["active"] * 4, "season": ["2026-27"] * 4,
        "player_name": ["Star", "Vet", "Kid", "Pill"], "cap_hit": [40e6, 9e6, 3e6, 7e6],
        "nba_player_id": [1, 2, 3, 4],
        "trade_restriction": [None, "Can't trade until Dec 15, 2026", None,
                              "Poison pill until Jul 1, 2027"]})
    tc = pd.DataFrame({"team_slug": ["okc"], "cap_allocations": [219e6],
                       "tax_salaries": [217e6], "apron_salaries": [218e6],
                       "standard_players": [15], "two_way_players": [3]})
    cur = pd.DataFrame({"player_id": [2, 3], "mpg": [20.0, 8.0]})
    b = av.load_budget("okc", sal, tc, CY, "okc", manual_dir=tmp_path, current=cur)
    assert [n for n, _, _ in b.outgoing] == ["Vet", "Kid"]        # no untouchable, no pill
    assert b.outgoing[0][2] == date(2026, 12, 15)
    assert b.tiers == {"Vet": av.KEEP_PREFER, "Kid": av.KEEP_AVAILABLE}
    assert b.no_aggregate == {"Kid": date(2027, 1, 8)} and b.minutes["Vet"] == 20.0
    (tmp_path / "okc_keep_tiers.csv").write_text(
        "player_name,tier,no_aggregate_until,note\nVet,maybe,,\n", encoding="utf-8")
    with pytest.raises(ValueError, match="maybe"):
        av.load_budget("okc", sal, tc, CY, "okc", manual_dir=tmp_path)


def test_this_seasons_rookies_are_unlikely_even_on_sellers():
    base = {"posture": "seller", "team_minutes_rank": 9, "draft_year": 2026, "draft_number": 45}
    r = pd.Series(base)
    assert av.availability_status(r, av.RULES, 2026) == av.ROOKIE
    assert av.availability_status(pd.Series({**base, "draft_year": 2025}), av.RULES, 2026) \
        == av.AVAILABLE
    assert av.availability_status(r, {**av.RULES, "rookies_unlikely": False}, 2026) \
        == av.AVAILABLE
