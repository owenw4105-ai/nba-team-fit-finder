"""h7z4: the two-month no-aggregation rule for players acquired by trade (CBA Art. VII,
Sec. 6(j)(4)(i)). Synthetic cases plus checks on the committed files. No network."""
from datetime import date, timedelta

import pandas as pd
import pytest

from src import availability as av
from src import league_budgets as lb
from src import qa
from src.cap_config import cap_year
from src.cap_rules import (TeamCap, add_months, aggregation_relied_on, check_trade,
                           no_aggregate_until)
from src.data_ingestion import PROCESSED_DIR, PROJECT_ROOT

CY = cap_year("2026-27")
DEADLINE = CY.trade_deadline
AS_OF = date(2026, 12, 15)
RECENT = PROJECT_ROOT / "data" / "manual" / "recent_trades.csv"


# --- the date rule ---------------------------------------------------------------------------

def test_deadline_is_explicit_and_the_same_everywhere():
    assert DEADLINE == date(2027, 2, 11) == av.TRADE_DEADLINE == qa.DEADLINE


@pytest.mark.parametrize("acquired, expected", [
    (date(2026, 11, 20), date(2027, 1, 20)),   # the CBA's own example (Nov 20 -> Jan 20)
    (date(2026, 11, 8), date(2027, 1, 8)),     # Clifford: matches OKC's hand-set date
    (date(2026, 12, 3), date(2027, 2, 3)),     # Murray, Green
    (date(2026, 12, 9), date(2027, 2, 9)),     # two months still comes first
    (date(2026, 12, 10), date(2027, 2, 10)),   # both give Feb 10
    (date(2026, 12, 11), date(2027, 2, 10)),   # Porter, Mann: Dec 16 proviso (day before)
    (date(2026, 12, 16), date(2027, 2, 10)),   # last day the proviso applies
    (date(2026, 12, 17), date(2027, 2, 17)),   # first day it doesn't: after the deadline
    (date(2026, 12, 31), date(2027, 2, 28)),   # month-end clamp
    (date(2027, 1, 5), date(2027, 3, 5)),      # January belongs to the 2026-27 cap year
])
def test_no_aggregate_until_boundaries(acquired, expected):
    assert no_aggregate_until(acquired, "matching", DEADLINE) == expected
    assert no_aggregate_until(acquired, "exception", DEADLINE) == expected


def test_dec_16_proviso_follows_the_deadline_passed_in():
    """Not a hard-coded Feb 10: an earlier deadline moves the date with it."""
    assert no_aggregate_until(date(2026, 12, 11), "matching", date(2027, 2, 5)) == \
        date(2027, 2, 4)
    assert no_aggregate_until(date(2026, 12, 17), "matching", date(2027, 2, 5)) == \
        date(2027, 2, 17)


def test_cap_room_has_no_restriction_and_bad_via_raises():
    assert no_aggregate_until(date(2026, 12, 11), "cap_room", DEADLINE) is None
    with pytest.raises(ValueError):
        no_aggregate_until(date(2026, 12, 11), "room", DEADLINE)


def test_add_months_clamps():
    assert add_months(date(2026, 12, 31), 2) == date(2027, 2, 28)
    assert add_months(date(2027, 12, 31), 2) == date(2028, 2, 29)
    assert add_months(date(2026, 10, 31), 2) == date(2026, 12, 31)


def test_qa_recomputes_the_same_dates_independently():
    d = date(2026, 7, 1)
    while d <= DEADLINE:
        for via in ("matching", "exception"):
            assert qa.qa_no_aggregate_until(d, via, "yes") == \
                no_aggregate_until(d, via, DEADLINE), d
        assert qa.qa_no_aggregate_until(d, "cap_room", "yes") is None
        # unverified cap room is treated as restricted
        assert qa.qa_no_aggregate_until(d, "cap_room", "no") == \
            no_aggregate_until(d, lb.effective_via("cap_room", "no"), DEADLINE)
        d += timedelta(days=1)


# --- aggregation means combining salaries, not sending two players ---------------------------

OVER = TeamCap("t", 190_000_000, 190_000_000, 190_000_000, standard_roster=14)


def test_single_player_is_never_aggregation():
    assert not aggregation_relied_on(OVER, [10_000_000], [10_000_000], [10_000_000], CY)


def test_restricted_salary_needed_for_matching_is_aggregation():
    # 6M + 6M out for 14M in: the 14M needs both salaries
    assert aggregation_relied_on(OVER, [6_000_000, 6_000_000], [6_000_000], [14_000_000], CY)


def test_restricted_player_can_ride_along_when_matching_works_without_him():
    # 12M + 2M out for 11M in: 12M alone matches 11M, so the 2M isn't relied on
    assert check_trade(OVER, [12_000_000], [11_000_000], CY).legal
    assert not aggregation_relied_on(OVER, [12_000_000, 2_000_000], [2_000_000],
                                     [11_000_000], CY)


def test_team_under_the_cap_after_the_trade_uses_no_exception():
    under = TeamCap("u", 140_000_000, 140_000_000, 140_000_000, standard_roster=13)
    assert not aggregation_relied_on(under, [6_000_000, 6_000_000], [6_000_000],
                                     [20_000_000], CY)


# --- the package builder ---------------------------------------------------------------------

def row(**kw):
    base = {"status": "salary", "cap_hit": 3_000_000, "age": 25, "games_now": 15,
            "mpg_now": 20.0, "mpg_last": 20.0, "pie_last": 9.0, "posture": "middle",
            "team_record": "10-10", "team_slug": "seller"}
    base.update(kw)
    return pd.Series(base)


def budget(outgoing, no_agg):
    return av.Budget("buyer", OVER, (), outgoing, CY.second_apron, 0, {}, no_agg, {})


def test_package_needing_the_restricted_salary_waits_for_his_date():
    out = (("Held", 6_000_000, None), ("Other", 6_000_000, None))
    r = av.okc_route(row(cap_hit=14_000_000), budget(out, {"Held": date(2027, 2, 10)}),
                     CY, AS_OF)
    assert r["send_out"] == "Held + Other (from Feb 10)"
    assert r["available_from"] == "2027-02-10"


def test_restricted_after_the_deadline_means_no_package():
    out = (("Held", 6_000_000, None), ("Other", 6_000_000, None))
    r = av.okc_route(row(cap_hit=14_000_000), budget(out, {"Held": date(2027, 2, 17)}),
                     CY, AS_OF)
    assert r["route"] == av.ROUTE_NONE


def test_package_not_relying_on_the_restricted_salary_is_legal_now():
    out = (("Big", 12_000_000, None), ("Held", 2_000_000, None))
    b = budget(out, {"Held": date(2027, 2, 10)})
    r = av.okc_route(row(cap_hit=11_000_000), b, CY, AS_OF)
    assert r["send_out"] == "Big" and r["available_from"] == ""
    assert "Big + Held (from" not in r["other_packages"]        # the 2-player one is fine now


# --- the hand-kept file and keep tiers -------------------------------------------------------

def test_read_recent_trades_rejects_bad_rows(tmp_path):
    head = "player_name,team_slug,acquired,via,verified,note\n"
    p = tmp_path / "r.csv"
    p.write_text(head + "A,t,2026-12-11,room,yes,x 2026-12-15\n", encoding="utf-8")
    with pytest.raises(ValueError):
        lb.read_recent_trades(p)
    p.write_text(head + "A,t,2026-12-11,matching,maybe,x\n", encoding="utf-8")
    with pytest.raises(ValueError):
        lb.read_recent_trades(p)
    p.write_text(head + "A,t,2026-12-11,matching,yes,x\nA,t,2026-12-12,matching,yes,y\n",
                 encoding="utf-8")
    with pytest.raises(ValueError):
        lb.read_recent_trades(p)


def test_unverified_cap_room_is_restricted():
    rec = pd.DataFrame([{"player_name": "A", "team_slug": "t", "acquired": "2026-12-11",
                         "via": "cap_room", "verified": "no", "note": ""}])
    until, note = lb.recent_restrictions(rec, DEADLINE)[("t", "A")]
    assert until == "2027-02-10" and "unverified" in note
    rec.loc[0, "verified"] = "yes"
    assert lb.recent_restrictions(rec, DEADLINE)[("t", "A")][0] == ""


def test_traded_twice_latest_acquisition_wins():
    rec = pd.DataFrame([
        {"player_name": "A", "team_slug": "t", "acquired": "2026-11-01", "via": "matching",
         "verified": "yes", "note": ""},
        {"player_name": "A", "team_slug": "u", "acquired": "2026-12-20", "via": "matching",
         "verified": "yes", "note": ""}])
    r = lb.recent_restrictions(rec, DEADLINE)
    assert r[("u", "A")][0] == "2027-02-20" and r[("t", "A")][0] == "2027-01-01"


def test_keep_tiers_take_dates_from_the_file(tmp_path):
    roster = pd.DataFrame([{"team_slug": "t", "player_name": "A", "nba_player_id": 1,
                            "cap_hit": 5_000_000, "mpg_now": 10.0, "minutes_rank": 9,
                            "trade_restriction": "", "age": 27}])
    rec = pd.DataFrame([{"player_name": "A", "team_slug": "t", "acquired": "2026-12-03",
                         "via": "matching", "verified": "yes", "note": ""}])
    k = lb.keep_tiers(roster, CY, "2026-27", manual_dir=tmp_path, recent=rec)
    assert k.loc[0, "no_aggregate_until"] == "2027-02-03"


@pytest.mark.skipif(not RECENT.exists(), reason="needs data/manual/recent_trades.csv")
def test_recent_trades_file_is_valid_dated_and_on_current_rosters():
    m = lb.read_recent_trades()
    assert len(m)
    for note in m["note"]:
        assert pd.Series([note]).str.contains(r"\b20\d\d-\d\d-\d\d\b").all(), note
    sal = PROCESSED_DIR / "salaries_2026-27.csv"
    if sal.exists():
        s = pd.read_csv(sal)
        on = set(zip(s["team_slug"], s["player_name"]))
        latest = m.sort_values("acquired").drop_duplicates("player_name", keep="last")
        missing = [(t, n) for t, n in zip(latest["team_slug"], latest["player_name"])
                   if (t, n) not in on]
        assert not missing, missing


@pytest.mark.skipif(not RECENT.exists(), reason="needs data/manual/recent_trades.csv")
def test_okc_hand_set_dates_agree_with_the_central_rule():
    okc = pd.read_csv(PROJECT_ROOT / "data" / "manual" / "okc_keep_tiers.csv", dtype=str)
    okc = okc[okc["no_aggregate_until"].fillna("").str.strip() != ""]
    rr = lb.recent_restrictions(lb.read_recent_trades(), DEADLINE)
    for _, r in okc.iterrows():
        key = ("oklahoma-city-thunder", r["player_name"])
        assert key in rr, f"{r['player_name']} has a hand-set date but no recent_trades row"
        assert rr[key][0] == r["no_aggregate_until"][:10]


# --- QA --------------------------------------------------------------------------------------

def test_qa_package_date_parsing():
    assert qa.package_date("A + B (from Feb 10)", AS_OF) == date(2027, 2, 10)
    assert qa.package_date("A + B (from Dec 21)", AS_OF) == date(2026, 12, 21)
    assert qa.package_date("A + B", AS_OF) == AS_OF


def test_qa_flags_aggregation_only_when_the_salary_is_needed():
    sal = {"Held": 6_000_000, "Other": 6_000_000, "Big": 12_000_000}
    assert qa.aggregates_held(190_000_000, 190_000_000, ["Held", "Other"], {"Held"},
                              14_000_000, sal)
    assert not qa.aggregates_held(190_000_000, 190_000_000, ["Big", "Held"], {"Held"},
                                  11_000_000, sal)
    assert not qa.aggregates_held(190_000_000, 190_000_000, ["Held"], {"Held"},
                                  6_000_000, sal)
