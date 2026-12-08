"""h7e: what a trade package costs the buyer in role coverage (src/package_fit.py) and how the
package builder uses it (src/availability.okc_route). Synthetic data, no network."""
import dataclasses
from datetime import date

import numpy as np
import pandas as pd

from src import availability as av
from src import coverage as cv
from src import package_fit as pf
from src.cap_config import cap_year
from src.cap_rules import TeamCap

CY = cap_year("2026-27")
AS_OF = date(2026, 12, 6)
FAM = pf.FAMILY_ORDER


def vec(**kw) -> np.ndarray:
    return np.array([float(kw.get(f, 0.0)) for f in FAM])


# league cuts per family: (need cut, moderate cut, adequate). Houston-like: rim protection
# need below 10, finishing need at or below 30 (adequate 36), moderate up to 45.
CUTS = {f: (10.0, 20.0, 24.0) for f in FAM}
CUTS["finishing"] = (30.0, 45.0, 36.0)
CUTS["size"] = (35.0, 45.0, 48.0)


def view(before, players, notes=None):
    return pf.CoverageView(before, tuple(CUTS[f] for f in FAM), players, notes or {}, None)


HOU_BEFORE = vec(creation=100, shooting=110, finishing=40, point_of_attack=70,
                 perimeter_d=120, rim_protection=0, size=110)
HOU_PLAYERS = {
    "Big Backup": vec(finishing=13, size=13),          # Adams-like: finisher, no rim D
    "Rim Backup": vec(rim_protection=13, size=13),     # Capela-like
    "Wing Filler": vec(shooting=12),                   # covers nothing thin
}


def test_tier_for_matches_assign_tiers():
    cov = pd.DataFrame({"team_slug": list("abcdefghij"), "horizon": "now",
                        "family": "rim_protection", "coverage": [0, 5, 10, 15, 20, 25, 30,
                                                                 35, 40, 45],
                        "adequate_mpg": 24.0, "thin_share": 0.0})
    tiers = cv.assign_tiers(cov).set_index("team_slug")["tier"]
    cuts = cv.tier_cuts(cov)["rim_protection"]
    for slug, c in zip(cov["team_slug"], cov["coverage"]):
        assert cv.tier_for(c, cuts) == tiers[slug]


def test_hurt_flags_a_family_that_drops_a_tier():
    v = view(HOU_BEFORE, HOU_PLAYERS)
    # losing the finisher: finishing 40 -> 27, moderate -> need
    assert pf.hurt(v, ("Big Backup",), np.zeros(len(FAM))) == ["finishing"]
    # unless the newcomer finishes too
    assert pf.hurt(v, ("Big Backup",), vec(finishing=15)) == []
    # nothing thin about the filler; no package, nothing lost
    assert pf.hurt(v, ("Wing Filler",), np.zeros(len(FAM))) == []
    assert pf.hurt(v, (), np.zeros(len(FAM))) == []


def test_hurt_counts_matches_hurt():
    v = view(HOU_BEFORE, HOU_PLAYERS)
    packs = [("Big Backup",), ("Wing Filler",), ("Big Backup", "Rim Backup"), ()]
    gain = vec(rim_protection=19)
    assert pf.hurt_counts(v, packs, gain) == [pf.hurt(v, p, gain) for p in packs]


def test_loses_text_names_families_and_standouts():
    v = view(HOU_BEFORE, HOU_PLAYERS, {"Big Backup": "offensive rebounding 100"})
    txt = pf.loses_text(v, ("Big Backup", "Wing Filler"))
    assert txt == ("Big Backup (finishing, size; offensive rebounding 100); "
                   "Wing Filler (shooting)")
    assert pf.loses_text(v, ("Nobody",)) == ""


def test_change_text_lists_families_that_move():
    v = view(HOU_BEFORE, HOU_PLAYERS)
    txt = pf.change_text(v, ("Big Backup",), vec(rim_protection=19, finishing=15, size=19))
    assert "Rim protection 0 -> 19 mpg (need -> moderate)" in txt
    assert "Size" in txt and "Finishing" not in txt      # finishing moves only 2


def test_standout_only_above_the_floor():
    assert pf.standout(pd.Series({"off_rebounding": 100.0})) == "offensive rebounding 100"
    assert pf.standout(pd.Series({"off_rebounding": 70.0})) == ""
    assert pf.standout(None) == ""


def test_player_vector_uses_credit():
    row = pd.Series({f: np.nan for f in FAM} | {"rim_protection": 91.0, "finishing": 55.0})
    v = pf.player_vector(row, 20.0)
    assert v[FAM.index("rim_protection")] == 20.0
    assert v[FAM.index("finishing")] == 10.0          # 55 -> half credit
    assert v[FAM.index("shooting")] == 0.0


# --- the package builder ----------------------------------------------------------------------

HOU = TeamCap("hou", 160_000_000, 170_000_000, 170_000_000, standard_roster=14)


def route_row(cap_hit):
    return pd.Series({"status": "salary", "cap_hit": cap_hit, "nba_player_id": None,
                      "mpg_now": 18.0, "mpg_last": 18.0})


def hou_budget(cov_view=None):
    out = (("Big Backup", 13_000_000, None), ("Wing Filler", 13_000_000, None))
    minutes = {"Big Backup": 13.7, "Wing Filler": 13.7}
    b = av.Budget("hou", HOU, (), out, CY.second_apron, 0, {}, {}, minutes)
    return dataclasses.replace(b, coverage=cov_view)


def test_without_coverage_the_order_is_unchanged():
    r = av.okc_route(route_row(15_000_000), hou_budget(), CY, AS_OF)
    assert r["send_out"] == "Big Backup"          # first listed, otherwise equal
    assert r["loses"] == r["leaves_thin"] == ""


def test_package_that_opens_a_thin_spot_ranks_lower():
    v = view(HOU_BEFORE, HOU_PLAYERS)
    r = av.okc_route(route_row(15_000_000), hou_budget(v), CY, AS_OF)
    assert r["send_out"] == "Wing Filler"         # sending the finisher would leave finishing
    assert r["leaves_thin"] == ""                 # a need; the wing costs nothing thin
    assert r["loses"] == "Wing Filler (shooting)"
    assert "Big Backup" in r["other_packages"]    # still listed: never dropped


def test_forced_package_is_flagged_not_hidden():
    players = dict(HOU_PLAYERS, **{"Wing Filler": vec(finishing=13)})
    v = view(HOU_BEFORE, players)
    r = av.okc_route(route_row(15_000_000), hou_budget(v), CY, AS_OF)
    assert r["route"] == av.ROUTE_MATCH
    assert r["leaves_thin"] == "Finishing"


def test_trade_exception_route_loses_nobody():
    b = dataclasses.replace(hou_budget(view(HOU_BEFORE, HOU_PLAYERS)),
                            exceptions=(av.TradeException(10_000_000, date(2026, 7, 1), "TPE"),))
    r = av.okc_route(route_row(9_000_000), b, CY, AS_OF)
    assert r["route"] == av.ROUTE_TPE
    assert r["loses"] == "" and r["leaves_thin"] == ""


def test_build_view_uses_real_minutes_not_trimmed_ones():
    """Capela-like backup: the 240-minute trim leaves him at 0 in the needs step, but he
    plays 13 mpg, and trading him costs those minutes."""
    cov = pd.DataFrame([{"team_slug": "hou", "horizon": "now", "family": f,
                         "coverage": float(HOU_BEFORE[i]), "adequate_mpg": 24.0}
                        for i, f in enumerate(FAM)])
    rs = pd.DataFrame({"player_id": [1], "player_name": ["Rim Backup"], "pos_group": ["big"],
                       "rim_protection": [87.0], "off_rebounding": [99.0],
                       "off_evidence": ["Established"], "def_evidence": ["Established"]})
    table = pd.DataFrame({"player_name": ["Rim Backup"], "nba_player_id": [1],
                          "mpg_now": [13.2], "status": ["available"]})
    v = pf.build_view("hou", cov, table, rs)
    assert v.players["Rim Backup"][FAM.index("rim_protection")] == 13.2
    assert v.players["Rim Backup"][FAM.index("size")] == 13.2
    assert v.notes["Rim Backup"] == "offensive rebounding 99"
    assert pf.build_view("nobody", cov, table, rs) is None


# --- full rosters (h7e2) ----------------------------------------------------------------------

FULL = TeamCap("hou", 160_000_000, 170_000_000, 170_000_000, standard_roster=15)
TPE = av.TradeException(10_000_000, date(2026, 7, 1), "TPE")


def full_budget(outgoing, minutes, status=None, tiers=None, no_waive=frozenset(),
                tpes=(TPE,), cov_view=None):
    b = av.Budget("hou", FULL, tpes, outgoing, CY.second_apron, 0, tiers or {}, {}, minutes)
    return dataclasses.replace(b, contract_status=status or {}, no_waive=no_waive,
                               coverage=cov_view)


def test_waiver_is_the_cheapest_end_of_bench_player():
    out = (("Vet Min", 2_400_000, None), ("Non Guar", 2_400_000, None),
           ("Rotation Min", 2_400_000, None), ("Big Deal", 13_000_000, None),
           ("Rookie First", 2_500_000, None), ("Keeper", 2_000_000, None))
    b = full_budget(out, {"Vet Min": 3.0, "Non Guar": 6.0, "Rotation Min": 18.0,
                          "Big Deal": 2.0, "Rookie First": 1.0, "Keeper": 1.0},
                    status={"Non Guar": "non_guaranteed"}, tiers={"Keeper": av.KEEP_PREFER},
                    no_waive=frozenset({"Rookie First"}))
    assert av.waivers(b, (), 1) == ("Non Guar",)            # free to cut goes first
    assert av.waivers(b, ("Non Guar",), 1) == ("Vet Min",)  # then a minimum deal
    # never a rotation player, a big guaranteed deal, a rookie first-rounder or a keeper
    assert av.waivers(b, ("Non Guar", "Vet Min"), 1) == ()
    assert av.waivers(b, (), 0) == ()


def test_trade_exception_deal_names_the_waiver_and_dead_money():
    out = (("Vet Min", 2_400_000, None), ("Filler", 9_000_000, None))
    b = full_budget(out, {"Vet Min": 3.0, "Filler": 20.0})
    r = av.okc_route(route_row(9_000_000), b, CY, AS_OF)
    assert r["route"] == av.ROUTE_TPE and r["waive"] == "Vet Min"
    assert r["roster_note"] == "roster full: waive Vet Min"
    assert r["waive_note"] == "his $2.4M stays on the books"


def test_non_guaranteed_waiver_has_no_dead_money_note():
    out = (("Camp Guy", 0, None),)
    b = full_budget(out, {"Camp Guy": 0.0}, status={"Camp Guy": "non_guaranteed"})
    r = av.okc_route(route_row(9_000_000), b, CY, AS_OF)
    assert r["waive"] == "Camp Guy" and r["waive_note"] == ""


def test_full_roster_with_nobody_to_waive_prefers_sending_a_player():
    out = (("Rotation Guy", 9_000_000, None),)
    b = full_budget(out, {"Rotation Guy": 20.0})
    r = av.okc_route(route_row(9_000_000), b, CY, AS_OF)
    assert r["route"] == av.ROUTE_MATCH and r["send_out"] == "Rotation Guy"
    assert r["waive"] == ""
    # no package either: the trade-exception deal stays, flagged
    b = full_budget((("Rotation Guy", 9_000_000, date(2027, 3, 1)),), {"Rotation Guy": 20.0})
    r = av.okc_route(route_row(9_000_000), b, CY, AS_OF)
    assert r["route"] == av.ROUTE_TPE
    assert "no end-of-bench player" in r["roster_note"]


def test_waived_player_counts_in_the_package_check():
    players = dict(HOU_PLAYERS, **{"Vet Min": vec(finishing=13)})
    v = view(HOU_BEFORE, players)
    out = (("Vet Min", 2_400_000, None),)
    b = full_budget(out, {"Vet Min": 9.0}, cov_view=v)
    r = av.okc_route(route_row(9_000_000), b, CY, AS_OF)
    assert r["waive"] == "Vet Min"
    assert r["loses"] == "Vet Min, waived (finishing)"
    assert r["leaves_thin"] == "Finishing"


# --- the other team's roster and package size (h7h) ---------------------------------------

APRON = TeamCap("hou", CY.first_apron + 1_000_000, CY.first_apron + 1_000_000,
                CY.first_apron + 1_000_000, standard_roster=14)   # 100% salary matching


def test_regular_packages_are_at_most_two_players():
    assert av.MAX_PACKAGE == 2
    out = (("A", 3_500_000, None), ("B", 3_500_000, None), ("C", 3_500_000, None))
    b = dataclasses.replace(full_budget(out, {"A": 5.0, "B": 5.0, "C": 5.0}, tpes=()),
                            cap=APRON)
    r = av.okc_route(route_row(9_500_000), b, CY, AS_OF)          # needs all three
    assert r["route"] == av.ROUTE_NONE
    r = av.okc_route(route_row(9_500_000), b, CY, AS_OF, max_package=3)   # star deals
    assert r["route"] == av.ROUTE_MATCH and r["send_out"].count("+") == 2


def test_other_team_needs_room_for_the_extra_player():
    out = (("Keeper", 9_000_000, None), ("Small A", 4_500_000, None),
           ("Small B", 4_500_000, None), ("Mid", 9_000_000, None))
    mins = {"Keeper": 20.0, "Small A": 5.0, "Small B": 5.0, "Mid": 25.0}
    row = route_row(9_000_000)
    row["team_slug"] = "uta"
    base = dataclasses.replace(
        full_budget(out[:3], mins, tpes=(), tiers={"Keeper": av.KEEP_PREFER}), cap=APRON)
    r = av.okc_route(row, dataclasses.replace(base, other_rooms={"uta": (1, ())}), CY, AS_OF)
    assert r["send_out"] == "Small A + Small B" and r["other_note"] == ""
    r = av.okc_route(row, dataclasses.replace(base, other_rooms={"uta": (0, ("Camp Guy",))}),
                     CY, AS_OF)
    assert r["send_out"] == "Small A + Small B"
    assert r["other_note"] == "they'd waive Camp Guy to make room"
    r = av.okc_route(row, dataclasses.replace(base, other_rooms={"uta": (0, ())}), CY, AS_OF)
    assert "cut a rotation player" in r["other_note"]          # only option: flagged
    # with a 1-for-1 available, a 2-for-1 that Utah can't fit ranks below it
    more = dataclasses.replace(base, outgoing=out, other_rooms={"uta": (0, ())})
    r = av.okc_route(row, more, CY, AS_OF)
    assert r["send_out"] == "Mid" and r["other_note"] == ""


def test_roster_rooms_counts_open_spots_and_end_of_bench():
    tc = pd.DataFrame({"team_slug": ["uta", "sac"], "standard_players": [14, 15]})
    tiers = pd.DataFrame({"team_slug": ["uta", "sac", "sac", "sac"],
                          "player_name": ["X", "Vet Min", "Starter", "Rookie"],
                          "cap_hit": [2e6, 2.4e6, 20e6, 2.5e6], "mpg_now": [3.0, 4.0, 30.0, 2.0],
                          "tier": [av.KEEP_AVAILABLE] * 4})
    rooms = av.roster_rooms(tc, tiers, {}, {"sac": frozenset({"Rookie"})})
    assert rooms["uta"] == (1, ("X",))
    assert rooms["sac"] == (0, ("Vet Min",))
