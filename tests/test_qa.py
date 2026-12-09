"""h7l: the QA bug fixes (B1 other team's salary, B2 Stepien, L1 unverified rosters) and the
independent checks in src/qa.py. Synthetic data, plus one check on the built files."""
import dataclasses
from datetime import date

import pandas as pd
import pytest

from src import availability as av
from src import league_targets as lt
from src import pick_values as pvm
from src import qa
from src.cap_config import cap_year
from src.cap_rules import TeamCap
from src.data_ingestion import PROCESSED_DIR

CY = cap_year("2026-27")
AS_OF = date(2026, 12, 6)


# --- B1: the other team's salary rules ---------------------------------------------------------

def test_package_must_pass_salary_rules_for_the_other_team_too():
    """Atlanta sending Finney-Smith ($14.2M) for Nnaji ($7.5M): Denver, above the first
    apron, can't take back more than it sends. A smaller filler is chosen instead."""
    buyer = TeamCap("atl", CY.salary_cap + 1, CY.salary_cap + 1, CY.salary_cap + 1, 14)
    denver = TeamCap("den", CY.second_apron, CY.second_apron, CY.second_apron, 14)
    out = (("Finney-Smith", 14_200_000, None), ("Small Filler", 7_400_000, None))
    b = av.Budget("atl", buyer, (), out, CY.second_apron, 0, {}, {},
                  {"Finney-Smith": 5.0, "Small Filler": 10.0})
    row = pd.Series({"status": "salary", "cap_hit": 7_466_667, "team_slug": "den",
                     "player_name": "Nnaji", "nba_player_id": None, "mpg_now": 10.0,
                     "mpg_last": 10.0})
    before = av.okc_route(row, b, CY, AS_OF)
    assert before["send_out"] == "Finney-Smith"           # fewer minutes: old pick
    after = av.okc_route(row, dataclasses.replace(b, other_caps={"den": denver}), CY, AS_OF)
    assert after["send_out"] == "Small Filler"
    no_way = dataclasses.replace(b, outgoing=out[:1], other_caps={"den": denver})
    assert av.okc_route(row, no_way, CY, AS_OF)["route"] == av.ROUTE_NONE


def test_qa_matching_rules_from_the_rule_text():
    over = (qa.APRON1 + 5_000_000, qa.APRON1 + 5_000_000)
    assert not qa.matching_ok(*over, 7_466_667, 14_196_974, 1)[0]
    assert qa.matching_ok(*over, 14_196_974, 7_466_667, 1)[0]
    mid = (qa.CAP + 1, qa.TAX)
    assert qa.matching_ok(*mid, 10_000_000, 12_750_000, 1)[0]          # 125% + 250K
    assert not qa.matching_ok(*mid, 10_000_000, 19_200_000, 1)[0]      # past +9.1M
    under = (qa.CAP - 20_000_000, qa.CAP - 20_000_000)
    assert qa.matching_ok(*under, 0, 15_000_000, 0)[0]                 # cap room
    agg = (qa.APRON2 - 1_000_000, qa.APRON2 - 1_000_000)
    assert not qa.matching_ok(*agg, 10_000_000, 10_000_000 + 2_000_000, 2)[0]


# --- B2: Stepien --------------------------------------------------------------------------------

def picks(rows):
    return pd.DataFrame(rows, columns=["holder", "year", "round", "original", "method",
                                       "p_pick"]).assign(status="owned", value=1.0)


def test_stepien_checks_uncertain_firsts_too():
    # Clippers, Dec 2026: own 2027 and 2028 firsts owed; hold the 2027 OKC first (97.7%)
    lac = picks([("LAC", 2027, 1, "LAC", "owed", 0.0), ("LAC", 2027, 1, "OKC", "pool", 0.977),
                 ("LAC", 2028, 1, "LAC", "owed", 0.0), ("LAC", 2029, 1, "LAC", "owned", 1.0),
                 ("LAC", 2027, 2, "LAC", "owned", 1.0)])
    v = pvm.stepien(lac).set_index(["year", "round", "original"])
    assert v.loc[(2027, 1, "OKC"), "stepien"] == "blocked"     # 2027 and 2028 empty
    assert not v.loc[(2027, 1, "OKC"), "tradable"]
    assert v.loc[(2027, 2, "LAC"), "tradable"]                 # seconds always
    # Heat: own 2027 first probably goes to Charlotte (3%), 2028 conditional (97%)
    mia = picks([("MIA", 2027, 1, "MIA", "range", 0.031), ("MIA", 2028, 1, "MIA", "condition", 0.969),
                 ("MIA", 2029, 1, "MIA", "owned", 1.0), ("MIA", 2030, 1, "MIA", "owned", 1.0),
                 ("MIA", 2031, 1, "MIA", "owned", 1.0)])
    v = pvm.stepien(mia).set_index(["year", "original"])
    assert v.loc[(2028, "MIA"), "stepien"] == "verify"         # depends on protections
    assert not v.loc[(2028, "MIA"), "tradable"]
    assert v.loc[(2030, "MIA"), "stepien"] == "ok"
    assert qa.stepien_verdict(mia.assign(round=1), "MIA", 2028, 1) == "verify"


# --- L1: unverified roster counts ---------------------------------------------------------------

def test_deal_that_leaves_a_16_man_roster_is_unverified():
    caps = {"houston-rockets": TeamCap("hou", 0, 0, 0, 16),
            "utah-jazz": TeamCap("uta", 0, 0, 0, 15),
            "oklahoma-city-thunder": TeamCap("okc", 0, 0, 0, 15)}
    d = {"caps": caps}
    t = pd.DataFrame({"team_slug": ["houston-rockets", "houston-rockets", "utah-jazz"],
                      "player_name": ["A", "B", "C"],
                      "send_out": ["X", "X + Y", "X"], "route": ["salary matching"] * 3,
                      "returns": [None] * 3, "waive": [None] * 3,
                      "other_waive": [None, "Camp Guy", None]})
    out = lt.mark_unverified(t, "oklahoma-city-thunder", d)
    assert out["unverified"].iloc[0].startswith("Unverified roster count: HOU lists 16")
    assert out["unverified"].iloc[1].startswith("Unverified")    # 16 -1 +2 -1 = 16
    assert out["unverified"].iloc[2] == ""


# --- the built files -----------------------------------------------------------------------------

BUILT = all((PROCESSED_DIR / f"{n}_2026-27.csv").exists()
            for n in ("league_targets", "pick_values", "keep_tiers", "team_cap", "salaries"))


@pytest.mark.skipif(not BUILT, reason="league files not built")
def test_no_violations_in_packages_presented_as_passing():
    rep = qa.run(rotation=False)
    assert sum(rep.violations.values()) == 0, dict(rep.violations)
