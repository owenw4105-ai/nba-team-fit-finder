"""h7f: team posture from standings + payroll + hand overrides (src/postures.py), and the
keep-tier rules that use it (src/league_budgets.auto_tier). Synthetic data, no network."""
import re

import pandas as pd
import pytest

from src import league_budgets as lb
from src import postures as ps
from src.availability import KEEP_AVAILABLE, KEEP_PREFER, KEEP_UNTOUCHABLE
from src.cap_config import cap_year
from src.cap_rules import OVER_CAP, OVER_TAX

CY = cap_year("2026-27")


def standings():
    # 12 East teams: wins 20 down to 9 against 22 games; the 10th seed is 11-11
    rows = [{"team_slug": f"t{i}", "conference": "East", "wins": 20 - i, "losses": 2 + i,
             "win_pct": (20 - i) / 22, "diff": 6.0 - i} for i in range(12)]
    return pd.DataFrame(rows)


def test_games_behind_the_play_in_line():
    b = ps.games_behind_line(standings())
    assert b["t9"] == 0 and b["t11"] == 2 and b["t0"] == -9


def test_auto_posture_rules():
    assert ps.auto_posture(-5, 0.0, OVER_CAP)[0] == "buyer"          # clear of the line
    assert ps.auto_posture(-1, 5.5, OVER_CAP)[0] == "buyer"          # big differential
    assert ps.auto_posture(2, -5.5, OVER_CAP)[0] == "seller"
    # Toronto, Dec 2026: on the line and paying the tax
    assert ps.auto_posture(0, 0.9, OVER_TAX)[0] == "middle"
    p, why = ps.auto_posture(3, -8, OVER_TAX)                         # bad but paying tax
    assert p == "middle" and "paying the tax" in why
    assert ps.auto_posture(1.5, -6.6, OVER_CAP)[0] == "middle"       # not far enough back
    assert ps.auto_posture(float("nan"), 0, OVER_CAP)[0] == "middle"


def team_cap(slugs, tax=False):
    apron = CY.first_apron - 10_000_000
    tax_sal = CY.tax_line + 1 if tax else CY.salary_cap + 1
    return pd.DataFrame({"team_slug": slugs, "cap_allocations": CY.salary_cap + 1,
                         "tax_salaries": tax_sal, "apron_salaries": min(apron, tax_sal)})


def test_manual_file_beats_the_rules(tmp_path):
    st = standings()
    manual = pd.DataFrame({"team_slug": ["t11", "t0"], "posture": ["Contender", "seller"],
                           "note": ["star coming back", ""]})
    p = ps.league_postures(st, team_cap(st["team_slug"]), CY, manual).set_index("team_slug")
    assert p.at["t11", "posture"] == "buyer" and p.at["t11", "posture_source"] == "manual"
    assert p.at["t11", "posture_reason"] == "star coming back"
    assert p.at["t0", "posture"] == "seller" and p.at["t0", "posture_reason"] == "set by hand"
    assert p.at["t5", "posture_source"] == "auto"
    bad = tmp_path / "team_posture.csv"
    bad.write_text("team_slug,posture,note\nt1,tanking,\n")
    with pytest.raises(ValueError):
        ps.read_manual(bad)
    assert ps.read_manual(tmp_path / "missing.csv").empty


def test_every_hand_set_posture_is_dated_and_sourced():
    """h7z3 (Owen, 2026-12-15): each override in data/manual/team_posture.csv names a real
    team, a valid posture and a note with the date it was set; the freeze archive lists them."""
    m = ps.read_manual()
    assert len(m), "the override file should exist"
    real = set(pd.read_csv(ps.PROJECT_ROOT / "data" / "processed" / "budgets_2026-27.csv")
               ["team_slug"])
    assert set(m["team_slug"]) <= real and m["team_slug"].is_unique
    for note in m["note"]:
        assert re.search(r"\b20\d\d-\d\d-\d\d\b", note), note


def tier(**kw):
    base = {"cap_hit": 5_000_000, "minutes_rank": 9, "mpg_now": 12.0, "age": 27,
            "posture": "middle", "trade_restriction": ""}
    base.update(kw)
    return lb.auto_tier(pd.Series(base), CY, 2026)


def test_sellers_core_players_by_age():
    big = 0.25 * CY.salary_cap
    t, why = tier(cap_hit=big, age=33, posture="seller")
    assert t == KEEP_AVAILABLE and "33 on a seller" in why          # Anthony Davis
    assert tier(cap_hit=big, age=28, posture="seller")[0] == KEEP_PREFER   # Trae Young
    assert tier(minutes_rank=1, age=20, posture="seller")[0] == KEEP_UNTOUCHABLE
    assert tier(cap_hit=big, age=33, posture="middle")[0] == KEEP_UNTOUCHABLE
    assert tier(cap_hit=big, age=33, posture="seller",
                trade_restriction="Poison pill until Jul 1, 2027")[0] == KEEP_UNTOUCHABLE


def test_contender_rotation_players_go_only_in_bigger_deals():
    t, why = tier(posture="buyer", minutes_rank=7)
    assert t == KEEP_PREFER and "contender" in why
    assert tier(posture="buyer", minutes_rank=11, mpg_now=19.0)[0] == KEEP_PREFER
    assert tier(posture="buyer", minutes_rank=11, mpg_now=9.0)[0] == KEEP_AVAILABLE
    assert tier(posture="middle", minutes_rank=7)[0] == KEEP_AVAILABLE


def test_standings_view_uses_the_budgets_posture(tmp_path):
    from src import trade_finder as tf
    st = pd.DataFrame({"team_id": [1, 2], "team_slug": ["toronto-raptors", "utah-jazz"],
                       "conference": ["East", "West"], "conference_rank": [10, 14],
                       "wins": [8, 5], "losses": [13, 18], "win_pct": [8 / 21, 5 / 23]})
    st.to_csv(tmp_path / "standings_2026-27.csv", index=False)
    pd.DataFrame({"team_slug": ["toronto-raptors"], "posture": ["middle"]}).to_csv(
        tmp_path / "budgets_2026-27.csv", index=False)
    s = tf.standings(folder=tmp_path).set_index("team_slug")
    assert s.at["toronto-raptors", "posture"] == "middle"     # not "seller" by win %
    assert s.at["utah-jazz", "posture"] == "seller"           # no row: win % as before
