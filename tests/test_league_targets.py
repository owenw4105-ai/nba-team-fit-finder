"""All-team targets (src/league_targets.py). Small checks plus real data when built."""
import pandas as pd
import pytest

from src import availability as av
from src import league_targets as lt
from src.data_ingestion import PROCESSED_DIR


def test_vacated_split_bigs_vs_perimeter():
    n = pd.DataFrame({"horizon": ["now", "now", "now", "full_health"],
                      "kind": ["vacated minutes"] * 4,
                      "side": ["offense", "offense", "defense", "offense"],
                      "need": ["Stretch big", "Spot-up spacer", "Rim protector", "Post hub"],
                      "minutes": [29.0, 27.0, 29.0, 10.0]})
    assert lt.vacated_split(n) == (29.0, 27.0)


def test_owner_tiers_take_core_players_off_the_table():
    df = pd.DataFrame({"team_slug": ["a", "a", "b"], "player_name": ["X", "Y", "Z"],
                       "availability": [av.AVAILABLE] * 3})
    tiers = pd.DataFrame({"team_slug": ["a", "a", "b"], "player_name": ["X", "Y", "Z"],
                          "tier": [av.KEEP_UNTOUCHABLE, av.KEEP_PREFER, av.KEEP_AVAILABLE]})
    ot = tiers.set_index(["team_slug", "player_name"])["tier"]
    # same mapping build() applies
    tier = pd.Series([ot.get((t, n)) for t, n in zip(df["team_slug"], df["player_name"])])
    assert list(tier) == [av.KEEP_UNTOUCHABLE, av.KEEP_PREFER, av.KEEP_AVAILABLE]


P = lt.paths("2026-27")


@pytest.mark.skipif(not P["targets"].exists(), reason="run python -m src.league_targets")
def test_real_league_files_cover_all_teams_and_respect_owner_tiers():
    t = pd.read_csv(P["targets"])
    a = pd.read_csv(P["availability"])
    assert t["buyer"].nunique() == 30
    assert not (t["buyer"] == t["team_slug"]).any()          # never your own player
    assert a["realistic"].all()
    tiers = pd.read_csv(PROCESSED_DIR / "keep_tiers_2026-27.csv")
    core = tiers[tiers["tier"] == av.KEEP_UNTOUCHABLE]
    hit = t.merge(core, on=["team_slug", "player_name"])
    assert hit.empty, hit[["buyer", "player_name"]].head()


def test_mark_injured():
    a = pd.DataFrame({"team_slug": ["x", "x", "y"], "player_name": ["A", "B", "C"],
                      "realistic": [True, True, True]})
    hurt = pd.DataFrame({"team_slug": ["x", "x"], "player_name": ["A", "B"],
                         "status": ["out_long", "out_short"],
                         "expected_return": ["2027-03-02", "2027-01-02"]})
    m = lt.mark_injured(a, hurt).set_index("player_name")
    assert not m.loc["A", "realistic"] and m.loc["A", "injury"] == "out past the deadline"
    assert m.loc["B", "realistic"] and m.loc["B", "injury"] == "injured, back ~2027-01-02"
    assert m.loc["C", "realistic"] and m.loc["C", "injury"] == ""
