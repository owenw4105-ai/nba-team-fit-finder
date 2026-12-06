"""Deadline moves analysis (src/deadline_moves.py): small made-up frames, no network."""
import pandas as pd
import pytest

from src import deadline_moves as dm


def trades():
    rows = [
        # T01: SEL trades Old Vet to CON for Young Guy + a 1st and a 2nd
        ("T01", "2026-02-03", "SEL", "CON", "player", "Old Vet", ""),
        ("T01", "2026-02-03", "CON", "SEL", "player", "Young Guy", ""),
        ("T01", "2026-02-03", "CON", "SEL", "pick", "", "1"),
        ("T01", "2026-02-03", "CON", "SEL", "pick", "", "2"),
        # T02: Young Guy moves again; Ghost never played
        ("T02", "2026-02-05", "SEL", "MID", "player", "Young Guy", ""),
        ("T02", "2026-02-05", "MID", "SEL", "player", "Ghost", ""),
    ]
    df = pd.DataFrame(rows, columns=["trade_id", "trade_date", "from_team", "to_team",
                                     "asset_type", "player_name", "pick_round"])
    df["waived_after_trade"] = ["no", "no", "", "", "no", "yes"]
    return df


def frames():
    players = pd.DataFrame({
        "player_id": [1, 2, 3, 4], "player_name": ["Old Vet", "Young Guy", "Star", "Bench"],
        "team": ["CON", "MID", "CON", "SEL"], "age": [34, 22, 27, 25],
        "games": [40, 40, 45, 20], "minutes": [1000, 600, 1600, 100],
        "mpg": [25.0, 15.0, 35.6, 5.0], "usg_pct": [.2, .2, .3, .1],
        "ts_pct": [.55] * 4, "pie": [.1, .08, .15, .03]})
    teams = pd.DataFrame({"team": ["CON", "MID", "SEL"], "win_pct": [0.7, 0.5, 0.3]})
    salaries = pd.DataFrame({"player": ["Old Vet", "Star", "Bench"],
                             "cap_hit_2025_26": [30_000_000, 40_000_000, 2_296_274]})
    supplement = pd.DataFrame({"player_name": ["Young Guy"], "cap_hit_2025_26": [5_000_000]})
    nxt = pd.DataFrame({"season": ["2026-27", "2026-27"], "cap_hit": [40e6, 0],
                        "nba_player_id": [3, 2]})
    index = pd.DataFrame({"player_id": [2, 3], "draft_year": [2024, 2018],
                          "draft_number": [5, 3]})
    return {"trades": trades(), "players": players, "teams": teams, "salaries": salaries,
            "supplement": supplement, "next_salaries": nxt, "index": index}


@pytest.mark.parametrize("pct,label", [(0.6, "contender"), (0.59, "middle"),
                                       (0.401, "middle"), (0.4, "seller")])
def test_posture(pct, label):
    assert dm.posture(pct) == label


def test_bands():
    assert dm.age_band(23) == "23 and under" and dm.age_band(32) == "32+"
    assert dm.minutes_band(None) == "under 10 mpg" and dm.minutes_band(28) == "28+ mpg"
    assert dm.salary_band(None) == "two-way/unknown"
    assert dm.salary_band(dm.MINIMUM_CAP_HIT) == "minimum"
    assert dm.salary_band(25_000_001) == "over $25M"


def test_first_moves_keeps_earliest_trade():
    fm = dm.first_moves(trades()).set_index("player_name")
    assert fm.loc["Young Guy", "trade_id"] == "T01"
    assert fm.loc["Young Guy", "from_team"] == "CON"


def test_player_table():
    t, unmatched = dm.player_table(frames())
    t = t.set_index("player_name")
    assert unmatched == ["Ghost"]
    assert t.loc["Old Vet", "traded"] and t.loc["Old Vet", "deadline_team"] == "SEL"
    assert t.loc["Old Vet", "team_posture"] == "seller"
    assert not t.loc["Star", "traded"] and t.loc["Star", "team_posture"] == "contender"
    assert t.loc["Young Guy", "cap_hit_2025_26"] == 5_000_000      # from the supplement
    assert t.loc["Star", "on_books_2026_27"] and not t.loc["Young Guy", "on_books_2026_27"]
    assert t.loc["Young Guy", "recent_high_pick"] and not t.loc["Star", "recent_high_pick"]
    assert t.loc["Star", "team_minutes_rank"] == 1


def test_acquisitions_count_what_the_acquirer_sent():
    t, _ = dm.player_table(frames())
    a = dm.acquisitions(trades(), t).set_index(["trade_id", "player_name"])
    vet = a.loc[("T01", "Old Vet")]
    assert vet["acquiring_team"] == "CON"
    assert (vet["firsts_sent"], vet["seconds_sent"]) == (1, 1)
    assert vet["players_sent"] == "Young Guy" and vet["real_acquisition"]
    young = a.loc[("T01", "Young Guy")]
    assert young["firsts_sent"] == 0 and young["real_acquisition"]   # 15.0 mpg counts (>= 15)
    ghost = a.loc[("T02", "Ghost")]
    assert pd.isna(ghost["mpg"]) and not ghost["real_acquisition"]


def test_rate_table():
    t, _ = dm.player_table(frames())
    r = dm.rate_table(t, ["team_posture"]).set_index("team_posture")
    assert r.loc["seller", "players"] == 2 and r.loc["seller", "traded"] == 1
    assert r.loc["seller", "traded_pct"] == 50.0
