"""Needs rules (src/needs.py) on a small synthetic team. No network."""
import pandas as pd

from src import needs as nd

SEASON = "2026-27"


def team():
    # name, id, mpg_now, games_now, mpg_last, games_last, off1, off2, def1, is_big
    rows = [
        ("Star", 1, 34, 20, 33, 70, "Primary creator", "", "No standout activity", 0),
        ("Guard2", 2, 28, 20, 20, 60, "Secondary creator", "", "Point-of-attack defender (guards top options)", 0),
        ("Wing3", 3, 2, 2, 30, 70, "Spot-up spacer", "", "Point-of-attack defender (guards top options)", 0),
        ("Big4", 4, 3, 3, 29, 60, "Stretch big", "", "Rim protector (blocks + 2PT contests)", 1),
        ("Big5", 5, 24, 20, 20, 60, "Roll / lob big", "Connector", "Mobile big (contests out to the arc)", 1),
        ("Wing6", 6, 22, 20, 15, 50, "Spot-up spacer", "", "No standout activity", 0),
        ("Wing7", 7, 20, 20, 0, 0, "Movement shooter", "", "No standout activity", 0),
        ("Guard8", 8, 18, 20, 12, 40, "Secondary creator", "Spot-up spacer", "No standout activity", 0),
        ("Big9", 9, 15, 20, 10, 30, "Roll / lob big", "", "No standout activity", 1),
        ("Bench10", 10, 8, 10, 5, 10, "Not enough data", "", "Not enough data", 0),
    ]
    sal = pd.DataFrame([{"team_slug": "t", "section": "active", "season": SEASON,
                         "status": "salary", "player_name": r[0], "nba_player_id": r[1]}
                        for r in rows])
    cur = pd.DataFrame({"player_id": [r[1] for r in rows], "mpg": [r[2] for r in rows],
                        "games": [r[3] for r in rows]})
    last = pd.DataFrame({"player_id": [r[1] for r in rows],
                         "minutes": [r[4] * r[5] for r in rows], "games": [r[5] for r in rows]})
    roles = pd.DataFrame({"player_id": [r[1] for r in rows],
                          "off_primary": [r[6] for r in rows],
                          "off_secondary": [r[7] for r in rows],
                          "def_primary": [r[8] for r in rows],
                          "def_secondary": [""] * len(rows), "f_is_big": [r[9] for r in rows]})
    return sal, roles, cur, last


def avail(rows):
    return pd.DataFrame(rows, columns=["player_name", "status", "expected_return"])


def test_expected_minutes_prefers_this_season_then_last():
    sal, roles, cur, last = team()
    t = nd.team_table("t", sal, roles, cur, last, SEASON).set_index("player_name")
    assert t.loc["Guard2", "expected_mpg"] == 28      # 20 games here: this season
    # h7e: 2 of 8 games -> a quarter this season (2 mpg), three quarters last (30)
    assert t.loc["Wing3", "expected_mpg"] == 23
    assert t.loc["Wing7", "expected_mpg"] == 20       # rookie: this season


def test_injured_player_with_few_games_keeps_last_seasons_minutes():
    sal, roles, cur, last = team()
    t = nd.apply_availability(nd.team_table("t", sal, roles, cur, last, SEASON),
                              avail([("Wing3", "out_long", "April")])).set_index("player_name")
    assert t.loc["Wing3", "expected_mpg"] == 30       # out: his normal role, last season's
    assert t.loc["Big4", "expected_mpg"] < 29         # playing: blended toward this season


def test_healthy_backup_with_seven_games_is_mostly_this_season():
    """Steven Adams, Dec 2026: 7 games at 13.7 mpg, 22.8 last season. Before h7e he got
    22.8, which pushed Clint Capela out of Houston's 240 minutes."""
    t = pd.DataFrame({"games_now": [7], "mpg_now": [13.7], "games_last": [32],
                      "mpg_last": [22.8]})
    assert round(float(nd.expected_minutes(t).iloc[0]), 1) == 14.8


def test_vacated_minutes_by_role_and_short_term_flag():
    sal, roles, cur, last = team()
    a = avail([("Wing3", "out_long", "April"), ("Big4", "out_short", "2027-01-06")])
    needs, _ = nd.build("t", SEASON, sal, roles, cur, last, a)
    now = needs[(needs["horizon"] == "now") & (needs["kind"] == "vacated minutes")]
    by = now.set_index("need")
    assert by.loc["Point-of-attack defender (guards top options)", "minutes"] == 30
    assert by.loc["Rim protector (blocks + 2PT contests)", "short_term_only"]
    assert not by.loc["Spot-up spacer", "short_term_only"]
    assert now.iloc[0]["need"] == "Point-of-attack defender (guards top options)"  # most minutes


def test_checklist_flags_missing_rim_protector_now_but_not_at_full_health():
    sal, roles, cur, last = team()
    a = avail([("Big4", "out_short", "2027-01-06")])
    needs, _ = nd.build("t", SEASON, sal, roles, cur, last, a)
    chk = needs[needs["kind"] == "checklist"]
    assert ((chk["horizon"] == "now") & (chk["need"] == "rim_protector")).any()
    assert not ((chk["horizon"] == "full_health") & (chk["need"] == "rim_protector")).any()


def test_no_injuries_no_vacated_minutes():
    sal, roles, cur, last = team()
    needs, _ = nd.build("t", SEASON, sal, roles, cur, last, None)
    assert not (needs["kind"] == "vacated minutes").any()


def test_non_roles_are_not_needs():
    sal, roles, cur, last = team()
    a = avail([("Bench10", "out_long", "?"), ("Star", "out_short", "soon")])
    needs, _ = nd.build("t", SEASON, sal, roles, cur, last, a)
    assert not needs["need"].isin(nd.NOT_A_ROLE).any()
    assert "Primary creator" in set(needs["need"])


def test_active_hands_is_not_a_need_to_replace():
    sal, roles, cur, last = team()
    roles.loc[roles["player_id"] == 3, "def_primary"] = \
        "Active hands (deflections + steals, easier assignments)"
    needs, _ = nd.build("t", SEASON, sal, roles, cur, last, avail([("Wing3", "out_long", "x")]))
    assert not needs["need"].str.startswith("Active hands").any()
