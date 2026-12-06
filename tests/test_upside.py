"""Upside list (src/upside.py) on synthetic inputs. No network."""
import numpy as np
import pandas as pd
import pytest

from src import upside as U


def test_components():
    assert U.youth(22) == 1.0 and U.youth(24) == 0.5 and U.youth(26) == 0.0
    assert U.pedigree(1, 1) == 1.0
    assert U.pedigree(1, 30) == pytest.approx(0.3)
    assert U.pedigree(2, 45) == 0.15 and U.pedigree(float("nan"), float("nan")) == 0.0
    assert U.control(0) == 0 and U.control(2) == pytest.approx(2 / 3) and U.control(5) == 1.0
    pool = np.array([5.0, 7.0, 9.0, 11.0])
    assert U.talent(9.0, pool) == 0.75
    assert U.talent(float("nan"), pool) == U.UNKNOWN_TALENT


def test_opportunity_blocked_and_seller():
    s, why = U.opportunity(8.0, 25.0, 10, "seller")
    assert s == 1.0 and "minutes down" in why[0] and "on a seller" in why
    s, _ = U.opportunity(12.0, 12.0, 10, "middle")
    assert s == 1.0                                         # buried
    s, _ = U.opportunity(28.0, 27.0, 10, "seller")
    assert s == 0.5
    s, _ = U.opportunity(28.0, 27.0, 10, "buyer")
    assert s == 0.0


def _avail(rows):
    base = {"team_slug": "x", "team_record": "1-1", "position": "SF", "realistic": True,
            "price_tier": "2 second-round picks", "route": "picks only (trade exception)",
            "send_out": "", "tax_change": 9e6, "next_season_status": "salary",
            "games_now": 10, "posture": "seller"}
    return pd.DataFrame([{**base, **r} for r in rows])


def test_rank_leaves_out_current_rookies_and_recent_lottery_and_old_players():
    avail = _avail([
        {"player_name": "Clifford-like", "nba_player_id": 1, "age": 21, "cap_hit": 3e6,
         "future_years_with_salary": 2, "mpg_now": 8.0, "mpg_last": 22.0, "pie_last": 8.0},
        {"player_name": "Fresh rookie", "nba_player_id": 2, "age": 19, "cap_hit": 4e6,
         "future_years_with_salary": 3, "mpg_now": 5.0, "mpg_last": float("nan"),
         "pie_last": float("nan")},
        {"player_name": "Recent #3", "nba_player_id": 3, "age": 20, "cap_hit": 9e6,
         "future_years_with_salary": 2, "mpg_now": 25.0, "mpg_last": 25.0, "pie_last": 9.0},
        {"player_name": "Vet", "nba_player_id": 4, "age": 29, "cap_hit": 3e6,
         "future_years_with_salary": 0, "mpg_now": 10.0, "mpg_last": 10.0, "pie_last": 9.0},
        {"player_name": "Older 2nd-rounder", "nba_player_id": 5, "age": 25, "cap_hit": 2e6,
         "future_years_with_salary": 0, "mpg_now": 20.0, "mpg_last": 20.0, "pie_last": 9.0,
         "posture": "buyer"},
    ])
    draft = pd.DataFrame({"player_id": [1, 2, 3, 4, 5],
                          "draft_year": [2025, 2026, 2025, 2019, 2022],
                          "draft_round": [1, 1, 1, 1, 2], "draft_number": [21, 8, 3, 15, 45]})
    league = pd.DataFrame({"age": [21, 22, 23, 24], "minutes": [500, 600, 700, 800],
                           "pie": [6.0, 8.0, 10.0, 12.0]})
    out = U.rank(avail, draft, league)
    assert list(out["player_name"]) == ["Clifford-like", "Older 2nd-rounder"]
    assert out.attrs["left_out"] == {"current_rookies": 1, "recent_top10_picks": 1}
    assert "#21 pick (2025)" in out.loc[0, "why"] and "minutes down" in out.loc[0, "why"]


def test_position_tiebreak_follows_bigger_need():
    avail = _avail([
        {"player_name": "Wing", "nba_player_id": 1, "age": 21, "cap_hit": 3e6,
         "future_years_with_salary": 2, "mpg_now": 20.0, "mpg_last": 20.0, "pie_last": 8.0},
        {"player_name": "Big", "nba_player_id": 2, "age": 21, "cap_hit": 3e6,
         "future_years_with_salary": 2, "mpg_now": 20.0, "mpg_last": 20.0, "pie_last": 8.0},
    ])
    draft = pd.DataFrame({"player_id": [1, 2], "draft_year": [2024, 2024],
                          "draft_round": [1, 1], "draft_number": [20, 20]})
    league = pd.DataFrame({"age": [21], "minutes": [500], "pie": [8.0]})
    roles = pd.DataFrame({"player_id": [1, 2], "f_is_big": [0, 1]})
    out = U.rank(avail, draft, league, roles, big_need_minutes=10, perimeter_need_minutes=50)
    assert out.loc[0, "player_name"] == "Wing"
    out = U.rank(avail, draft, league, roles, big_need_minutes=50, perimeter_need_minutes=10)
    assert out.loc[0, "player_name"] == "Big"
