"""Tests for the transform layer, using small fake NBA.com-shaped tables."""
from datetime import date

import numpy as np
import pandas as pd
import pytest

from src.build_candidates import build, is_verified, normalize_name, resolve_ids
from src.data_ingestion import (check_columns, height_to_inches, role_group_from,
                                to_fraction, to_percent_points, transform_league)


def fake_raw(ast_scale=1.0):
    ids = [1, 2, 3]
    totals = pd.DataFrame({
        "PLAYER_ID": ids, "PLAYER_NAME": ["Al Guard", "Bo Wing", "Cy Center"],
        "TEAM_ID": [10, 20, 1610612760], "TEAM_ABBREVIATION": ["AAA", "BBB", "OKC"],
        "AGE": [25, 28, 31], "GP": [70, 60, 50], "MIN": [2000, 1500, 900],
        "FG3A": [300, 250, 0], "FG3_PCT": [0.38, 0.36, 0.0],
        "FTA": [150, 100, 80], "FT_PCT": [0.85, 0.80, 0.60],
        "retrieved_date": "2026-10-13"})
    per100 = pd.DataFrame({"PLAYER_ID": ids, "FG3A": [9.0, 8.0, 0.0],
                           "STL": [1.5, 1.8, 1.0], "BLK": [0.3, 0.6, 2.5]})
    adv = pd.DataFrame({"PLAYER_ID": ids,
                        "AST_PCT": np.array([0.25, 0.10, 0.08]) * ast_scale,
                        "TM_TOV_PCT": [12.0, 10.0, 14.0], "TS_PCT": [0.58, 0.60, 0.65],
                        "USG_PCT": [0.22, 0.17, 0.15], "OREB_PCT": [0.02, 0.04, 0.12],
                        "DREB_PCT": [0.10, 0.14, 0.25], "PIE": [0.11, 0.10, 0.09]})
    index = pd.DataFrame({"PERSON_ID": ids, "POSITION": ["G", "F", "C"],
                          "HEIGHT": ["6-3", "6-7", "7-0"]})
    defense = pd.DataFrame({"CLOSE_DEF_PERSON_ID": [1, 2], "D_FGA": [500, 400],
                            "PCT_PLUSMINUS": [-0.02, 0.01]})
    return {"totals": totals, "per100": per100, "advanced": adv,
            "player_index": index, "defense": defense}


# ------------------------------------------------------------ scale handling
def test_to_percent_points_detects_fractions():
    assert to_percent_points(pd.Series([0.25, 0.10])).tolist() == pytest.approx([25, 10])
    assert to_percent_points(pd.Series([25.0, 10.0])).tolist() == pytest.approx([25, 10])


def test_to_fraction_detects_percentages():
    assert to_fraction(pd.Series([38.0, 40.0])).tolist() == pytest.approx([0.38, 0.40])
    assert to_fraction(pd.Series([0.38])).tolist() == pytest.approx([0.38])


def test_transform_is_scale_invariant():
    a = transform_league(fake_raw(ast_scale=1), "2025-26")
    b = transform_league(fake_raw(ast_scale=100), "2025-26")
    assert a["ast_pct"].tolist() == pytest.approx(b["ast_pct"].tolist())


# ------------------------------------------------------------ positions
@pytest.mark.parametrize("pos,height,expected", [
    ("G", "6-3", "guard"), ("G-F", "6-6", "wing"), ("F", "6-7", "wing"),
    ("F", "6-10", "big"), ("F-C", "6-9", "big"), ("C", "7-0", "big"),
])
def test_role_group_mapping(pos, height, expected):
    assert role_group_from(pos, height_to_inches(height)) == expected


def test_role_group_unknown_is_nan():
    assert pd.isna(role_group_from(None)) and pd.isna(role_group_from(""))
    assert np.isnan(height_to_inches("tall"))


# ------------------------------------------------------------ transform
def test_transform_league_schema_and_provenance():
    df = transform_league(fake_raw(), "2025-26")
    assert len(df) == 3
    for col in ["player_id", "season", "source", "retrieved_date", "data_status",
                "role_group", "fg3_pct", "ast_pct", "d_fg_diff", "pie"]:
        assert col in df.columns
    assert (df["data_status"] == "OBSERVED").all()
    assert df.loc[df.player_id == 1, "ast_pct"].iloc[0] == pytest.approx(25.0)
    assert df.loc[df.player_id == 1, "d_fg_diff"].iloc[0] == pytest.approx(-2.0)


def test_zero_attempts_means_missing_not_zero_percent():
    df = transform_league(fake_raw(), "2025-26")
    assert pd.isna(df.loc[df.player_id == 3, "fg3_pct"].iloc[0])


def test_missing_defense_table_is_tolerated():
    raw = fake_raw()
    del raw["defense"]
    df = transform_league(raw, "2025-26")
    assert df["d_fg_diff"].isna().all()


def test_schema_change_fails_loudly():
    raw = fake_raw()
    raw["advanced"] = raw["advanced"].drop(columns=["USG_PCT"])
    with pytest.raises(ValueError, match="USG_PCT"):
        check_columns(raw)


# ------------------------------------------------------------ candidates
def test_normalize_name():
    assert normalize_name("Luka Dončić") == "luka doncic"
    assert normalize_name("Gary Payton II") == "gary payton"
    assert normalize_name("De'Aaron Fox") == "de aaron fox"


def test_resolve_ids_by_name_and_id_and_reports_problems():
    league = pd.DataFrame({"player_id": [1, 2, 3],
                           "player_name": ["Al Guard", "Same Name", "Same Name"]})
    manual = pd.DataFrame({"player_id": [np.nan, np.nan, 3, np.nan],
                           "player_name": ["al guard", "Same Name", "anything", "Nobody"]})
    ids, problems = resolve_ids(manual, league)
    assert ids.iloc[0] == 1 and ids.iloc[2] == 3
    assert pd.isna(ids.iloc[1]) and pd.isna(ids.iloc[3])
    assert any("2 players share" in p for p in problems)
    assert any("no match" in p for p in problems)


def test_verification_requires_sources_and_recent_date():
    today = date(2026, 10, 13)
    good = {"contract_source_url": "https://a", "availability_source_url": "https://b",
            "last_verified": "2026-10-01"}
    assert is_verified(pd.Series(good), today)
    assert not is_verified(pd.Series({**good, "last_verified": "2026-08-01"}), today)
    assert not is_verified(pd.Series({**good, "availability_source_url": ""}), today)
    assert not is_verified(pd.Series({**good, "last_verified": None}), today)


def test_build_joins_stats_and_flags_okc_players():
    league = transform_league(fake_raw(), "2025-26")
    manual = pd.DataFrame({"player_name": ["Bo Wing", "Cy Center", "Ghost"],
                           "role_group_override": [None, None, None],
                           "salary_musd": [10.0, 5.0, 1.0]})
    out, problems = build(manual, league, today=date(2026, 10, 13))
    assert set(out["player_name"]) == {"Bo Wing", "Cy Center"}
    assert not out["status_verified"].any()
    assert any("Ghost" in p for p in problems)
    assert any("OKC" in p for p in problems)
    assert out.loc[out.player_name == "Bo Wing", "salary_musd"].iloc[0] == 10.0


def test_role_group_override_wins():
    league = transform_league(fake_raw(), "2025-26")
    manual = pd.DataFrame({"player_name": ["Bo Wing"], "role_group_override": ["big"]})
    out, _ = build(manual, league)
    assert out["role_group"].iloc[0] == "big"


def test_built_candidates_pass_app_validation(tmp_path):
    from src.data_validation import load_candidates
    league = transform_league(fake_raw(), "2025-26")
    manual = pd.DataFrame({"player_name": ["Al Guard", "Bo Wing"],
                           "availability_confidence": ["high", "low"],
                           "asset_cost_category": ["low", "medium"]})
    out, _ = build(manual, league)
    path = tmp_path / "c.csv"
    out.to_csv(path, index=False)
    _, report = load_candidates(path)
    assert report.ok, report.errors


def test_current_team_overrides_stats_team():
    league = transform_league(fake_raw(), "2025-26")
    manual = pd.DataFrame({"player_name": ["Bo Wing", "Al Guard"],
                           "current_team": ["DET", None]})
    out, _ = build(manual, league)
    bo = out[out.player_name == "Bo Wing"].iloc[0]
    al = out[out.player_name == "Al Guard"].iloc[0]
    assert bo["team"] == "DET" and bo["stats_team"] == "BBB"
    assert al["team"] == "AAA"
