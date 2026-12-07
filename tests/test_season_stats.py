"""Per-game season lines (src/season_stats.py). No network."""
import pandas as pd
import pytest

from src import season_stats as ss


def totals(**over):
    t = {"PLAYER_ID": [1, 2], "PLAYER_NAME": ["A", "B"], "TEAM_ABBREVIATION": ["OKC", "UTA"],
         "GP": [10, 0], "MIN": [300.0, 0.0], "PTS": [250, 0], "REB": [52, 0], "OREB": [12, 0],
         "DREB": [40, 0], "AST": [41, 0], "STL": [9, 0], "BLK": [4, 0], "TOV": [20, 0],
         "PF": [25, 0], "FGM": [90, 0], "FGA": [200, 0], "FG3M": [30, 0], "FG3A": [80, 0],
         "FTM": [40, 0], "FTA": [50, 0], "PLUS_MINUS": [35, 0]}
    t.update(over)
    return pd.DataFrame(t)


def test_per_game_line():
    r = ss.per_game(totals(), "2026-27").iloc[0]
    assert (r["mpg"], r["pts"], r["reb"], r["ast"], r["plus_minus"]) == (30.0, 25.0, 5.2, 4.1, 3.5)
    assert (r["fg_pct"], r["fg3_pct"], r["ft_pct"]) == (0.45, 0.375, 0.8)
    assert r["ts_pct"] == pytest.approx(250 / (2 * (200 + 0.44 * 50)), abs=1e-3)


def test_no_games_or_shots_is_empty_not_zero():
    r = ss.per_game(totals(), "2026-27").iloc[1]
    assert pd.isna(r["pts"]) and pd.isna(r["fg_pct"]) and pd.isna(r["ts_pct"])


def test_optional_columns_may_be_missing():
    out = ss.per_game(totals().drop(columns=["PLUS_MINUS", "PF"]), "2025-26")
    assert out["plus_minus"].isna().all() and out.loc[0, "pts"] == 25.0
    assert list(out.columns) == ss.COLUMNS


def test_required_columns():
    with pytest.raises(ValueError, match="PTS"):
        ss.per_game(totals().drop(columns=["PTS"]), "2026-27")


def test_last_season():
    assert ss.last_season("2026-27") == "2025-26" and ss.last_season("2000-01") == "1999-00"


def _save(path, df):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def test_last_season_prefers_the_full_season(tmp_path):
    import json
    assert ss.last_source("2025-26", tmp_path) is None
    cut = tmp_path / "2025-26" / "deadline" / "2026-12-06" / "player_totals.csv"
    _save(cut, totals())
    (cut.parent / "manifest.json").write_text(json.dumps({"as_of": "2026-02-04"}))
    assert ss.last_source("2025-26", tmp_path) == (cut, "2025-26 (thru Feb 4)")
    old = tmp_path / "2025-26" / "totals.csv"
    _save(old, totals())
    assert ss.last_source("2025-26", tmp_path) == (old, "2025-26")
    for d in ("2026-12-06", "2026-12-07"):
        _save(tmp_path / "2025-26" / "season_totals" / d / "player_totals.csv", totals())
    src, label = ss.last_source("2025-26", tmp_path)
    assert src.parent.name == "2026-12-07" and label == "2025-26"
    df, label = ss.last_totals("2025-26", tmp_path)
    assert len(df) == 2 and label == "2025-26"


def test_deadline_without_manifest_is_still_labelled(tmp_path):
    cut = tmp_path / "2025-26" / "deadline" / "2026-12-06" / "player_totals.csv"
    _save(cut, totals())
    assert ss.last_source("2025-26", tmp_path)[1] == "2025-26 (to the deadline)"
