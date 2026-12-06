"""Deadline snapshot (src/deadline_snapshot.py) and the hand-checked deadline data files.

Transforms and file checks only; no network.
"""
import pandas as pd
import pytest
from nba_api.stats.static import teams as static_teams

from src import deadline_snapshot as ds

MANUAL = ds.PROJECT_ROOT / "data" / "manual"
TEAM_IDS = [t["id"] for t in static_teams.get_teams()]
ABBRS = {t["abbreviation"] for t in static_teams.get_teams()}


def raw_frames():
    totals = pd.DataFrame({
        "PLAYER_ID": [1, 2, 3], "PLAYER_NAME": ["A", "B", "C"],
        "TEAM_ID": [TEAM_IDS[0]] * 2 + [TEAM_IDS[1]], "TEAM_ABBREVIATION": ["ATL", "ATL", "BOS"],
        "AGE": [24, 31, 22], "GP": [40, 0, 10], "MIN": [1200.0, 0.0, 50.0]})
    adv = pd.DataFrame({"PLAYER_ID": [1, 3], "USG_PCT": [0.22, 0.15],
                        "TS_PCT": [0.58, 0.50], "PIE": [0.11, 0.06]})
    teams = pd.DataFrame({"TEAM_ID": TEAM_IDS, "TEAM_NAME": [f"T{i}" for i in range(30)],
                          "GP": [50] * 30, "W": list(range(10, 40)),
                          "L": [50 - w for w in range(10, 40)],
                          "PLUS_MINUS": [(w - 25) * 20 for w in range(10, 40)]})
    return {"player_totals": totals, "player_advanced": adv, "team_totals": teams}


def test_nba_date_format():
    assert ds.nba_date("2026-02-04") == "02/04/2026"
    assert ds.AS_OF == "2026-02-04"


def test_transform_players_joins_advanced_and_mpg():
    f = raw_frames()
    df = ds.transform_players(f["player_totals"], f["player_advanced"])
    a = df.set_index("player_id")
    assert a.loc[1, "mpg"] == 30.0 and a.loc[1, "pie"] == 0.11
    assert pd.isna(a.loc[2, "mpg"]) and pd.isna(a.loc[2, "usg_pct"])
    assert (df["as_of"] == "2026-02-04").all()


def test_transform_teams_ranks_and_abbreviations():
    df = ds.transform_teams(raw_frames()["team_totals"])
    assert len(df) == 30 and set(df["team"]) == ABBRS
    top = df.iloc[0]
    assert top["wins"] == 39 and top["league_rank"] == 1
    assert top["point_diff_per_game"] == pytest.approx(14 * 20 / 50)


def test_transform_teams_rejects_wrong_count():
    with pytest.raises(ValueError):
        ds.transform_teams(raw_frames()["team_totals"].head(29))


def test_check_columns_names_missing_column():
    f = raw_frames()
    f["player_advanced"] = f["player_advanced"].drop(columns=["PIE"])
    with pytest.raises(ValueError, match="PIE"):
        ds.check_columns(f)


def test_build_and_rebuild_from_raw(tmp_path, monkeypatch):
    monkeypatch.setattr(ds, "PROCESSED_DIR", tmp_path / "processed")
    monkeypatch.setattr(ds, "RAW_DIR", tmp_path / "raw")
    monkeypatch.setattr(ds, "PROJECT_ROOT", tmp_path)
    with pytest.raises(FileNotFoundError):
        ds.latest_raw_folder()
    folder = ds.raw_folder("2026-12-06")
    folder.mkdir(parents=True)
    for name, df in raw_frames().items():
        df.to_csv(folder / f"{name}.csv", index=False)
    (folder / ds.MANIFEST).write_text("{}", encoding="utf-8")
    ds.main(["--from-raw"])
    assert len(pd.read_csv(ds.players_path())) == 3
    assert len(pd.read_csv(ds.teams_path())) == 30


# --- hand-checked files ---------------------------------------------------------------------

def test_deadline_trades_file():
    t = pd.read_csv(MANUAL / "deadline_trades_2025-26.csv", dtype=str)
    assert t["trade_id"].nunique() == 29
    assert t["trade_date"].between("2025-10-21", "2026-02-05").all()
    assert set(t["from_team"]) | set(t["to_team"]) <= ABBRS
    assert (t["from_team"] != t["to_team"]).all()
    assert set(t["asset_type"]) <= {"player", "pick", "cash", "draft_rights", "swap_rights"}
    named = t[t["asset_type"].isin(["player", "draft_rights"])]
    assert named["player_name"].notna().all() and named["bbref_id"].notna().all()
    players = t[t["asset_type"] == "player"]
    assert len(players) == 76 and players["player_name"].nunique() == 69
    assert set(players["waived_after_trade"]) <= {"yes", "no"}
    assert set(t.loc[t["asset_type"] == "pick", "pick_round"]) == {"1", "2"}


def test_salaries_2025_26_files():
    s = pd.read_csv(MANUAL / "salaries_2025-26_spotrac.csv")
    assert len(s) == 450 and s["spotrac_id"].is_unique
    assert (s["cap_hit_2025_26"] > 0).all()
    sup = pd.read_csv(MANUAL / "salaries_2025-26_supplement.csv")
    trades = pd.read_csv(MANUAL / "deadline_trades_2025-26.csv", dtype=str)
    # every supplement row is someone in the trades file, and none duplicate Spotrac's list
    assert set(sup["player_name"]) <= set(trades["player_name"].dropna())
    assert not set(sup["player_name"]) & set(s["player"])
    assert set(sup.loc[sup["cap_hit_2025_26"].isna(), "contract_type"]) == {"draft_rights"}
