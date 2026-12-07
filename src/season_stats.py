"""Per-game box score lines for this season and last (data only, no network).

For the app's "Season stats" view and the roster table (h1/h2). Both seasons come from
NBA.com's LeagueDashPlayerStats (Base, Totals) downloads that are already saved:

* this season: ``data/raw/<season>/current/<newest date>/player_totals.csv``
  (saved by ``python -m src.current_season``)
* last season: ``data/raw/<last season>/totals.csv`` (saved by ``python -m src.data_ingestion``)

A player traded during a season has one row, under the team NBA.com lists last.

Output: ``data/processed/season_stats.csv``, one row per player per season.

Usage (venv active):

    python -m src.season_stats --season 2026-27
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_ingestion import PROCESSED_DIR, PROJECT_ROOT, RAW_DIR

NEEDED = ["PLAYER_ID", "PLAYER_NAME", "TEAM_ABBREVIATION", "GP", "MIN", "PTS"]
# NBA.com total -> per-game column. Any that are missing come out empty.
PER_GAME = {"MIN": "mpg", "PTS": "pts", "REB": "reb", "OREB": "oreb", "DREB": "dreb",
            "AST": "ast", "STL": "stl", "BLK": "blk", "TOV": "tov", "PF": "pf",
            "FGM": "fgm", "FGA": "fga", "FG3M": "fg3m", "FG3A": "fg3a", "FTM": "ftm",
            "FTA": "fta", "PLUS_MINUS": "plus_minus"}
COLUMNS = (["season", "player_id", "player_name", "team", "gp"] + list(PER_GAME.values())
           + ["fg_pct", "fg3_pct", "ft_pct", "ts_pct"])


def last_season(season: str) -> str:
    """'2026-27' -> '2025-26'."""
    start = int(season[:4]) - 1
    return f"{start}-{str(start + 1)[2:]}"


def _ratio(made: pd.Series, tries: pd.Series) -> pd.Series:
    return (made / tries.where(tries > 0)).round(3)


def per_game(totals: pd.DataFrame, season: str) -> pd.DataFrame:
    """Season totals -> per-game line. Shooting percentages are recomputed from the totals
    (empty when a player took no shots of that kind), so they are fractions (0.452)."""
    miss = [c for c in NEEDED if c not in totals.columns]
    if miss:
        raise ValueError(f"{season} totals: missing columns {miss}")
    t = totals.copy()
    gp = pd.to_numeric(t["GP"], errors="coerce")
    out = pd.DataFrame({"season": season,
                        "player_id": pd.to_numeric(t["PLAYER_ID"], errors="coerce"),
                        "player_name": t["PLAYER_NAME"], "team": t["TEAM_ABBREVIATION"],
                        "gp": gp})
    num = {c: pd.to_numeric(t[c], errors="coerce") if c in t else
           pd.Series(np.nan, index=t.index) for c in PER_GAME}
    for c, col in PER_GAME.items():
        out[col] = (num[c] / gp.where(gp > 0)).round(1)
    out["fg_pct"] = _ratio(num["FGM"], num["FGA"])
    out["fg3_pct"] = _ratio(num["FG3M"], num["FG3A"])
    out["ft_pct"] = _ratio(num["FTM"], num["FTA"])
    out["ts_pct"] = _ratio(num["PTS"], 2 * (num["FGA"] + 0.44 * num["FTA"]))
    out = out.dropna(subset=["player_id"]).astype({"player_id": "int64"})
    return out[COLUMNS]


def current_totals(season: str) -> pd.DataFrame:
    from src.current_season import latest_raw_folder
    return pd.read_csv(latest_raw_folder(season) / "player_totals.csv")


def last_totals(season: str) -> pd.DataFrame | None:
    path = RAW_DIR / season / "totals.csv"
    return pd.read_csv(path) if path.exists() else None


def output_path() -> Path:
    return PROCESSED_DIR / "season_stats.csv"


def build(season: str) -> pd.DataFrame:
    frames = [per_game(current_totals(season), season)]
    prev = last_season(season)
    old = last_totals(prev)
    if old is None:
        print(f"No saved totals for {prev} (data/raw/{prev}/totals.csv); this season only.")
    else:
        frames.append(per_game(old, prev))
    out = pd.concat(frames, ignore_index=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out.to_csv(output_path(), index=False)
    for s, g in out.groupby("season"):
        print(f"{s}: {len(g)} players")
    print(f"Wrote {output_path().relative_to(PROJECT_ROOT)}")
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--season", default="2026-27")
    build(ap.parse_args(argv).season)


if __name__ == "__main__":
    main()
