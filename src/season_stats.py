"""Per-game box score lines for this season and last (data only, no network).

For the app's "Season stats" view and the roster table (h1/h2). Both seasons come from
NBA.com's LeagueDashPlayerStats (Base, Totals) downloads that are already saved:

* this season: ``data/raw/<season>/current/<newest date>/player_totals.csv``
  (saved by ``python -m src.current_season``)
* last season, first of these that exists:
  1. ``data/raw/<last season>/season_totals/<newest date>/player_totals.csv``
     (full season; saved by ``--fetch-last``, 1 request, approved by Owen 2026-12-06)
  2. ``data/raw/<last season>/totals.csv`` (full season; older ``src.data_ingestion`` layout)
  3. ``data/raw/<last season>/deadline/<newest date>/player_totals.csv`` (games through the
     trade deadline only; its season is labelled "2025-26 (thru Feb 4)")

A player traded during a season has one row, under the team NBA.com lists last.

Output: ``data/processed/season_stats.csv``, one row per player per season.

Usage (venv active):

    python -m src.season_stats --season 2026-27                # offline
    python -m src.season_stats --season 2026-27 --fetch-last   # 1 request: last season's totals
"""
from __future__ import annotations

import argparse
import json
from datetime import date, datetime, timezone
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


LAST_DIR = "season_totals"


def _newest(base: Path, name: str = "player_totals.csv") -> Path | None:
    ok = sorted(p for p in base.glob("*") if (p / name).exists()) if base.exists() else []
    return ok[-1] / name if ok else None


def last_source(season: str, raw_dir: Path = RAW_DIR) -> tuple[Path, str] | None:
    """(file, season label) for last season's totals, best source first; None if none."""
    full = _newest(raw_dir / season / LAST_DIR)
    if full:
        return full, season
    if (raw_dir / season / "totals.csv").exists():
        return raw_dir / season / "totals.csv", season
    cut = _newest(raw_dir / season / "deadline")
    if cut:
        label = season
        manifest = cut.parent / "manifest.json"
        if manifest.exists():
            m = json.loads(manifest.read_text(encoding="utf-8"))
            through = m.get("through") or m.get("as_of") or m.get("date_to")
            if through:
                d = pd.to_datetime(through, errors="coerce")
                label = f"{season} (thru {d:%b} {d.day})" if pd.notna(d) else season
        if label == season:
            label = f"{season} (to the deadline)"
        return cut, label
    return None


def last_totals(season: str, raw_dir: Path = RAW_DIR) -> tuple[pd.DataFrame, str] | None:
    src = last_source(season, raw_dir)
    return (pd.read_csv(src[0]), src[1]) if src else None


def fetch_last(season: str, timeout: int = 60, raw_dir: Path = RAW_DIR) -> Path:
    """One request: LeagueDashPlayerStats (Base, Totals, Regular Season) for a finished
    season, saved unmodified with a manifest in its own dated folder. Touches nothing else."""
    from nba_api.stats.endpoints import leaguedashplayerstats

    from src.data_ingestion import _call_with_retries
    print(f"Fetching player_totals ({season}, Regular Season)...")
    ep = _call_with_retries(lambda: leaguedashplayerstats.LeagueDashPlayerStats(
        season=season, season_type_all_star="Regular Season",
        measure_type_detailed_defense="Base", per_mode_detailed="Totals", timeout=timeout),
        "player_totals")
    df = ep.get_data_frames()[0]
    miss = [c for c in NEEDED if c not in df.columns]
    if miss:
        raise ValueError(f"Unexpected NBA.com schema, missing {miss}")
    stamp = date.today().isoformat()
    folder, n = raw_dir / season / LAST_DIR / stamp, 1
    while folder.exists():
        n += 1
        folder = raw_dir / season / LAST_DIR / f"{stamp}_{n}"
    folder.mkdir(parents=True)
    (folder / "player_totals.response.json").write_text(ep.nba_response.get_response(),
                                                         encoding="utf-8")
    df.to_csv(folder / "player_totals.csv", index=False)
    (folder / "manifest.json").write_text(json.dumps({
        "retrieved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "retrieved_date": stamp, "season": season, "endpoint": ep.endpoint,
        "parameters": dict(ep.parameters), "rows": int(len(df))}, indent=2), encoding="utf-8")
    print(f"  received {len(df)} rows; saved {folder}")
    return folder


def output_path() -> Path:
    return PROCESSED_DIR / "season_stats.csv"


def build(season: str) -> pd.DataFrame:
    frames = [per_game(current_totals(season), season)]
    prev = last_season(season)
    old = last_totals(prev)
    if old is None:
        print(f"No saved totals for {prev}; this season only "
              "(run with --fetch-last to download them).")
    else:
        frames.append(per_game(old[0], old[1]))
        print(f"{prev} from {last_source(prev)[0].relative_to(PROJECT_ROOT)}")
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
    ap.add_argument("--fetch-last", action="store_true",
                    help="download last season's totals first (1 request to NBA.com)")
    args = ap.parse_args(argv)
    if args.fetch_last:
        fetch_last(last_season(args.season))
    build(args.season)


if __name__ == "__main__":
    main()
