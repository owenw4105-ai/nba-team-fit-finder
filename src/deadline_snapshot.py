"""League snapshot as of the 2025-26 trade deadline, from NBA.com (data only).

Used by the real-trades backtest: describes every player and team as GMs saw them the day
before the February 5, 2026 deadline. Three requests (approved by Owen 2026-12-06), all
2025-26 Regular Season, games through ``AS_OF`` (2026-02-04):

* ``player_totals``: ``LeagueDashPlayerStats`` (Base, Totals): age, games, minutes.
* ``player_advanced``: ``LeagueDashPlayerStats`` (Advanced, PerGame): usage, TS%, PIE.
* ``team_totals``: ``LeagueDashTeamStats`` (Base, Totals): wins, losses, point differential.

Same design as the other downloads: one dated folder per download under
``data/raw/2025-26/deadline/<retrieved date>/`` (never overwritten) with each response as
NBA.com sent it, each table as nba_api parsed it, and a ``manifest.json``. Derived files:

* ``data/processed/deadline_players_2025-26.csv``
* ``data/processed/deadline_teams_2025-26.csv``

Usage (venv active):

    python -m src.deadline_snapshot             # 3 requests to NBA.com
    python -m src.deadline_snapshot --from-raw  # rebuild, no network
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import date, datetime, timezone
from importlib.metadata import version as _pkg_version
from pathlib import Path

import pandas as pd

from src.data_ingestion import (PROCESSED_DIR, PROJECT_ROOT, RAW_DIR, SOURCE_LABEL,
                                _call_with_retries)

SEASON = "2025-26"
SEASON_TYPE = "Regular Season"
AS_OF = "2026-02-04"            # day before the deadline (Feb 5, 2026, 3 p.m. ET)
MANIFEST = "manifest.json"
TABLES = ["player_totals", "player_advanced", "team_totals"]
REQUIRED = {
    "player_totals": ["PLAYER_ID", "PLAYER_NAME", "TEAM_ID", "TEAM_ABBREVIATION", "AGE",
                      "GP", "MIN"],
    "player_advanced": ["PLAYER_ID", "USG_PCT", "TS_PCT", "PIE"],
    "team_totals": ["TEAM_ID", "TEAM_NAME", "GP", "W", "L", "PLUS_MINUS"],
}


def nba_date(iso: str) -> str:
    """'2026-02-04' -> '02/04/2026' (the format NBA.com's DateTo parameter expects)."""
    return datetime.strptime(iso, "%Y-%m-%d").strftime("%m/%d/%Y")


# --- fetch (network) ------------------------------------------------------------------------

def _requests(timeout: int) -> dict:
    from nba_api.stats.endpoints import leaguedashplayerstats, leaguedashteamstats
    common = dict(season=SEASON, season_type_all_star=SEASON_TYPE,
                  date_to_nullable=nba_date(AS_OF), timeout=timeout)
    return {
        "player_totals": lambda: leaguedashplayerstats.LeagueDashPlayerStats(
            measure_type_detailed_defense="Base", per_mode_detailed="Totals", **common),
        "player_advanced": lambda: leaguedashplayerstats.LeagueDashPlayerStats(
            measure_type_detailed_defense="Advanced", per_mode_detailed="PerGame", **common),
        "team_totals": lambda: leaguedashteamstats.LeagueDashTeamStats(
            measure_type_detailed_defense="Base", per_mode_detailed="Totals", **common),
    }


def raw_folder(stamp: str) -> Path:
    return RAW_DIR / SEASON / "deadline" / stamp


def fetch_raw(timeout: int = 60, pause: float = 1.0,
              today: str | None = None) -> tuple[dict[str, pd.DataFrame], Path]:
    """Download all three tables; write nothing unless all arrive."""
    stamp = today or date.today().isoformat()
    retrieved_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    frames, bodies, details = {}, {}, {}
    for i, (name, req) in enumerate(_requests(timeout).items()):
        if i:
            time.sleep(pause)
        print(f"Fetching {name} ({SEASON}, through {AS_OF})...")
        ep = _call_with_retries(req, name)
        df = ep.get_data_frames()[0]
        frames[name], bodies[name] = df, ep.nba_response.get_response()
        details[name] = {"endpoint": ep.endpoint, "parameters": dict(ep.parameters),
                         "rows": int(len(df)), "columns": list(map(str, df.columns))}
        print(f"  received {len(df)} rows")
    check_columns(frames)
    folder, n = raw_folder(stamp), 1
    while folder.exists():
        n += 1
        folder = raw_folder(f"{stamp}_{n}")
    folder.mkdir(parents=True)
    for name, df in frames.items():
        (folder / f"{name}.response.json").write_text(bodies[name], encoding="utf-8")
        df.to_csv(folder / f"{name}.csv", index=False)
    (folder / MANIFEST).write_text(json.dumps({
        "retrieved_at": retrieved_at, "retrieved_date": stamp, "season": SEASON,
        "season_type": SEASON_TYPE, "as_of": AS_OF, "source": SOURCE_LABEL,
        "nba_api_version": _pkg_version("nba_api"), "tables": details}, indent=2),
        encoding="utf-8")
    return frames, folder


def latest_raw_folder() -> Path:
    base = RAW_DIR / SEASON / "deadline"
    ok = sorted(p for p in base.glob("*") if p.is_dir() and (p / MANIFEST).exists()
                and all((p / f"{t}.csv").exists() for t in TABLES)) if base.exists() else []
    if not ok:
        raise FileNotFoundError(f"No complete download under {base}. Run without --from-raw.")
    return ok[-1]


def load_raw(folder: Path) -> dict[str, pd.DataFrame]:
    return {t: pd.read_csv(folder / f"{t}.csv") for t in TABLES}


# --- transform (pure) -----------------------------------------------------------------------

def check_columns(frames: dict[str, pd.DataFrame]) -> None:
    probs = []
    for t in TABLES:
        if t not in frames:
            probs.append(f"{t}: missing")
            continue
        miss = [c for c in REQUIRED[t] if c not in frames[t].columns]
        if miss:
            probs.append(f"{t}: missing {miss}; got {list(frames[t].columns)}")
    if probs:
        raise ValueError("Unexpected NBA.com schema:\n  " + "\n  ".join(probs))


def transform_players(totals: pd.DataFrame, advanced: pd.DataFrame) -> pd.DataFrame:
    df = totals.rename(columns={"PLAYER_ID": "player_id", "PLAYER_NAME": "player_name",
                                "TEAM_ID": "team_id", "TEAM_ABBREVIATION": "team",
                                "AGE": "age", "GP": "games", "MIN": "minutes"})
    df = df[["player_id", "player_name", "team_id", "team", "age", "games", "minutes"]].copy()
    if df["player_id"].duplicated().any():
        raise ValueError("player_totals lists a player more than once")
    adv = advanced.rename(columns={"PLAYER_ID": "player_id", "USG_PCT": "usg_pct",
                                   "TS_PCT": "ts_pct", "PIE": "pie"})
    df = df.merge(adv[["player_id", "usg_pct", "ts_pct", "pie"]], on="player_id", how="left")
    g = pd.to_numeric(df["games"], errors="coerce")
    df["mpg"] = (pd.to_numeric(df["minutes"], errors="coerce") / g).where(g > 0)
    df["season"], df["as_of"] = SEASON, AS_OF
    return df.sort_values("player_id").reset_index(drop=True)


def transform_teams(totals: pd.DataFrame) -> pd.DataFrame:
    from nba_api.stats.static import teams as static_teams   # offline lookup, no request
    abbr = {t["id"]: t["abbreviation"] for t in static_teams.get_teams()}
    df = pd.DataFrame({
        "team_id": pd.to_numeric(totals["TEAM_ID"]).astype("int64"),
        "team_name": totals["TEAM_NAME"], "games": totals["GP"],
        "wins": totals["W"], "losses": totals["L"],
    })
    df["team"] = df["team_id"].map(abbr)
    df["win_pct"] = df["wins"] / df["games"]
    df["point_diff_per_game"] = pd.to_numeric(totals["PLUS_MINUS"]) / df["games"]
    if len(df) != 30 or df["team_id"].duplicated().any() or df["team"].isna().any():
        raise ValueError(f"Expected 30 distinct known teams, got {len(df)}")
    df["league_rank"] = df["win_pct"].rank(ascending=False, method="min").astype(int)
    df["season"], df["as_of"] = SEASON, AS_OF
    return df.sort_values("league_rank").reset_index(drop=True)


def players_path() -> Path:
    return PROCESSED_DIR / f"deadline_players_{SEASON}.csv"


def teams_path() -> Path:
    return PROCESSED_DIR / f"deadline_teams_{SEASON}.csv"


def build(frames: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame]:
    check_columns(frames)
    players = transform_players(frames["player_totals"], frames["player_advanced"])
    teams = transform_teams(frames["team_totals"])
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    players.to_csv(players_path(), index=False)
    teams.to_csv(teams_path(), index=False)
    print(f"Players: {len(players)}   Teams: {len(teams)}   (games through {AS_OF})")
    for p in (players_path(), teams_path()):
        print(f"Wrote {p.relative_to(PROJECT_ROOT)}")
    return players, teams


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--from-raw", action="store_true", help="rebuild from newest download")
    args = ap.parse_args(argv)
    if args.from_raw:
        frames = load_raw(latest_raw_folder())
    else:
        frames, folder = fetch_raw()
        print(f"Saved raw download to {folder.relative_to(PROJECT_ROOT)}")
    build(frames)


if __name__ == "__main__":
    main()
