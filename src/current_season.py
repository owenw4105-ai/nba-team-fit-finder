"""2026-27 season-to-date player minutes and team standings from NBA.com (data only).

Two requests (approved by Owen 2026-12-06):

* ``player_totals``: ``LeagueDashPlayerStats`` (Base, Totals, Regular Season): games and
  minutes so far for every player who has played. Used to spot players whose minutes have
  dropped versus last season, and to give NBA.com IDs to this season's rookies.
* ``standings``: ``LeagueStandingsV3`` (Regular Season): wins, losses, rank. Used to sort
  teams into buyers / middle / sellers.

Same design as the other downloads: each download goes into its own dated folder
``data/raw/<season>/current/<YYYY-MM-DD>/`` (never overwritten) with the response exactly
as NBA.com sent it, the table exactly as nba_api parsed it, and a ``manifest.json``.
Derived files:

* ``data/processed/players_<season>_to_date.csv``
* ``data/processed/standings_<season>.csv`` (with the Spotrac team slug, so it joins to
  ``team_cap_<season>.csv``)

Usage (venv active):

    python -m src.current_season --season 2026-27             # 2 requests to NBA.com
    python -m src.current_season --season 2026-27 --from-raw  # rebuild, no network
"""
from __future__ import annotations

import argparse
import json
import re
import time
from datetime import date, datetime, timezone
from importlib.metadata import version as _pkg_version
from pathlib import Path

import pandas as pd

from src.data_ingestion import (PROCESSED_DIR, PROJECT_ROOT, RAW_DIR, SOURCE_LABEL,
                                _call_with_retries)

SEASON_TYPE = "Regular Season"
MANIFEST = "manifest.json"
TABLES = ["player_totals", "standings"]
REQUIRED = {
    "player_totals": ["PLAYER_ID", "PLAYER_NAME", "TEAM_ID", "TEAM_ABBREVIATION", "AGE",
                      "GP", "MIN"],
    "standings": ["TeamID", "TeamCity", "TeamName", "Conference", "WINS", "LOSSES",
                  "WinPCT", "PlayoffRank"],
}
# Extra standings columns kept for the app's reference strip (h1). Not required: a download
# without them still builds, with the columns left empty.
STANDINGS_EXTRAS = {"home": "HOME", "road": "ROAD", "l10": "L10", "streak": "strCurrentStreak",
                    "games_back": "ConferenceGamesBack", "ppg": "PointsPG",
                    "opp_ppg": "OppPointsPG"}


# --- fetch (network) ------------------------------------------------------------------------

def _requests(season: str, timeout: int) -> dict:
    from nba_api.stats.endpoints import leaguedashplayerstats, leaguestandingsv3
    return {
        "player_totals": lambda: leaguedashplayerstats.LeagueDashPlayerStats(
            season=season, season_type_all_star=SEASON_TYPE,
            measure_type_detailed_defense="Base", per_mode_detailed="Totals",
            timeout=timeout),
        "standings": lambda: leaguestandingsv3.LeagueStandingsV3(
            season=season, season_type=SEASON_TYPE, timeout=timeout),
    }


def raw_folder(season: str, stamp: str) -> Path:
    return RAW_DIR / season / "current" / stamp


def fetch_raw(season: str, timeout: int = 60, pause: float = 1.0,
              today: str | None = None) -> tuple[dict[str, pd.DataFrame], Path]:
    """Download both tables; write nothing unless both arrive."""
    stamp = today or date.today().isoformat()
    retrieved_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    frames, bodies, details = {}, {}, {}
    for i, (name, req) in enumerate(_requests(season, timeout).items()):
        if i:
            time.sleep(pause)
        print(f"Fetching {name} ({season}, {SEASON_TYPE})...")
        ep = _call_with_retries(req, name)
        df = ep.get_data_frames()[0]
        frames[name], bodies[name] = df, ep.nba_response.get_response()
        details[name] = {"endpoint": ep.endpoint, "parameters": dict(ep.parameters),
                         "rows": int(len(df)), "columns": list(map(str, df.columns))}
        print(f"  received {len(df)} rows")
    check_columns(frames)
    folder, n = raw_folder(season, stamp), 1
    while folder.exists():
        n += 1
        folder = raw_folder(season, f"{stamp}_{n}")
    folder.mkdir(parents=True)
    for name, df in frames.items():
        (folder / f"{name}.response.json").write_text(bodies[name], encoding="utf-8")
        df.to_csv(folder / f"{name}.csv", index=False)
    (folder / MANIFEST).write_text(json.dumps({
        "retrieved_at": retrieved_at, "retrieved_date": stamp, "season": season,
        "season_type": SEASON_TYPE, "source": SOURCE_LABEL,
        "nba_api_version": _pkg_version("nba_api"), "tables": details}, indent=2),
        encoding="utf-8")
    return frames, folder


def latest_raw_folder(season: str) -> Path:
    base = RAW_DIR / season / "current"
    ok = sorted(p for p in base.glob("*") if p.is_dir() and (p / MANIFEST).exists()
                and all((p / f"{t}.csv").exists() for t in TABLES)) if base.exists() else []
    if not ok:
        raise FileNotFoundError(f"No complete download under {base}. Run without --from-raw.")
    return ok[-1]


def load_raw(folder: Path) -> tuple[dict[str, pd.DataFrame], dict]:
    return ({t: pd.read_csv(folder / f"{t}.csv") for t in TABLES},
            json.loads((folder / MANIFEST).read_text(encoding="utf-8")))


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


def spotrac_slug(city: str, name: str) -> str:
    """'Oklahoma City' + 'Thunder' -> 'oklahoma-city-thunder' (Spotrac's URL slug)."""
    return re.sub(r"[^a-z0-9]+", "-", f"{city} {name}".lower()).strip("-")


def transform_players(raw: pd.DataFrame, season: str, as_of: str) -> pd.DataFrame:
    df = raw.rename(columns={"PLAYER_ID": "player_id", "PLAYER_NAME": "player_name",
                             "TEAM_ID": "team_id", "TEAM_ABBREVIATION": "team",
                             "AGE": "age", "GP": "games", "MIN": "minutes"})
    df = df[["player_id", "player_name", "team_id", "team", "age", "games", "minutes"]].copy()
    df["player_id"] = pd.to_numeric(df["player_id"], errors="coerce")
    df = df.dropna(subset=["player_id"]).astype({"player_id": "int64"})
    if df["player_id"].duplicated().any():
        raise ValueError("player_totals lists a player more than once: "
                         f"{df.loc[df['player_id'].duplicated(), 'player_name'].tolist()[:5]}")
    g = pd.to_numeric(df["games"], errors="coerce")
    df["mpg"] = (pd.to_numeric(df["minutes"], errors="coerce") / g).where(g > 0)
    df["season"], df["as_of"] = season, as_of
    return df.sort_values("player_id").reset_index(drop=True)


def transform_standings(raw: pd.DataFrame, season: str, as_of: str) -> pd.DataFrame:
    df = pd.DataFrame({
        "team_id": pd.to_numeric(raw["TeamID"]).astype("int64"),
        "team_city": raw["TeamCity"], "team_name": raw["TeamName"],
        "conference": raw["Conference"], "wins": raw["WINS"], "losses": raw["LOSSES"],
        "win_pct": raw["WinPCT"], "conference_rank": raw["PlayoffRank"],
    })
    for col, src in STANDINGS_EXTRAS.items():   # optional: older downloads may lack them
        df[col] = raw[src] if src in raw else pd.NA
    df["diff"] = (pd.to_numeric(df["ppg"], errors="coerce")
                  - pd.to_numeric(df["opp_ppg"], errors="coerce")).round(1)
    df["team_slug"] = [spotrac_slug(c, n) for c, n in zip(df["team_city"], df["team_name"])]
    if len(df) != 30 or df["team_id"].duplicated().any():
        raise ValueError(f"Expected 30 distinct teams in standings, got {len(df)}")
    df["season"], df["as_of"] = season, as_of
    return df.sort_values(["conference", "conference_rank"]).reset_index(drop=True)


def players_path(season: str) -> Path:
    return PROCESSED_DIR / f"players_{season}_to_date.csv"


def standings_path(season: str) -> Path:
    return PROCESSED_DIR / f"standings_{season}.csv"


def build(frames: dict[str, pd.DataFrame], season: str, as_of: str) -> None:
    check_columns(frames)
    players = transform_players(frames["player_totals"], season, as_of)
    standings = transform_standings(frames["standings"], season, as_of)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    players.to_csv(players_path(season), index=False)
    standings.to_csv(standings_path(season), index=False)
    team_cap = PROCESSED_DIR / f"team_cap_{season}.csv"
    if team_cap.exists():
        missing = set(standings["team_slug"]) - set(pd.read_csv(team_cap)["team_slug"])
        if missing:
            print(f"WARNING: standings teams with no Spotrac page: {sorted(missing)}")
    print(f"Players: {len(players)} (as of {as_of})   Teams: {len(standings)}")
    for p in (players_path(season), standings_path(season)):
        print(f"Wrote {p.relative_to(PROJECT_ROOT)}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--season", default="2026-27")
    ap.add_argument("--from-raw", action="store_true", help="rebuild from newest download")
    args = ap.parse_args(argv)
    if args.from_raw:
        frames, manifest = load_raw(latest_raw_folder(args.season))
    else:
        frames, folder = fetch_raw(args.season)
        manifest = json.loads((folder / MANIFEST).read_text(encoding="utf-8"))
        print(f"Saved raw download to {folder.relative_to(PROJECT_ROOT)}")
    build(frames, args.season, manifest["retrieved_date"])


if __name__ == "__main__":
    main()
