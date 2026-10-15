"""Fetch league-wide player stats and OKC's roster from NBA.com via nba_api.

Two layers, kept apart on purpose:

* **Fetch** (network): calls NBA.com once per endpoint and, only after every
  required table has arrived, saves to ``data/raw/<season>/``, per table:

  - ``<table>.response.json``: the response body exactly as NBA.com sent it.
  - ``<table>.csv``: the table exactly as nba_api parsed it, with no columns
    added or changed.

  Retrieval details (time, season, request parameters, row counts, nba_api
  version) go in a separate ``manifest.json``, never into the data files.
  Raw files saved before this change carry a ``retrieved_date`` column and no
  manifest; they still rebuild with ``--from-raw``.
* **Transform** (pure pandas): turns the raw files into one tidy
  ``data/processed/league_players_<season>.csv``. Fully unit-tested, and
  re-runnable offline with ``--from-raw``.

Usage (from the project folder, venv active):

    python -m src.data_ingestion --season 2025-26 --roster-season 2026-27
    python -m src.data_ingestion --season 2025-26 --from-raw   # no network
"""
from __future__ import annotations

import argparse
import json
import re
import time
from datetime import date, datetime, timezone
from importlib.metadata import version as _pkg_version
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

OKC_TEAM_ID = 1610612760  # confirmed via nba_api.stats.static.teams
SOURCE_LABEL = "NBA.com stats via nba_api"

# raw file name -> (columns we need, columns that may legitimately be absent)
RAW_FILES = {
    "totals": ["PLAYER_ID", "PLAYER_NAME", "TEAM_ID", "TEAM_ABBREVIATION", "AGE", "GP",
               "MIN", "FG3A", "FG3_PCT", "FTA", "FT_PCT"],
    "per100": ["PLAYER_ID", "FG3A", "STL", "BLK"],
    "advanced": ["PLAYER_ID", "AST_PCT", "TM_TOV_PCT", "TS_PCT", "USG_PCT", "OREB_PCT",
                 "DREB_PCT", "PIE"],
    "player_index": ["PERSON_ID", "POSITION", "HEIGHT"],
    "defense": ["CLOSE_DEF_PERSON_ID", "D_FGA", "PCT_PLUSMINUS"],
}
OPTIONAL_RAW = {"defense"}  # tracking data; the model works without it
MANIFEST = "manifest.json"


# ======================================================================
# Fetch layer
# ======================================================================
def _call_with_retries(make_request, label: str, retries: int = 3, pause: float = 2.0):
    """Call an nba_api endpoint with simple backoff. NBA.com is often slow."""
    last_err = None
    for attempt in range(1, retries + 1):
        try:
            return make_request()
        except Exception as err:  # network errors come in many types
            last_err = err
            print(f"  {label}: attempt {attempt} failed ({type(err).__name__}: {err})")
            time.sleep(pause * attempt)
    raise RuntimeError(f"{label} failed after {retries} attempts: {last_err}")


def fetch_raw(season: str, timeout: int = 60,
              pause: float = 1.0) -> tuple[dict[str, pd.DataFrame], dict]:
    """Download every raw table for one season and save unmodified copies under data/raw/.

    Nothing is written until every required table has arrived, so a failed run leaves
    the previous raw files as they were. Returns (tables, manifest).
    """
    from nba_api.stats.endpoints import (leaguedashplayerstats, leaguedashptdefend,
                                         playerindex)

    requests = {
        "totals": lambda: leaguedashplayerstats.LeagueDashPlayerStats(
            season=season, measure_type_detailed_defense="Base",
            per_mode_detailed="Totals", timeout=timeout),
        "per100": lambda: leaguedashplayerstats.LeagueDashPlayerStats(
            season=season, measure_type_detailed_defense="Base",
            per_mode_detailed="Per100Possessions", timeout=timeout),
        "advanced": lambda: leaguedashplayerstats.LeagueDashPlayerStats(
            season=season, measure_type_detailed_defense="Advanced",
            per_mode_detailed="Totals", timeout=timeout),
        "player_index": lambda: playerindex.PlayerIndex(season=season, timeout=timeout),
        "defense": lambda: leaguedashptdefend.LeagueDashPtDefend(
            season=season, defense_category="Overall", per_mode_simple="Totals",
            timeout=timeout),
    }
    stamp = date.today().isoformat()
    retrieved_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    frames: dict[str, pd.DataFrame] = {}
    bodies: dict[str, str] = {}
    details: dict[str, dict] = {}
    skipped: list[str] = []
    for i, (name, req) in enumerate(requests.items()):
        if i:
            time.sleep(pause)  # be polite to NBA.com
        print(f"Fetching {name} ({season})...")
        try:
            endpoint = _call_with_retries(req, name)
        except RuntimeError as err:
            if name in OPTIONAL_RAW:
                print(f"  Skipping optional table {name}: {err}")
                skipped.append(name)
                continue
            raise
        df = endpoint.get_data_frames()[0]
        frames[name] = df
        bodies[name] = endpoint.nba_response.get_response()
        details[name] = {"endpoint": endpoint.endpoint,
                         "parameters": dict(endpoint.parameters),
                         "rows": int(len(df)), "columns": list(map(str, df.columns)),
                         "files": [f"{name}.response.json", f"{name}.csv"]}
        print(f"  received {len(df)} rows")

    out_dir = RAW_DIR / season
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, df in frames.items():
        (out_dir / f"{name}.response.json").write_text(bodies[name], encoding="utf-8")
        df.to_csv(out_dir / f"{name}.csv", index=False)
    manifest = {"retrieved_at": retrieved_at, "retrieved_date": stamp, "season": season,
                "source": SOURCE_LABEL, "nba_api_version": _pkg_version("nba_api"),
                "tables": details, "skipped_optional": skipped}
    (out_dir / MANIFEST).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Saved raw download to data/raw/{season}/")
    return frames, manifest


def read_manifest(season: str) -> dict:
    """The raw folder's manifest, or {} for raw files saved before manifests existed."""
    path = RAW_DIR / season / MANIFEST
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def load_raw(season: str) -> dict[str, pd.DataFrame]:
    """Read previously saved raw tables (for offline rebuilds).

    With a manifest, only the tables that download actually contained are loaded, so a
    leftover file from an older download (e.g. a skipped optional table) is ignored.
    """
    folder = RAW_DIR / season
    listed = read_manifest(season).get("tables")
    frames = {}
    for name in RAW_FILES:
        path = folder / f"{name}.csv"
        if path.exists() and (listed is None or name in listed):
            frames[name] = pd.read_csv(path)
        elif name not in OPTIONAL_RAW:
            raise FileNotFoundError(f"Missing raw file {path}. Run without --from-raw first.")
    return frames


def fetch_roster(season: str, team_id: int = OKC_TEAM_ID, timeout: int = 60) -> pd.DataFrame:
    """Download a team's current roster and save it under data/processed/."""
    from nba_api.stats.endpoints import commonteamroster

    print(f"Fetching roster for team {team_id} ({season})...")
    resp = _call_with_retries(
        lambda: commonteamroster.CommonTeamRoster(team_id=team_id, season=season,
                                                  timeout=timeout), "roster")
    roster = transform_roster(resp.get_data_frames()[0], season)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    roster.to_csv(PROCESSED_DIR / "okc_roster.csv", index=False)
    print(f"  saved {len(roster)} players")
    return roster


# ======================================================================
# Transform layer (pure functions — no network)
# ======================================================================
def check_columns(frames: dict[str, pd.DataFrame]) -> None:
    """Fail loudly, naming the missing columns, if NBA.com changed its schema."""
    problems = []
    for name, cols in RAW_FILES.items():
        if name not in frames:
            continue
        missing = [c for c in cols if c not in frames[name].columns]
        if missing:
            problems.append(f"{name}: missing {missing}; got {list(frames[name].columns)[:25]}")
    if problems:
        raise ValueError("Unexpected NBA.com schema:\n  " + "\n  ".join(problems))


def to_percent_points(series: pd.Series) -> pd.Series:
    """Express a rate in percentage points (24.5, not 0.245).

    NBA.com returns some rates as fractions and some as percentages, and has
    changed this before, so we detect the scale instead of assuming it.
    """
    s = pd.to_numeric(series, errors="coerce").astype(float)
    if s.dropna().empty:
        return s
    return s * 100 if s.abs().max() <= 1.5 else s


def _check_range(s: pd.Series, name: str, upper: float) -> None:
    bad = (s < 0) | (s > upper)
    if bad.any():
        raise ValueError(
            f"{name}: {int(bad.sum())} value(s) outside 0-{upper:g} (range {s.min():g} to "
            f"{s.max():g}). The scale is unclear, so nothing was written. Check the raw "
            "file before rebuilding.")


def to_fraction(series: pd.Series, name: str = "percentage") -> pd.Series:
    """Express a rate that cannot exceed 1 (FG3%, FT%) as a fraction (0.38, not 38).

    A value above 1 is impossible for such a rate, so it can only mean the column is
    on a 0-100 scale; only then is it divided by 100. Afterwards every value must lie
    in 0-1, otherwise ``ValueError`` is raised instead of guessing.
    """
    s = pd.to_numeric(series, errors="coerce").astype(float)
    if s.max() > 1:                       # NaN-safe: max() skips missing values
        s = s / 100
    _check_range(s, name, 1)
    return s


def ts_fraction(series: pd.Series, name: str = "TS_PCT") -> pd.Series:
    """True shooting % as sent (a fraction). Never rescaled.

    TS% legitimately exceeds 1 in tiny samples (and-ones, free throws only), so its
    scale cannot be inferred from the values. NBA.com sends it as a fraction; anything
    outside 0-1.5 raises ``ValueError`` instead of being rescaled.
    """
    s = pd.to_numeric(series, errors="coerce").astype(float)
    _check_range(s, name, 1.5)
    return s


def height_to_inches(height) -> float:
    """'6-9' -> 81. Returns NaN for anything unparseable."""
    if not isinstance(height, str):
        return np.nan
    m = re.fullmatch(r"\s*(\d+)\s*-\s*(\d+)\s*", height)
    return float(int(m.group(1)) * 12 + int(m.group(2))) if m else np.nan


def role_group_from(position, height_in: float = np.nan) -> str | float:
    """Map NBA.com's listed position to guard / wing / big.

    Assumption: listed positions are coarse, so a plain "F" who is 6'9"+
    is treated as a big. Override per player in the manual candidate file.
    """
    if not isinstance(position, str) or not position.strip():
        return np.nan
    pos = position.strip().upper()
    if pos in {"C", "C-F", "F-C"}:
        return "big"
    if pos == "G":
        return "guard"
    if pos == "F" and not np.isnan(height_in) and height_in >= 81:
        return "big"
    if pos in {"F", "G-F", "F-G"}:
        return "wing"
    return np.nan


def transform_league(frames: dict[str, pd.DataFrame], season: str,
                     retrieved_date: str | None = None) -> pd.DataFrame:
    """Merge raw tables into one row per player in the app's schema.

    Joins are on NBA.com player IDs only — never on names. ``retrieved_date`` comes
    from the raw folder's manifest; raw files saved before manifests existed carry it
    as a column instead. With neither, it is recorded as "unknown".
    """
    check_columns(frames)
    t = frames["totals"]
    df = pd.DataFrame({
        "player_id": t["PLAYER_ID"].astype("int64"),
        "player_name": t["PLAYER_NAME"],
        "team": t["TEAM_ABBREVIATION"],
        "team_id": t["TEAM_ID"],
        "age": pd.to_numeric(t["AGE"], errors="coerce"),
        "games": pd.to_numeric(t["GP"], errors="coerce"),
        "minutes": pd.to_numeric(t["MIN"], errors="coerce"),
        "fg3a": pd.to_numeric(t["FG3A"], errors="coerce"),
        "fg3_pct": to_fraction(t["FG3_PCT"], "FG3_PCT"),
        "fta": pd.to_numeric(t["FTA"], errors="coerce"),
        "ft_pct": to_fraction(t["FT_PCT"], "FT_PCT"),
    })
    # A player who never attempted a 3/FT has no percentage, not 0%.
    df.loc[df["fg3a"].fillna(0) == 0, "fg3_pct"] = np.nan
    df.loc[df["fta"].fillna(0) == 0, "ft_pct"] = np.nan

    p = frames["per100"]
    per100 = pd.DataFrame({"player_id": p["PLAYER_ID"].astype("int64"),
                           "fg3a_per100": p["FG3A"], "stl_per100": p["STL"],
                           "blk_per100": p["BLK"]})

    a = frames["advanced"]
    adv = pd.DataFrame({
        "player_id": a["PLAYER_ID"].astype("int64"),
        "ast_pct": to_percent_points(a["AST_PCT"]),
        "tov_pct": to_percent_points(a["TM_TOV_PCT"]),
        "ts_pct": ts_fraction(a["TS_PCT"]),
        "usg_pct": to_percent_points(a["USG_PCT"]),
        "orb_pct": to_percent_points(a["OREB_PCT"]),
        "drb_pct": to_percent_points(a["DREB_PCT"]),
        "pie": to_percent_points(a["PIE"]),
    })

    pi = frames["player_index"]
    bio = pd.DataFrame({"player_id": pi["PERSON_ID"].astype("int64"),
                        "position": pi["POSITION"], "height": pi["HEIGHT"]})
    bio["role_group"] = [role_group_from(pos, height_to_inches(h))
                         for pos, h in zip(bio["position"], bio["height"])]

    df = (df.merge(per100, on="player_id", how="left")
            .merge(adv, on="player_id", how="left")
            .merge(bio, on="player_id", how="left"))

    if "defense" in frames:
        d = frames["defense"]
        dfn = pd.DataFrame({"player_id": d["CLOSE_DEF_PERSON_ID"].astype("int64"),
                            "d_fga": pd.to_numeric(d["D_FGA"], errors="coerce"),
                            "d_fg_diff": to_percent_points(d["PCT_PLUSMINUS"])})
        df = df.merge(dfn, on="player_id", how="left")
    else:
        df["d_fga"] = np.nan
        df["d_fg_diff"] = np.nan

    df["season"] = season
    df["source"] = SOURCE_LABEL
    if retrieved_date is None and "retrieved_date" in t:      # legacy raw files
        retrieved_date = t["retrieved_date"].iloc[0]
    df["retrieved_date"] = retrieved_date or "unknown"
    df["data_status"] = "OBSERVED"
    return df.drop_duplicates("player_id")


def transform_roster(raw: pd.DataFrame, season: str) -> pd.DataFrame:
    return pd.DataFrame({
        "player_id": raw["PLAYER_ID"].astype("int64"),
        "player_name": raw["PLAYER"],
        "position": raw["POSITION"],
        "height": raw["HEIGHT"],
        "age": raw["AGE"],
        "experience": raw["EXP"],
        "roster_season": season,
        "source": SOURCE_LABEL,
        "retrieved_date": date.today().isoformat(),
    })


def league_path(season: str) -> Path:
    return PROCESSED_DIR / f"league_players_{season}.csv"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--season", default="2025-26", help="Stats season, e.g. 2025-26")
    ap.add_argument("--roster-season", default="2026-27",
                    help="Season for OKC's current roster, e.g. 2026-27")
    ap.add_argument("--from-raw", action="store_true",
                    help="Rebuild from saved raw files without calling NBA.com")
    ap.add_argument("--skip-roster", action="store_true")
    args = ap.parse_args(argv)

    if args.from_raw:
        frames, manifest = load_raw(args.season), read_manifest(args.season)
    else:
        frames, manifest = fetch_raw(args.season)
    try:
        league = transform_league(frames, args.season, manifest.get("retrieved_date"))
    except ValueError as err:
        raise SystemExit(f"\nBuild stopped, league file not written: {err}")
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    league.to_csv(league_path(args.season), index=False)
    print(f"\nWrote {len(league)} players to {league_path(args.season).relative_to(PROJECT_ROOT)}")
    unmapped = league["role_group"].isna().sum()
    if unmapped:
        print(f"Note: {unmapped} players have no position group (missing/unusual position).")
    if league["d_fg_diff"].isna().all():
        print("Note: matchup-defense data unavailable; defense will use steals/blocks only.")

    if not args.from_raw and not args.skip_roster:
        fetch_roster(args.roster_season)


if __name__ == "__main__":
    main()
