"""Fetch NBA.com player-tracking tables (catch-and-shoot, drives, hustle) into separate
derived datasets. Data only: nothing here feeds the fit model, the app or the rankings.

Same two-layer design as ``src/data_ingestion.py``:

* **Fetch** (network): one request per table, explicitly for the regular season. Each
  download goes into its own dated folder, ``data/raw/<season>/tracking/<YYYY-MM-DD>/``,
  so earlier downloads are never overwritten. Per table it stores:

  - ``<table>.response.json``: the response body exactly as NBA.com sent it.
  - ``<table>.csv``: the table exactly as nba_api parsed it, with no columns added
    or changed.

  Retrieval details (time, season, request parameters, row counts, nba_api version)
  go in a separate ``manifest.json``, never into the data files.
* **Transform** (pure pandas, unit-tested): validates the schema, cleans IDs, removes
  duplicate players, keeps missing values as missing, checks percentage scales (only
  rates that cannot exceed 1 are ever rescaled), and writes one derived file per table:
  ``data/processed/tracking_{catch_shoot,drives,hustle}_<season>.csv``.
  These are new files. The existing league, roster and candidate files are untouched.

Usage (from the project folder, venv active):

    python -m src.tracking_ingestion --season 2025-26             # 3 requests
    python -m src.tracking_ingestion --season 2025-26 --from-raw  # no network, newest raw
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

from src.data_ingestion import (PROCESSED_DIR, PROJECT_ROOT, RAW_DIR, SOURCE_LABEL,
                                _call_with_retries, league_path)

SEASON_TYPE = "Regular Season"      # explicit on every request and in every output row

# Columns that must be present. Everything else NBA.com returns passes through as-is.
REQUIRED_COLUMNS = {
    "catch_shoot": ["PLAYER_ID", "PLAYER_NAME", "CATCH_SHOOT_FGA", "CATCH_SHOOT_FG3A",
                    "CATCH_SHOOT_FG3M"],
    "drives": ["PLAYER_ID", "PLAYER_NAME", "DRIVES", "DRIVE_FGA", "DRIVE_PTS"],
    "hustle": ["PLAYER_ID", "PLAYER_NAME", "DEFLECTIONS", "CONTESTED_SHOTS"],
}
TABLES = list(REQUIRED_COLUMNS)

# Percentage column -> attempts column. When attempts are 0 the percentage is undefined
# (missing), never 0%. Only applied when both columns exist.
PCT_ATTEMPTS = {
    "catch_shoot_fg_pct": "catch_shoot_fga",
    "catch_shoot_fg3_pct": "catch_shoot_fg3a",
    "catch_shoot_efg_pct": "catch_shoot_fga",
    "drive_fg_pct": "drive_fga",
    "drive_ft_pct": "drive_fta",
}

# Generic NBA.com column -> project column name. All other columns are lower-cased.
_RENAMES = {"PLAYER_ID": "player_id", "PLAYER_NAME": "player_name", "TEAM_ID": "team_id",
            "TEAM_ABBREVIATION": "team", "GP": "games", "G": "games", "AGE": "age",
            "MIN": "minutes_tracking", "W": "wins", "L": "losses"}
_PCT_RE = re.compile(r"(^pct_|_pct($|_))")

# Rates that cannot exceed 1 (made/attempts, or a share of a total). A value above 1 can
# only mean NBA.com sent the column on a 0-100 scale, so these are the ONLY columns that
# are ever rescaled. After that, every value must lie in 0-1 or the build stops.
BOUNDED_RATES = {
    "catch_shoot_fg_pct", "catch_shoot_fg3_pct", "drive_fg_pct", "drive_ft_pct",
    "pct_loose_balls_recovered_off", "pct_loose_balls_recovered_def",
    "pct_box_outs_off", "pct_box_outs_def", "pct_box_outs_team_reb", "pct_box_outs_reb",
}
# eFG% legitimately reaches 1.5 (every shot a made three), so its scale cannot be inferred.
# It is kept as sent, and a value outside 0-1.5 stops the build.
EFG_RATES = {"catch_shoot_efg_pct": 1.5}
# Every other "*_PCT" column (e.g. DRIVE_PTS_PCT, which reaches 2.0 in 2025-26 data) is a
# ratio whose upper bound is not fixed. Those are kept exactly as NBA.com sends them.


# ======================================================================
# Fetch layer
# ======================================================================
def request_specs(season: str, timeout: int) -> dict[str, tuple[type, dict]]:
    """(endpoint class, keyword arguments) for each table. Season and regular season are
    set explicitly; the library's own defaults (current season, team-level) are never used.
    """
    from nba_api.stats.endpoints import leaguedashptstats, leaguehustlestatsplayer

    def pt(measure):
        return (leaguedashptstats.LeagueDashPtStats,
                {"season": season, "season_type_all_star": SEASON_TYPE,
                 "player_or_team": "Player", "pt_measure_type": measure,
                 "per_mode_simple": "Totals", "timeout": timeout})

    return {
        "catch_shoot": pt("CatchShoot"),
        "drives": pt("Drives"),
        "hustle": (leaguehustlestatsplayer.LeagueHustleStatsPlayer,
                   {"season": season, "season_type_all_star": SEASON_TYPE,
                    "per_mode_time": "Totals", "timeout": timeout}),
    }


def _requests(season: str, timeout: int) -> dict:
    """One zero-argument callable per table that performs the request."""
    return {name: (lambda cls=cls, kw=kw: cls(**kw))
            for name, (cls, kw) in request_specs(season, timeout).items()}


MANIFEST = "manifest.json"


def raw_folder(season: str, stamp: str) -> Path:
    return RAW_DIR / season / "tracking" / stamp


def fetch_tracking_raw(season: str, timeout: int = 60, today: str | None = None,
                       pause: float = 1.0) -> tuple[dict[str, pd.DataFrame], Path]:
    """Download the three tables and save unmodified copies in a new dated raw folder.

    Nothing is written until all three tables have arrived, so a failed run never leaves
    a partial download behind. If a folder for today already exists, a numbered sibling
    is used, so no earlier download is ever overwritten.
    """
    stamp = today or date.today().isoformat()
    retrieved_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    frames, bodies, details = {}, {}, {}
    for i, (name, req) in enumerate(_requests(season, timeout).items()):
        if i:
            time.sleep(pause)  # be polite to NBA.com
        print(f"Fetching tracking table {name} ({season}, {SEASON_TYPE})...")
        endpoint = _call_with_retries(req, name)
        df = endpoint.get_data_frames()[0]
        frames[name] = df
        bodies[name] = endpoint.nba_response.get_response()
        details[name] = {"endpoint": endpoint.endpoint,
                         "parameters": dict(endpoint.parameters),
                         "rows": int(len(df)), "columns": list(map(str, df.columns)),
                         "files": [f"{name}.response.json", f"{name}.csv"]}
        print(f"  received {len(df)} rows")
    folder, n = raw_folder(season, stamp), 1
    while folder.exists():
        n += 1
        folder = raw_folder(season, f"{stamp}_{n}")
    folder.mkdir(parents=True)
    for name, df in frames.items():
        (folder / f"{name}.response.json").write_text(bodies[name], encoding="utf-8")
        df.to_csv(folder / f"{name}.csv", index=False)
    manifest = {"retrieved_at": retrieved_at, "retrieved_date": stamp, "season": season,
                "season_type": SEASON_TYPE, "source": SOURCE_LABEL,
                "nba_api_version": _pkg_version("nba_api"), "tables": details}
    (folder / MANIFEST).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Saved raw download to {_rel(folder)}")
    return frames, folder


def _is_complete(folder: Path) -> bool:
    return (folder / MANIFEST).exists() and all((folder / f"{t}.csv").exists()
                                                for t in TABLES)


def latest_raw_folder(season: str) -> Path:
    """Newest complete dated download for a season (by folder name).

    Folders missing the manifest or any of the three tables are skipped.
    """
    base = RAW_DIR / season / "tracking"
    folders = sorted(p for p in base.glob("*") if p.is_dir() and _is_complete(p)
                     ) if base.exists() else []
    if not folders:
        raise FileNotFoundError(f"No tracking downloads under {base}. Run without --from-raw.")
    return folders[-1]


def load_tracking_raw(folder: Path) -> tuple[dict[str, pd.DataFrame], dict]:
    """Read a saved download: the three tables plus its manifest (empty dict if absent)."""
    missing = [t for t in TABLES if not (folder / f"{t}.csv").exists()]
    if missing:
        raise FileNotFoundError(f"{folder} is missing {missing}.")
    manifest_file = folder / MANIFEST
    manifest = (json.loads(manifest_file.read_text(encoding="utf-8"))
                if manifest_file.exists() else {})
    return {t: pd.read_csv(folder / f"{t}.csv") for t in TABLES}, manifest


# ======================================================================
# Transform layer (pure functions, no network)
# ======================================================================
def check_tracking_columns(frames: dict[str, pd.DataFrame],
                           tables: list[str] | None = None) -> None:
    """Fail loudly, naming missing and actual columns, if NBA.com changed its schema.

    Checks every table in ``tables`` (default: all three).
    """
    problems = []
    for name in tables or TABLES:
        if name not in frames:
            problems.append(f"{name}: table missing")
            continue
        missing = [c for c in REQUIRED_COLUMNS[name] if c not in frames[name].columns]
        if missing:
            problems.append(f"{name}: missing {missing}; got {list(frames[name].columns)}")
    if problems:
        raise ValueError("Unexpected NBA.com tracking schema:\n  " + "\n  ".join(problems))


def _normalize_ids(series: pd.Series) -> pd.Series:
    """Whole positive numbers as Int64; anything else becomes missing."""
    num = pd.to_numeric(series, errors="coerce")
    valid = num.notna() & (num > 0) & (num == np.floor(num))
    return num.where(valid).astype("Int64")


def transform_tracking(raw: pd.DataFrame, table: str, season: str,
                       retrieved_date: str | None = None) -> tuple[pd.DataFrame, list[str]]:
    """Clean one raw tracking table. Returns (derived table, list of data issues).

    ``retrieved_date`` comes from the download's manifest (raw tables carry no metadata);
    it is recorded as "unknown" when not supplied.

    * Rows without a valid player ID are dropped and reported (they can't be joined).
    * Exact duplicate rows are collapsed. A player listed twice with different numbers
      keeps the row with the most tracked minutes (or games), and is reported.
    * Missing values stay missing. Counts are never filled with 0, and a percentage
      with 0 attempts becomes missing rather than 0%.
    * Percentage scales are checked, never guessed column-wide. Only rates that cannot
      exceed 1 (``BOUNDED_RATES``) are converted from 0-100 when needed; eFG% must lie
      in 0-1.5; other ratios are kept exactly as sent. A value that breaks these bounds
      raises ``ValueError``.
    """
    check_tracking_columns({table: raw}, tables=[table])
    issues: list[str] = []
    df = raw.copy()
    stamp = retrieved_date or "unknown"
    df = df.rename(columns={c: _RENAMES.get(c, c.lower()) for c in df.columns})

    ids = _normalize_ids(df["player_id"])
    bad = ids.isna()
    if bad.any():
        issues.append(f"{table}: dropped {int(bad.sum())} row(s) without a valid player ID: "
                      + ", ".join(map(str, df.loc[bad, "player_name"].tolist()[:5])))
    df = df.loc[~bad].assign(player_id=ids[~bad].astype("int64"))

    before = len(df)
    df = df.drop_duplicates()
    if len(df) < before:
        issues.append(f"{table}: removed {before - len(df)} exact duplicate row(s).")
    dup_ids = df.loc[df["player_id"].duplicated(keep=False), "player_id"].unique()
    if len(dup_ids):
        size_col = next((c for c in ("minutes_tracking", "games") if c in df.columns), None)
        order = (pd.to_numeric(df[size_col], errors="coerce").fillna(-1) if size_col
                 else pd.Series(0, index=df.index))
        df = (df.assign(_order=order).sort_values("_order", ascending=False, kind="stable")
                .drop_duplicates("player_id").drop(columns="_order"))
        issues.append(f"{table}: {len(dup_ids)} player ID(s) listed more than once with "
                      f"different values; kept the row with the most "
                      f"{size_col or 'data'}: {', '.join(map(str, dup_ids[:5]))}")

    for col in df.columns:
        if col in BOUNDED_RATES:
            df[col] = _bounded_rate(df[col], table, col)
        elif col in EFG_RATES:
            _check_range(df[col], table, col, EFG_RATES[col])
    for pct, att in PCT_ATTEMPTS.items():
        if pct in df.columns and att in df.columns:
            zero = pd.to_numeric(df[att], errors="coerce") == 0
            df.loc[zero, pct] = np.nan

    df = df.sort_values("player_id").reset_index(drop=True)
    df["season"] = season
    df["season_type"] = SEASON_TYPE
    df["source"] = f"{SOURCE_LABEL} (player tracking: {table})"
    df["retrieved_date"] = stamp
    df["data_status"] = "OBSERVED"
    return df, issues


def _check_range(s: pd.Series, table: str, col: str, upper: float) -> None:
    v = pd.to_numeric(s, errors="coerce")
    bad = (v < 0) | (v > upper)
    if bad.any():
        raise ValueError(
            f"{table}: column {col} has {int(bad.sum())} value(s) outside 0-{upper:g} "
            f"(range {v.min():g} to {v.max():g}). The scale is unclear, so nothing was "
            "written. Check the raw file before rebuilding.")


def _bounded_rate(s: pd.Series, table: str, col: str) -> pd.Series:
    """A rate that cannot exceed 1: convert from 0-100 if needed, then require 0-1."""
    v = pd.to_numeric(s, errors="coerce").astype(float)
    if v.max() > 1:                       # NaN-safe: max() skips missing values
        v = v / 100
    _check_range(v, table, col, 1)
    return v


def validate_join(tracking: pd.DataFrame, league: pd.DataFrame,
                  min_minutes: float = 500) -> dict:
    """How well a derived tracking table joins to the league file by player ID.

    Reports how many tracking players exist in the league file, and what share of the
    league's ``min_minutes``+ players have a tracking row.
    """
    t_ids = set(_normalize_ids(tracking["player_id"]).dropna().astype("int64"))
    l_ids = set(_normalize_ids(league["player_id"]).dropna().astype("int64"))
    rotation = set(_normalize_ids(league.loc[pd.to_numeric(league["minutes"], errors="coerce")
                                             >= min_minutes, "player_id"])
                   .dropna().astype("int64"))
    unmatched = sorted(t_ids - l_ids)
    rotation_missing = sorted(rotation - t_ids)
    return {
        "tracking_players": len(t_ids),
        "matched_to_league": len(t_ids & l_ids),
        "unmatched_ids": unmatched,
        "rotation_players": len(rotation),
        "rotation_covered": len(rotation & t_ids),
        "rotation_missing_ids": rotation_missing,
    }


def _rel(path: Path) -> Path:
    """Path relative to the project when possible (for readable messages)."""
    try:
        return path.relative_to(PROJECT_ROOT)
    except ValueError:
        return path


def derived_path(table: str, season: str) -> Path:
    return PROCESSED_DIR / f"tracking_{table}_{season}.csv"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--season", default="2025-26", help="Stats season, e.g. 2025-26")
    ap.add_argument("--from-raw", nargs="?", const="latest", metavar="FOLDER",
                    help="Rebuild from a saved download without calling NBA.com "
                         "(default: newest folder)")
    ap.add_argument("--timeout", type=int, default=60)
    args = ap.parse_args(argv)

    if args.from_raw:
        folder = (latest_raw_folder(args.season) if args.from_raw == "latest"
                  else Path(args.from_raw))
        print(f"Rebuilding from {_rel(folder)}")
    else:
        try:
            _, folder = fetch_tracking_raw(args.season, timeout=args.timeout)
        except RuntimeError as err:
            raise SystemExit(f"\nDownload failed, nothing was saved: {err}")
    # Always build from the files on disk, so a fresh download and a rebuild are identical.
    frames, manifest = load_tracking_raw(folder)
    retrieved = manifest.get("retrieved_date")
    if not retrieved:
        print("  ! no manifest.json in this folder; retrieved_date will be 'unknown'")
    if manifest.get("season") not in (None, args.season):
        raise SystemExit(f"Folder holds season {manifest['season']}, not {args.season}.")

    check_tracking_columns(frames)          # all three valid before writing anything
    try:                                    # transform all three before writing any file
        built = {t: transform_tracking(frames[t], t, args.season, retrieved) for t in TABLES}
    except ValueError as err:
        raise SystemExit(f"\nBuild stopped, no derived files written: {err}")
    league = (pd.read_csv(league_path(args.season)) if league_path(args.season).exists()
              else None)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    for table in TABLES:
        derived, issues = built[table]
        out = derived_path(table, args.season)
        derived.to_csv(out, index=False)
        print(f"\nWrote {len(derived)} players to {_rel(out)}")
        for i in issues:
            print(f"  ! {i}")
        if league is not None:
            j = validate_join(derived, league)
            print(f"  joins: {j['matched_to_league']}/{j['tracking_players']} tracking players "
                  f"found in the league file; {j['rotation_covered']}/{j['rotation_players']} "
                  "players with 500+ min have a tracking row")
            if j["unmatched_ids"]:
                print(f"  ! not in league file: {j['unmatched_ids'][:10]}")
        else:
            print("  (league file not found; join check skipped)")


if __name__ == "__main__":
    main()
