"""Fetch NBA.com season defensive matchups (who guarded whom) into a local derived dataset.
Data only: nothing here feeds the fit model, the app or the rankings.

Design decisions come from the Step 2b probe of 2025-26 (two live requests, 2026-10-15):

* **One league-wide request** (``LeagueSeasonMatchups`` with every player/team filter
  blank) returned 147,805 rows, 20.9 MB, in about 12 s. It has exactly one row per
  defender + offensive player. A traded defender's teams are combined into that one row
  (the ``DefTeamID`` filter returns only the part played for that team), and the
  response has no team columns.
* ``MATCHUP_TIME_SEC`` is the reliable time value. ``MATCHUP_MIN`` is display text
  derived from it, rounded to the nearest second, and NBA.com sometimes writes a
  rounded-up minute as ``8:60`` instead of ``9:00``.
* ``HELP_BLK``, ``HELP_FGM``, ``HELP_FGA`` and ``HELP_FG_PERC`` were 0 on every row: the
  endpoint does not fill them in. They are left out of the derived file, and any
  non-zero value stops the build for review.
* Matchup FG% and 3P% are fractions that recompute from makes/attempts within 3-decimal
  rounding. With 0 attempts NBA.com sends 0.0; the derived file uses a blank instead.

Layers, following ``src/tracking_ingestion.py``:

* **Fetch** (network): one request, retried with backoff. Saved only after it succeeds,
  in a new dated folder ``data/raw/<season>/matchups/<YYYY-MM-DD>/`` (never overwritten):
  ``league.response.json`` (body exactly as sent), ``league.csv`` (table exactly as
  parsed) and ``manifest.json`` (written last; a folder without it is incomplete).
* **Validate + transform** (pure pandas, offline-tested): every check runs before
  anything is written; a failed check stops the build and lists examples. Output:
  ``data/processed/matchups_<season>.csv``, one row per defender + offensive player.
  It is kept local (gitignored) for now.

Usage (from the project folder, venv active):

    python -m src.matchup_ingestion --season 2025-26             # 1 request (~20 MB)
    python -m src.matchup_ingestion --season 2025-26 --from-raw  # no network, newest raw
"""
from __future__ import annotations

import argparse
import json
import re
from datetime import date, datetime, timezone
from importlib.metadata import version as _pkg_version
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_ingestion import (PROCESSED_DIR, PROJECT_ROOT, RAW_DIR, SOURCE_LABEL,
                                _call_with_retries, league_path)

SEASON_TYPE = "Regular Season"
MANIFEST = "manifest.json"
TABLE = "league"                                # the single league-wide request
RESULT_SET = "SeasonMatchups"

# The 26 columns nba_api 1.11.4 documents, plus MATCHUP_TIME_SEC (seen in every live
# response, missing from the library's list).
REQUIRED_COLUMNS = [
    "SEASON_ID", "OFF_PLAYER_ID", "OFF_PLAYER_NAME", "DEF_PLAYER_ID", "DEF_PLAYER_NAME",
    "GP", "MATCHUP_MIN", "PARTIAL_POSS", "PLAYER_PTS", "TEAM_PTS", "MATCHUP_AST",
    "MATCHUP_TOV", "MATCHUP_BLK", "MATCHUP_FGM", "MATCHUP_FGA", "MATCHUP_FG_PCT",
    "MATCHUP_FG3M", "MATCHUP_FG3A", "MATCHUP_FG3_PCT", "HELP_BLK", "HELP_FGM", "HELP_FGA",
    "HELP_FG_PERC", "MATCHUP_FTM", "MATCHUP_FTA", "SFL", "MATCHUP_TIME_SEC"]
KEY = ["DEF_PLAYER_ID", "OFF_PLAYER_ID"]
HELP_COLUMNS = ["HELP_BLK", "HELP_FGM", "HELP_FGA", "HELP_FG_PERC"]
# Rate -> (makes, attempts). Measured: 0-1 scale, recomputes within 0.0005.
RATES = {"MATCHUP_FG_PCT": ("MATCHUP_FGM", "MATCHUP_FGA"),
         "MATCHUP_FG3_PCT": ("MATCHUP_FG3M", "MATCHUP_FG3A")}
MAKES_ATTEMPTS = [("MATCHUP_FGM", "MATCHUP_FGA"), ("MATCHUP_FG3M", "MATCHUP_FG3A"),
                  ("MATCHUP_FTM", "MATCHUP_FTA")]
RATE_TOLERANCE = 0.001        # NBA.com rounds rates to 3 decimals (max error 0.0005)
CLOCK_TOLERANCE_S = 0.5       # MATCHUP_MIN is MATCHUP_TIME_SEC rounded to the second
COVERAGE_WARNING = 0.90       # warn if fewer league-file players appear as defenders
_CLOCK = re.compile(r"^\s*(\d+):([0-5]\d|60)\s*$")   # :60 is NBA.com's rounding quirk
_RENAMES = {"GP": "games", "MATCHUP_TIME_SEC": "matchup_time_sec"}
MAX_EXAMPLES = 5


class MatchupDataError(ValueError):
    """The response failed validation; nothing was written."""


def _rel(path: Path) -> Path:
    try:
        return path.relative_to(PROJECT_ROOT)
    except ValueError:
        return path


def season_id_for(season: str) -> str:
    """NBA.com's SEASON_ID for a regular season: '2' + start year ('2025-26' -> '22025').

    Measured on every 2025-26 row. The leading '2' meaning "regular season" is NBA.com's
    convention, consistent with the requested SeasonType but not documented by nba_api.
    """
    return "2" + season[:4]


# ======================================================================
# Fetch layer
# ======================================================================
def request_kwargs(season: str, timeout: int) -> dict:
    """LeagueSeasonMatchups arguments. Season and season type are always explicit (the
    library defaults to the current season); the four player/team filters stay blank,
    which nba_api sends as empty values, i.e. league-wide."""
    return {"season": season, "season_type_playoffs": SEASON_TYPE,
            "per_mode_simple": "Totals", "timeout": timeout}


def raw_folder(season: str, stamp: str) -> Path:
    return RAW_DIR / season / "matchups" / stamp


def fetch_matchups_raw(season: str, timeout: int = 180, today: str | None = None,
                       retries: int = 3) -> tuple[pd.DataFrame, Path]:
    """Download the league-wide table and save unmodified copies in a new dated folder.

    Nothing is written unless the request succeeds. An existing folder for the same day
    is never overwritten; a numbered sibling is used instead.
    """
    from nba_api.stats.endpoints import leagueseasonmatchups

    stamp = today or date.today().isoformat()
    retrieved_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    kwargs = request_kwargs(season, timeout)
    print(f"Fetching league-wide defensive matchups ({season}, {SEASON_TYPE}); "
          "about 20 MB, may take a while...")
    endpoint = _call_with_retries(
        lambda: leagueseasonmatchups.LeagueSeasonMatchups(**kwargs), "matchups",
        retries=retries)
    status = getattr(endpoint.nba_response, "_status_code", None)
    if status not in (None, 200):
        raise RuntimeError(f"NBA.com answered HTTP {status}; nothing was saved.")
    body = endpoint.nba_response.get_response()
    df = endpoint.get_data_frames()[0]
    print(f"  received {len(df):,} rows ({len(body.encode('utf-8')):,} bytes)")

    folder, n = raw_folder(season, stamp), 1
    while folder.exists():
        n += 1
        folder = raw_folder(season, f"{stamp}_{n}")
    folder.mkdir(parents=True)
    (folder / f"{TABLE}.response.json").write_text(body, encoding="utf-8")
    df.to_csv(folder / f"{TABLE}.csv", index=False)
    manifest = {"retrieved_at": retrieved_at, "retrieved_date": stamp, "season": season,
                "season_type": SEASON_TYPE, "source": SOURCE_LABEL,
                "nba_api_version": _pkg_version("nba_api"), "http_status": status,
                "tables": {TABLE: {"endpoint": endpoint.endpoint,
                                   "parameters": dict(endpoint.parameters),
                                   "rows": int(len(df)),
                                   "columns": list(map(str, df.columns)),
                                   "bytes": len(body.encode("utf-8")),
                                   "files": [f"{TABLE}.response.json", f"{TABLE}.csv"]}}}
    (folder / MANIFEST).write_text(json.dumps(manifest, indent=2, default=str),
                                   encoding="utf-8")
    print(f"Saved raw download to {_rel(folder)}")
    return df, folder


def _is_complete(folder: Path) -> bool:
    return (folder / MANIFEST).exists() and (folder / f"{TABLE}.csv").exists()


def latest_raw_folder(season: str) -> Path:
    """Newest complete download for a season (folders without a manifest are skipped)."""
    base = RAW_DIR / season / "matchups"
    folders = sorted(p for p in base.glob("*") if p.is_dir() and _is_complete(p)
                     ) if base.exists() else []
    if not folders:
        raise FileNotFoundError(f"No complete matchup downloads under {base}. "
                                "Run without --from-raw.")
    return folders[-1]


def load_matchups_raw(folder: Path) -> tuple[pd.DataFrame, dict]:
    """Read a saved download (table + manifest). MATCHUP_MIN and SEASON_ID stay text."""
    csv = folder / f"{TABLE}.csv"
    if not csv.exists():
        raise FileNotFoundError(f"{folder} has no {TABLE}.csv.")
    manifest_file = folder / MANIFEST
    manifest = (json.loads(manifest_file.read_text(encoding="utf-8"))
                if manifest_file.exists() else {})
    return pd.read_csv(csv, dtype={"MATCHUP_MIN": str, "SEASON_ID": str}), manifest


# ======================================================================
# Validation + transform (pure, no network)
# ======================================================================
def clock_seconds(text) -> float:
    """'17:32' -> 1052. Allows NBA.com's ':60' rounding quirk ('8:60' -> 540).
    Anything else (including '9:61' or a number) -> NaN."""
    if not isinstance(text, str):
        return np.nan
    m = _CLOCK.match(text)
    return int(m.group(1)) * 60 + int(m.group(2)) if m else np.nan


def _examples(df: pd.DataFrame, mask: pd.Series, cols: list[str]) -> str:
    rows = df.loc[mask, [c for c in cols if c in df.columns]].head(MAX_EXAMPLES)
    return "; ".join(", ".join(f"{c}={v}" for c, v in r.items()) for _, r in rows.iterrows())


def validate_matchups(raw: pd.DataFrame, season: str) -> list[str]:
    """Every integrity check. Returns notes; raises MatchupDataError listing all
    problems (with examples) if any check fails."""
    missing = [c for c in REQUIRED_COLUMNS if c not in raw.columns]
    if missing:
        raise MatchupDataError(f"Missing required columns {missing}; got "
                               f"{list(raw.columns)}")
    problems: list[str] = []
    notes: list[str] = []
    who = ["DEF_PLAYER_NAME", "DEF_PLAYER_ID", "OFF_PLAYER_NAME", "OFF_PLAYER_ID"]
    if raw.empty:
        raise MatchupDataError("The response has no rows.")

    sid = raw["SEASON_ID"].astype(str).str.strip()
    bad = sid != season_id_for(season)
    if bad.any():
        problems.append(f"SEASON_ID must be {season_id_for(season)} for {season}: "
                        f"{int(bad.sum())} row(s) differ, values "
                        f"{sorted(sid[bad].unique())[:5]}")

    for c in KEY:
        x = pd.to_numeric(raw[c], errors="coerce")
        bad = x.isna() | (x <= 0) | (x != np.floor(x))
        if bad.any():
            problems.append(f"{c}: {int(bad.sum())} missing or invalid ID(s): "
                            + _examples(raw, bad, who))
    ids = raw[KEY].apply(pd.to_numeric, errors="coerce")
    self_m = ids["DEF_PLAYER_ID"] == ids["OFF_PLAYER_ID"]
    if self_m.any():
        problems.append(f"{int(self_m.sum())} row(s) match a player against himself: "
                        + _examples(raw, self_m, who))

    exact = raw.duplicated(keep=False)
    keyed = ids.duplicated(keep=False) & ids.notna().all(axis=1)
    if keyed.any():
        n_exact = int(raw.duplicated().sum())
        n_conflict = int(ids[keyed & ~exact].drop_duplicates().shape[0])
        problems.append(
            f"{int(keyed.sum())} row(s) repeat a defender + offensive player pair "
            f"({n_exact} exact duplicate row(s), {n_conflict} pair(s) with conflicting "
            "values). The league-wide response has one row per pair, so this means the "
            "endpoint changed: " + _examples(raw, keyed, who + ["MATCHUP_TIME_SEC"]))

    secs = pd.to_numeric(raw["MATCHUP_TIME_SEC"], errors="coerce")
    bad = secs.isna() | (secs <= 0)
    if bad.any():
        problems.append(f"MATCHUP_TIME_SEC missing or not above 0 in {int(bad.sum())} "
                        "row(s): " + _examples(raw, bad, who + ["MATCHUP_TIME_SEC"]))
    clock = raw["MATCHUP_MIN"].map(clock_seconds)
    bad = clock.isna()
    if bad.any():
        problems.append(f"MATCHUP_MIN is not M:SS text in {int(bad.sum())} row(s): "
                        + _examples(raw, bad, who + ["MATCHUP_MIN"]))
    off = (clock - secs).abs() > CLOCK_TOLERANCE_S
    if off.any():
        problems.append(f"MATCHUP_MIN disagrees with MATCHUP_TIME_SEC by more than "
                        f"{CLOCK_TOLERANCE_S} s in {int(off.sum())} row(s): "
                        + _examples(raw, off, who + ["MATCHUP_MIN", "MATCHUP_TIME_SEC"]))
    quirk = raw["MATCHUP_MIN"].astype(str).str.strip().str.endswith(":60")
    if quirk.any():
        notes.append(f"{int(quirk.sum())} row(s) show MATCHUP_MIN as 'M:60' (NBA.com "
                     "rounding); minutes are taken from MATCHUP_TIME_SEC.")

    for made, att in MAKES_ATTEMPTS:
        m, a = (pd.to_numeric(raw[made], errors="coerce"),
                pd.to_numeric(raw[att], errors="coerce"))
        bad = (m > a) | (m < 0) | (a < 0)
        if bad.any():
            problems.append(f"{made}/{att}: {int(bad.sum())} row(s) negative or with more "
                            "makes than attempts: " + _examples(raw, bad, who + [made, att]))
    for pct, (made, att) in RATES.items():
        p = pd.to_numeric(raw[pct], errors="coerce")
        bad = (p < 0) | (p > 1)
        if bad.any():
            problems.append(f"{pct}: {int(bad.sum())} value(s) outside 0-1: "
                            + _examples(raw, bad, who + [pct]))
        m, a = (pd.to_numeric(raw[made], errors="coerce"),
                pd.to_numeric(raw[att], errors="coerce"))
        recomputed = m / a.where(a > 0)
        off = (p - recomputed).abs() > RATE_TOLERANCE
        if off.any():
            problems.append(f"{pct} does not equal {made}/{att} (within {RATE_TOLERANCE}) "
                            f"in {int(off.sum())} row(s): "
                            + _examples(raw, off, who + [pct, made, att]))

    nonzero = {c: int((pd.to_numeric(raw[c], errors="coerce").fillna(0) != 0).sum())
               for c in HELP_COLUMNS}
    if any(nonzero.values()):
        problems.append(f"Help-defense columns now contain non-zero values {nonzero}. "
                        "They were never populated when this pipeline was designed, so "
                        "their meaning is unverified; review before using them.")
    else:
        notes.append(f"{', '.join(HELP_COLUMNS)} are 0 on every row (not populated by "
                     "the endpoint); left out of the derived file.")

    if problems:
        raise MatchupDataError("Matchup data failed validation:\n  - "
                               + "\n  - ".join(problems))
    return notes


def transform_matchups(raw: pd.DataFrame, season: str,
                       retrieved_date: str | None = None) -> tuple[pd.DataFrame, list[str]]:
    """Validate, then build the derived table. Returns (table, notes).

    Raises MatchupDataError (nothing derived) if any check fails.
    """
    notes = validate_matchups(raw, season)
    df = raw.drop(columns=HELP_COLUMNS + ["MATCHUP_MIN"])
    df = df.rename(columns={c: _RENAMES.get(c, c.lower()) for c in df.columns})
    df["def_player_id"] = pd.to_numeric(df["def_player_id"]).astype("int64")
    df["off_player_id"] = pd.to_numeric(df["off_player_id"]).astype("int64")
    df["season_id"] = df["season_id"].astype(str).str.strip()
    df["matchup_time_sec"] = pd.to_numeric(df["matchup_time_sec"])
    df.insert(df.columns.get_loc("matchup_time_sec"), "matchup_min",
              df["matchup_time_sec"] / 60)
    zeroed = 0
    for pct, (_, att) in RATES.items():
        zero = pd.to_numeric(df[att.lower()], errors="coerce") == 0
        zeroed += int(zero.sum())
        df[pct.lower()] = pd.to_numeric(df[pct.lower()], errors="coerce").astype(float)
        df.loc[zero, pct.lower()] = np.nan
    notes.append(f"{zeroed} percentage value(s) with 0 attempts set to blank "
                 "(NBA.com sends 0.0).")
    df = df.sort_values(["def_player_id", "off_player_id"]).reset_index(drop=True)
    df["season"] = season
    df["season_type"] = SEASON_TYPE
    df["source"] = f"{SOURCE_LABEL} (season matchups, league-wide)"
    df["retrieved_date"] = retrieved_date or "unknown"
    df["data_status"] = "OBSERVED"
    return df, notes


def join_report(matchups: pd.DataFrame, league: pd.DataFrame,
                min_minutes: float = 500) -> dict:
    """Coverage of the derived table against the league file (report only)."""
    l_ids = set(pd.to_numeric(league["player_id"], errors="coerce").dropna().astype("int64"))
    rotation = set(pd.to_numeric(
        league.loc[pd.to_numeric(league["minutes"], errors="coerce") >= min_minutes,
                   "player_id"], errors="coerce").dropna().astype("int64"))
    out = {}
    for role in ("def", "off"):
        ids = set(matchups[f"{role}_player_id"])
        out[role] = {"players": len(ids), "not_in_league_file": sorted(ids - l_ids),
                     "rotation_covered": len(ids & rotation),
                     "rotation_players": len(rotation)}
    out["defender_share_of_league_file"] = (len(set(matchups["def_player_id"]) & l_ids)
                                            / len(l_ids) if l_ids else 0.0)
    return out


def derived_path(season: str) -> Path:
    return PROCESSED_DIR / f"matchups_{season}.csv"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--season", default="2025-26", help="Stats season, e.g. 2025-26")
    ap.add_argument("--from-raw", nargs="?", const="latest", metavar="FOLDER",
                    help="Rebuild from a saved download without calling NBA.com "
                         "(default: newest complete folder)")
    ap.add_argument("--timeout", type=int, default=180)
    args = ap.parse_args(argv)

    if args.from_raw:
        folder = (latest_raw_folder(args.season) if args.from_raw == "latest"
                  else Path(args.from_raw))
        print(f"Rebuilding from {_rel(folder)}")
    else:
        try:
            _, folder = fetch_matchups_raw(args.season, timeout=args.timeout)
        except RuntimeError as err:
            raise SystemExit(f"\nDownload failed, nothing was saved: {err}")
    # Always build from the files on disk, so a fresh download and a rebuild are identical.
    raw, manifest = load_matchups_raw(folder)
    if not manifest:
        print("  ! no manifest.json in this folder; retrieved_date will be 'unknown'")
    if manifest.get("season") not in (None, args.season):
        raise SystemExit(f"Folder holds season {manifest['season']}, not {args.season}.")
    try:
        derived, notes = transform_matchups(raw, args.season, manifest.get("retrieved_date"))
    except MatchupDataError as err:
        raise SystemExit(f"\nBuild stopped, no processed file written.\n{err}")

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out = derived_path(args.season)
    derived.to_csv(out, index=False)
    print(f"\nWrote {len(derived):,} matchups ({derived['def_player_id'].nunique()} "
          f"defenders) to {_rel(out)} (local file, not tracked by git)")
    for n in notes:
        print(f"  - {n}")
    if league_path(args.season).exists():
        j = join_report(derived, pd.read_csv(league_path(args.season)))
        for role, label in (("def", "defenders"), ("off", "offensive players")):
            r = j[role]
            print(f"  {label}: {r['players']}; not in league file: "
                  f"{len(r['not_in_league_file'])}; 500+ min players covered: "
                  f"{r['rotation_covered']}/{r['rotation_players']}")
            if r["not_in_league_file"]:
                print(f"    ! IDs not in league file: {r['not_in_league_file'][:10]}")
        if j["defender_share_of_league_file"] < COVERAGE_WARNING:
            print(f"  ! WARNING: only {j['defender_share_of_league_file']:.0%} of league-"
                  "file players appear as defenders; the download may be incomplete.")
    else:
        print("  (league file not found; join check skipped)")


if __name__ == "__main__":
    main()
