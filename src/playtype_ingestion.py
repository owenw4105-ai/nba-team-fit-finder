"""NBA.com play-type (Synergy) offensive possessions per player, per season (data only).

One request per play type (11 per season), approved by Owen 2026-12-06 for 2025-26 and
2026-27. Used in build step 3 to assign offensive roles (how a player's possessions are
used: isolation, pick-and-roll ball handler, roll man, spot-up, cuts, off screens, ...).

Same design as the other downloads: a dated raw folder
``data/raw/<season>/playtypes/<YYYY-MM-DD>/`` (never overwritten) with each response
exactly as sent, each table exactly as parsed, and a ``manifest.json``. Nothing is written
unless all 11 tables arrive.

Derived file ``data/processed/playtypes_<season>.csv``: one row per player and play type
with possessions, points, FGM/FGA and turnover/free-throw possession rates. A player who
changed teams has one row per team on NBA.com; those are summed (rates are
possession-weighted). Players NBA.com doesn't list for a play type simply have no row
for it (0 possessions of that type is not recorded as a row).

Usage (venv active):

    python -m src.playtype_ingestion --season 2025-26             # 11 requests
    python -m src.playtype_ingestion --season 2025-26 --from-raw  # rebuild, no network
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import date, datetime, timezone
from importlib.metadata import version as _pkg_version
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_ingestion import (PROCESSED_DIR, PROJECT_ROOT, RAW_DIR, SOURCE_LABEL,
                                _call_with_retries)

SEASON_TYPE = "Regular Season"
MANIFEST = "manifest.json"
# NBA.com's play_type values -> project names
PLAY_TYPES = {
    "Isolation": "isolation", "Transition": "transition",
    "PRBallHandler": "pnr_ball_handler", "PRRollman": "pnr_roll_man", "Postup": "post_up",
    "Spotup": "spot_up", "Handoff": "handoff", "Cut": "cut", "OffScreen": "off_screen",
    "OffRebound": "putback", "Misc": "misc",
}
REQUIRED = ["PLAYER_ID", "PLAYER_NAME", "TEAM_ID", "PLAY_TYPE", "GP", "POSS", "PTS",
            "FGM", "FGA", "TOV_POSS_PCT", "FT_POSS_PCT"]
COLUMNS = ["player_id", "player_name", "play_type", "teams", "games", "poss", "pts", "fgm",
           "fga", "ppp", "tov_poss_pct", "ft_poss_pct", "season", "retrieved_date"]


def _requests(season: str, timeout: int) -> dict:
    from nba_api.stats.endpoints import synergyplaytypes
    return {
        pt: (lambda pt=pt: synergyplaytypes.SynergyPlayTypes(
            season=season, season_type_all_star=SEASON_TYPE, per_mode_simple="Totals",
            player_or_team_abbreviation="P", play_type_nullable=pt,
            type_grouping_nullable="offensive", timeout=timeout))
        for pt in PLAY_TYPES
    }


def raw_folder(season: str, stamp: str) -> Path:
    return RAW_DIR / season / "playtypes" / stamp


def fetch_raw(season: str, timeout: int = 60, pause: float = 1.5,
              today: str | None = None) -> tuple[dict[str, pd.DataFrame], Path]:
    stamp = today or date.today().isoformat()
    retrieved_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    frames, bodies, details = {}, {}, {}
    for i, (pt, req) in enumerate(_requests(season, timeout).items()):
        if i:
            time.sleep(pause)
        print(f"Fetching play type {pt} ({season})...")
        ep = _call_with_retries(req, pt)
        df = ep.get_data_frames()[0]
        frames[pt], bodies[pt] = df, ep.nba_response.get_response()
        details[pt] = {"endpoint": ep.endpoint, "parameters": dict(ep.parameters),
                       "rows": int(len(df)), "columns": list(map(str, df.columns))}
        print(f"  received {len(df)} rows")
    check_columns(frames)
    folder, n = raw_folder(season, stamp), 1
    while folder.exists():
        n += 1
        folder = raw_folder(season, f"{stamp}_{n}")
    folder.mkdir(parents=True)
    for pt, df in frames.items():
        (folder / f"{pt}.response.json").write_text(bodies[pt], encoding="utf-8")
        df.to_csv(folder / f"{pt}.csv", index=False)
    (folder / MANIFEST).write_text(json.dumps({
        "retrieved_at": retrieved_at, "retrieved_date": stamp, "season": season,
        "season_type": SEASON_TYPE, "type_grouping": "offensive", "source": SOURCE_LABEL,
        "nba_api_version": _pkg_version("nba_api"), "tables": details}, indent=2),
        encoding="utf-8")
    return frames, folder


def latest_raw_folder(season: str) -> Path:
    base = RAW_DIR / season / "playtypes"
    ok = sorted(p for p in base.glob("*") if p.is_dir() and (p / MANIFEST).exists()
                and all((p / f"{t}.csv").exists() for t in PLAY_TYPES)) if base.exists() else []
    if not ok:
        raise FileNotFoundError(f"No complete download under {base}. Run without --from-raw.")
    return ok[-1]


def load_raw(folder: Path) -> tuple[dict[str, pd.DataFrame], dict]:
    return ({t: pd.read_csv(folder / f"{t}.csv") for t in PLAY_TYPES},
            json.loads((folder / MANIFEST).read_text(encoding="utf-8")))


# --- transform (pure) -----------------------------------------------------------------------

def check_columns(frames: dict[str, pd.DataFrame]) -> None:
    probs = []
    for pt in PLAY_TYPES:
        if pt not in frames:
            probs.append(f"{pt}: missing")
            continue
        miss = [c for c in REQUIRED if c not in frames[pt].columns]
        if miss and len(frames[pt]):
            probs.append(f"{pt}: missing {miss}; got {list(frames[pt].columns)}")
    if probs:
        raise ValueError("Unexpected NBA.com play-type schema:\n  " + "\n  ".join(probs))


def transform(frames: dict[str, pd.DataFrame], season: str,
              retrieved_date: str) -> tuple[pd.DataFrame, list[str]]:
    """Long table: one row per player and play type, summed over teams."""
    check_columns(frames)
    issues, parts = [], []
    for pt, raw in frames.items():
        if not len(raw):
            issues.append(f"{pt}: NBA.com returned no rows")
            continue
        # NBA.com's spelling of the returned label can differ in case from the request
        # parameter (asked for "PRRollman", rows say "PRRollMan"), so compare case-blind.
        bad = {v for v in raw["PLAY_TYPE"].dropna().unique() if str(v).lower() != pt.lower()}
        if bad:
            raise ValueError(f"{pt}: table contains other play types {sorted(bad)}")
        df = raw.copy()
        df["PLAYER_ID"] = pd.to_numeric(df["PLAYER_ID"], errors="coerce")
        nobody = df["PLAYER_ID"].isna() | (df["PLAYER_ID"] <= 0)
        if nobody.any():
            issues.append(f"{pt}: dropped {int(nobody.sum())} row(s) without a player ID")
        df = df.loc[~nobody]
        for c in ("POSS", "PTS", "FGM", "FGA", "GP"):
            df[c] = pd.to_numeric(df[c], errors="coerce")
            if (df[c] < 0).any():
                raise ValueError(f"{pt}: negative {c}")
        for c in ("TOV_POSS_PCT", "FT_POSS_PCT"):
            v = pd.to_numeric(df[c], errors="coerce")
            if (v > 1.0001).any():   # sent as 0-100: these are bounded shares
                v = v / 100.0
            df[c] = v
        df["_tov"], df["_ft"] = df["TOV_POSS_PCT"] * df["POSS"], df["FT_POSS_PCT"] * df["POSS"]
        g = df.groupby("PLAYER_ID", as_index=False).agg(
            player_name=("PLAYER_NAME", "first"), teams=("TEAM_ID", "nunique"),
            games=("GP", "sum"), poss=("POSS", "sum"), pts=("PTS", "sum"),
            fgm=("FGM", "sum"), fga=("FGA", "sum"), _tov=("_tov", "sum"), _ft=("_ft", "sum"))
        g["play_type"] = PLAY_TYPES[pt]
        parts.append(g)
    out = pd.concat(parts, ignore_index=True).rename(columns={"PLAYER_ID": "player_id"})
    out["player_id"] = out["player_id"].astype("int64")
    pos = out["poss"].where(out["poss"] > 0)
    out["ppp"] = out["pts"] / pos
    out["tov_poss_pct"] = out.pop("_tov") / pos
    out["ft_poss_pct"] = out.pop("_ft") / pos
    out["season"], out["retrieved_date"] = season, retrieved_date
    out = out[COLUMNS].sort_values(["player_id", "play_type"]).reset_index(drop=True)
    if out.duplicated(["player_id", "play_type"]).any():
        raise ValueError("duplicate player/play-type rows after combining teams")
    if not np.isfinite(out[["poss", "pts"]].to_numpy(dtype=float)).all():
        raise ValueError("non-finite possessions or points")
    return out, issues


def output_path(season: str) -> Path:
    return PROCESSED_DIR / f"playtypes_{season}.csv"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--season", required=True)
    ap.add_argument("--from-raw", action="store_true", help="rebuild from newest download")
    args = ap.parse_args(argv)
    if args.from_raw:
        frames, manifest = load_raw(latest_raw_folder(args.season))
    else:
        frames, folder = fetch_raw(args.season)
        manifest = json.loads((folder / MANIFEST).read_text(encoding="utf-8"))
        print(f"Saved raw download to {folder.relative_to(PROJECT_ROOT)}")
    out, issues = transform(frames, args.season, manifest["retrieved_date"])
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out.to_csv(output_path(args.season), index=False)
    print(f"Players: {out['player_id'].nunique()}  rows: {len(out)}  "
          f"possessions: {int(out['poss'].sum()):,}")
    for i in issues:
        print("  issue:", i)
    print(f"Wrote {output_path(args.season).relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
