"""NBA.com tables for the role skill scores (data only; nothing here changes rankings).

Six requests approved by Owen 2026-12-06, all Regular Season:

* 2026-27 only (2025-26 is already in ``league_players_2025-26.csv``):
  - ``box``: ``LeagueDashPlayerStats`` (Base, Totals): 3PA/3PM, FTA/FTM, assists, turnovers.
  - ``advanced``: ``LeagueDashPlayerStats`` (Advanced, Totals): TS%, usage, AST%, TOV%, ORB%.
* Both seasons:
  - ``pullup``: ``LeagueDashPtStats`` (PullUpShot, Totals): pull-up shooting.
  - ``rim_defense``: ``LeagueDashPtDefend`` (Less Than 6Ft, Totals): opponent shooting
    within 6 feet when this player is the closest defender.

Same design as the other downloads: one dated folder per download under
``data/raw/<season>/skills/<retrieved date>/`` (never overwritten), each response as sent,
each table as nba_api parsed it, and a ``manifest.json``. Derived files:

* ``data/processed/skill_box_2026-27.csv``
* ``data/processed/skill_pullup_<season>.csv``
* ``data/processed/skill_rim_defense_<season>.csv``

Usage (venv active):

    python -m src.skill_ingestion --season 2025-26             # 2 requests (2024-25 too)
    python -m src.skill_ingestion --season 2026-27             # 4 requests
    python -m src.skill_ingestion --season 2026-27 --from-raw  # rebuild, no network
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
                                _call_with_retries, to_fraction, to_percent_points,
                                ts_fraction)

SEASON_TYPE = "Regular Season"
MANIFEST = "manifest.json"
SEASON_TABLES = {
    "2024-25": ["pullup", "rim_defense"],      # h7a: prior season for the role scores
    "2025-26": ["pullup", "rim_defense"],
    "2026-27": ["box", "advanced", "pullup", "rim_defense"],
}
REQUIRED = {
    "box": ["PLAYER_ID", "PLAYER_NAME", "GP", "MIN", "FGA", "FG3M", "FG3A", "FTM", "FTA",
            "AST", "TOV", "BLK", "STL", "PTS"],
    "advanced": ["PLAYER_ID", "TS_PCT", "USG_PCT", "AST_PCT", "TM_TOV_PCT", "OREB_PCT",
                 "PIE"],
    "pullup": ["PLAYER_ID", "PLAYER_NAME", "GP", "PULL_UP_FGM", "PULL_UP_FGA",
               "PULL_UP_FG3M", "PULL_UP_FG3A"],
    "rim_defense": ["CLOSE_DEF_PERSON_ID", "PLAYER_NAME", "GP"],
}
# NBA.com names the rim-defense columns after the category ("FGA_LT_06"); the endpoint's
# documented names are the "Overall" ones ("D_FGA"). Accept either, require one.
RIM_ALIASES = {
    "rim_dfgm": ["FGM_LT_06", "D_FGM"],
    "rim_dfga": ["FGA_LT_06", "D_FGA"],
    "rim_normal_pct": ["NS_LT_06_PCT", "NORMAL_FG_PCT"],
}


# --- fetch (network) ------------------------------------------------------------------------

def _requests(season: str, timeout: int) -> dict:
    from nba_api.stats.endpoints import (leaguedashplayerstats, leaguedashptdefend,
                                         leaguedashptstats)
    all_requests = {
        "box": lambda: leaguedashplayerstats.LeagueDashPlayerStats(
            season=season, season_type_all_star=SEASON_TYPE,
            measure_type_detailed_defense="Base", per_mode_detailed="Totals",
            timeout=timeout),
        "advanced": lambda: leaguedashplayerstats.LeagueDashPlayerStats(
            season=season, season_type_all_star=SEASON_TYPE,
            measure_type_detailed_defense="Advanced", per_mode_detailed="Totals",
            timeout=timeout),
        "pullup": lambda: leaguedashptstats.LeagueDashPtStats(
            season=season, season_type_all_star=SEASON_TYPE, player_or_team="Player",
            pt_measure_type="PullUpShot", per_mode_simple="Totals", timeout=timeout),
        "rim_defense": lambda: leaguedashptdefend.LeagueDashPtDefend(
            season=season, season_type_all_star=SEASON_TYPE,
            defense_category="Less Than 6Ft", per_mode_simple="Totals", timeout=timeout),
    }
    return {t: all_requests[t] for t in tables_for(season)}


def tables_for(season: str) -> list[str]:
    if season not in SEASON_TABLES:
        raise ValueError(f"No approved skill requests for {season}; "
                         f"approved: {sorted(SEASON_TABLES)}")
    return SEASON_TABLES[season]


def raw_folder(season: str, stamp: str) -> Path:
    return RAW_DIR / season / "skills" / stamp


def fetch_raw(season: str, timeout: int = 60, pause: float = 1.0,
              today: str | None = None) -> tuple[dict[str, pd.DataFrame], Path]:
    """Download this season's approved tables; write nothing unless all arrive."""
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
    check_columns(frames, season)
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
    base = RAW_DIR / season / "skills"
    need = tables_for(season)
    ok = sorted(p for p in base.glob("*") if p.is_dir() and (p / MANIFEST).exists()
                and all((p / f"{t}.csv").exists() for t in need)) if base.exists() else []
    if not ok:
        raise FileNotFoundError(f"No complete download under {base}. Run without --from-raw.")
    return ok[-1]


def load_raw(folder: Path, season: str) -> tuple[dict[str, pd.DataFrame], dict]:
    return ({t: pd.read_csv(folder / f"{t}.csv") for t in tables_for(season)},
            json.loads((folder / MANIFEST).read_text(encoding="utf-8")))


# --- transform (pure) -----------------------------------------------------------------------

def check_columns(frames: dict[str, pd.DataFrame], season: str) -> None:
    probs = []
    for t in tables_for(season):
        if t not in frames:
            probs.append(f"{t}: missing")
            continue
        cols = set(frames[t].columns)
        miss = [c for c in REQUIRED[t] if c not in cols]
        if t == "rim_defense":
            miss += [f"one of {opts}" for key, opts in RIM_ALIASES.items()
                     if key != "rim_normal_pct" and not cols & set(opts)]
        if miss:
            probs.append(f"{t}: missing {miss}; got {sorted(cols)}")
    if probs:
        raise ValueError("Unexpected NBA.com schema:\n  " + "\n  ".join(probs))


def _num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def _rate(made: pd.Series, att: pd.Series) -> pd.Series:
    """made / attempts; missing (not 0) when there are no attempts."""
    return (made / att).where(att > 0)


def _ids(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce").astype("Int64")


def _dedupe(df: pd.DataFrame, table: str) -> pd.DataFrame:
    df = df.dropna(subset=["player_id"])
    if df["player_id"].duplicated().any():
        raise ValueError(f"{table} lists a player more than once")
    return df.sort_values("player_id").reset_index(drop=True)


def transform_box(box: pd.DataFrame, adv: pd.DataFrame, season: str) -> pd.DataFrame:
    df = pd.DataFrame({
        "player_id": _ids(box["PLAYER_ID"]), "player_name": box["PLAYER_NAME"],
        "games": _num(box["GP"]), "minutes": _num(box["MIN"]),
        "fga": _num(box["FGA"]), "fg3m": _num(box["FG3M"]), "fg3a": _num(box["FG3A"]),
        "ftm": _num(box["FTM"]), "fta": _num(box["FTA"]), "ast": _num(box["AST"]),
        "tov": _num(box["TOV"]), "blk": _num(box["BLK"]), "stl": _num(box["STL"]),
        "pts": _num(box["PTS"]),
    })
    df["fg3_pct"] = _rate(df["fg3m"], df["fg3a"])
    df["ft_pct"] = _rate(df["ftm"], df["fta"])
    df["fg3a_rate"] = _rate(df["fg3a"], df["fga"])       # share of shots that are 3s
    df["ft_rate"] = _rate(df["fta"], df["fga"])
    a = pd.DataFrame({
        "player_id": _ids(adv["PLAYER_ID"]),
        "ts_pct": ts_fraction(adv["TS_PCT"]),
        "usg_pct": to_percent_points(adv["USG_PCT"]),
        "ast_pct": to_percent_points(adv["AST_PCT"]),
        "tov_pct": to_percent_points(adv["TM_TOV_PCT"]),
        "orb_pct": to_percent_points(adv["OREB_PCT"]),
        "pie": to_percent_points(adv["PIE"]),
    })
    df = _dedupe(df, "box").merge(_dedupe(a, "advanced"), on="player_id", how="left")
    df["season"] = season
    return df


def transform_pullup(raw: pd.DataFrame, season: str) -> pd.DataFrame:
    df = pd.DataFrame({
        "player_id": _ids(raw["PLAYER_ID"]), "player_name": raw["PLAYER_NAME"],
        "games": _num(raw["GP"]),
        "pullup_fgm": _num(raw["PULL_UP_FGM"]), "pullup_fga": _num(raw["PULL_UP_FGA"]),
        "pullup_fg3m": _num(raw["PULL_UP_FG3M"]), "pullup_fg3a": _num(raw["PULL_UP_FG3A"]),
    })
    df["pullup_efg_pct"] = _rate(df["pullup_fgm"] + 0.5 * df["pullup_fg3m"],
                                 df["pullup_fga"])
    df["pullup_fg3_pct"] = _rate(df["pullup_fg3m"], df["pullup_fg3a"])
    df["season"] = season
    return _dedupe(df, "pullup")


def _pick(raw: pd.DataFrame, options: list[str]) -> pd.Series:
    for c in options:
        if c in raw.columns:
            return raw[c]
    return pd.Series(np.nan, index=raw.index)


def transform_rim(raw: pd.DataFrame, season: str) -> pd.DataFrame:
    df = pd.DataFrame({
        "player_id": _ids(raw["CLOSE_DEF_PERSON_ID"]), "player_name": raw["PLAYER_NAME"],
        "games": _num(raw["GP"]),
        "rim_dfgm": _num(_pick(raw, RIM_ALIASES["rim_dfgm"])),
        "rim_dfga": _num(_pick(raw, RIM_ALIASES["rim_dfga"])),
    })
    df["rim_dfg_pct"] = _rate(df["rim_dfgm"], df["rim_dfga"])
    normal = _pick(raw, RIM_ALIASES["rim_normal_pct"])
    df["rim_normal_pct"] = (to_fraction(normal, "rim_normal_pct")
                            if normal.notna().any() else np.nan)
    # Negative = opponents shoot worse at the rim against him than they normally do.
    df["rim_pct_diff"] = df["rim_dfg_pct"] - df["rim_normal_pct"]
    df["season"] = season
    return _dedupe(df, "rim_defense")


def out_path(name: str, season: str) -> Path:
    return PROCESSED_DIR / f"skill_{name}_{season}.csv"


def build(frames: dict[str, pd.DataFrame], season: str) -> dict[str, pd.DataFrame]:
    check_columns(frames, season)
    out = {"pullup": transform_pullup(frames["pullup"], season),
           "rim_defense": transform_rim(frames["rim_defense"], season)}
    if "box" in frames:
        out["box"] = transform_box(frames["box"], frames["advanced"], season)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    for name, df in out.items():
        df.to_csv(out_path(name, season), index=False)
        print(f"Wrote {out_path(name, season).relative_to(PROJECT_ROOT)} ({len(df)} players)")
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--season", required=True, choices=sorted(SEASON_TABLES))
    ap.add_argument("--from-raw", action="store_true", help="rebuild from newest download")
    args = ap.parse_args(argv)
    if args.from_raw:
        frames, _ = load_raw(latest_raw_folder(args.season), args.season)
    else:
        frames, folder = fetch_raw(args.season)
        print(f"Saved raw download to {folder.relative_to(PROJECT_ROOT)}")
    build(frames, args.season)


if __name__ == "__main__":
    main()
