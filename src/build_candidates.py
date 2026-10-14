"""Merge the manually researched candidate list with league stats.

Input:  data/manual/candidates_manual.csv   (you fill this in)
        data/processed/league_players_<season>.csv   (from data_ingestion)
Output: data/processed/candidates.csv   (what the app loads)

Stats are OBSERVED (from NBA.com). Contract and availability fields are
MANUAL research. A candidate is marked ``status_verified`` only when both
source URLs are filled in and ``last_verified`` is recent.

Players are matched by NBA.com player_id when you give one. Otherwise by
exact name after light normalization (accents, punctuation, Jr./III). Any
name that matches zero or several players is reported and left out — the
script never guesses.

Usage:  python -m src.build_candidates --season 2025-26
"""
from __future__ import annotations

import argparse
import re
import unicodedata
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_ingestion import OKC_TEAM_ID, PROCESSED_DIR, PROJECT_ROOT, league_path

MANUAL_PATH = PROJECT_ROOT / "data" / "manual" / "candidates_manual.csv"
OUTPUT_PATH = PROCESSED_DIR / "candidates.csv"
VERIFY_MAX_AGE_DAYS = 30

MANUAL_COLUMNS = [
    "player_id", "player_name", "current_team", "role_group_override", "archetype",
    "salary_musd", "contract_years_remaining", "option_type",
    "acquisition_route", "availability_confidence", "availability_evidence",
    "asset_cost_category", "contract_source_url", "availability_source_url",
    "last_verified", "health_note", "notes",
]


def normalize_name(name) -> str:
    """'Luka Dončić' -> 'luka doncic'; 'Gary Payton II' -> 'gary payton'."""
    if not isinstance(name, str):
        return ""
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    s = re.sub(r"[.'’`-]", " ", s.lower())
    s = re.sub(r"\b(jr|sr|ii|iii|iv)\b", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def resolve_ids(manual: pd.DataFrame, league: pd.DataFrame) -> tuple[pd.Series, list[str]]:
    """Return a player_id for each manual row (NaN if unresolved) plus problems."""
    by_id = set(league["player_id"].astype("int64"))
    names = league.assign(_n=league["player_name"].map(normalize_name))
    ids, problems = [], []
    for _, row in manual.iterrows():
        pid = pd.to_numeric(row.get("player_id"), errors="coerce")
        if pd.notna(pid):
            if int(pid) in by_id:
                ids.append(int(pid))
            else:
                ids.append(np.nan)
                problems.append(f"{row.get('player_name')}: player_id {int(pid)} not in league stats")
            continue
        hits = names.loc[names["_n"] == normalize_name(row.get("player_name")), "player_id"]
        if len(hits) == 1:
            ids.append(int(hits.iloc[0]))
        elif len(hits) == 0:
            ids.append(np.nan)
            problems.append(f"{row.get('player_name')}: no match in league stats "
                            "(check spelling, or add player_id)")
        else:
            ids.append(np.nan)
            problems.append(f"{row.get('player_name')}: {len(hits)} players share this name; "
                            "add player_id")
    return pd.Series(ids, index=manual.index, dtype="float"), problems


def is_verified(row: pd.Series, today: date, max_age_days: int = VERIFY_MAX_AGE_DAYS) -> bool:
    """Both sources present and checked within ``max_age_days``."""
    def has(v):
        return isinstance(v, str) and v.strip().lower().startswith("http")
    if not (has(row.get("contract_source_url")) and has(row.get("availability_source_url"))):
        return False
    checked = pd.to_datetime(row.get("last_verified"), errors="coerce")
    if pd.isna(checked):
        return False
    age = (pd.Timestamp(today) - checked.normalize()).days
    return 0 <= age <= max_age_days


def build(manual: pd.DataFrame, league: pd.DataFrame,
          today: date | None = None) -> tuple[pd.DataFrame, list[str]]:
    """Join manual research to observed stats. Returns (candidates, problems)."""
    today = today or date.today()
    manual = manual.copy()
    for col in MANUAL_COLUMNS:
        if col not in manual.columns:
            manual[col] = pd.NA
    manual = manual.dropna(how="all", subset=["player_id", "player_name"])

    ids, problems = resolve_ids(manual, league)
    manual["player_id"] = ids
    unresolved = manual["player_id"].isna()
    manual = manual[~unresolved].copy()
    manual["player_id"] = manual["player_id"].astype("int64")

    dupes = manual["player_id"][manual["player_id"].duplicated()]
    if len(dupes):
        problems.append(f"Duplicate candidates removed: {sorted(set(dupes))}")
        manual = manual.drop_duplicates("player_id")

    stats = league.copy()
    stats["player_id"] = stats["player_id"].astype("int64")
    manual = manual.drop(columns=["player_name"])
    out = stats.merge(manual, on="player_id", how="inner")

    override = out["role_group_override"].astype("string").str.strip().str.lower()
    out["role_group"] = override.where(override.isin(["guard", "wing", "big"]),
                                       out["role_group"])
    for _, r in out[out["role_group"].isna()].iterrows():
        problems.append(f"{r['player_name']}: no position group; set role_group_override")

    if "team_id" in out.columns:
        on_okc = out.loc[out["team_id"] == OKC_TEAM_ID, "player_name"].tolist()
        if on_okc:
            problems.append(f"Note: listed on OKC in the stats season: {', '.join(on_okc)}")

    # The stats only know a player's last 2025-26 team; use researched current team.
    out["stats_team"] = out["team"]
    cur = out["current_team"].astype("string").str.strip()
    out["team"] = cur.where(cur.notna() & (cur != ""), out["team"])
    out["archetype"] = out["archetype"].fillna("")
    out["status_verified"] = out.apply(is_verified, axis=1, today=today)
    out["source_url"] = out["contract_source_url"]
    out["data_status"] = "OBSERVED_STATS+MANUAL_CONTRACT"
    out["source"] = out["source"] + " (stats); manual research (contract/availability)"
    return out, problems


def write_template(path: Path = MANUAL_PATH) -> None:
    """Create an empty manual-research file with the right headers."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        pd.DataFrame(columns=MANUAL_COLUMNS).to_csv(path, index=False)
        print(f"Created empty template at {path.relative_to(PROJECT_ROOT)}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--season", default="2025-26")
    args = ap.parse_args(argv)

    if not MANUAL_PATH.exists() or pd.read_csv(MANUAL_PATH).empty:
        write_template()
        print("Add candidates to the template, then run this again.")
        return
    lp = league_path(args.season)
    if not lp.exists():
        raise SystemExit(f"{lp.relative_to(PROJECT_ROOT)} not found. "
                         f"Run: python -m src.data_ingestion --season {args.season}")

    manual = pd.read_csv(MANUAL_PATH, dtype={"player_id": "string"})
    league = pd.read_csv(lp)
    out, problems = build(manual, league)
    out.to_csv(OUTPUT_PATH, index=False)
    print(f"Wrote {len(out)} candidates to {OUTPUT_PATH.relative_to(PROJECT_ROOT)} "
          f"({int(out['status_verified'].sum())} verified)")
    for p in problems:
        print(f"  ! {p}")


if __name__ == "__main__":
    main()
