"""Tracking and rim-defense stats through Feb 4, 2026, for the h7c backtest (data only).

The h7c backtest asks what the Fit Finder would have said on the day before the 2025-26
trade deadline, so every 2025-26 number must stop at that date. The season files used by
the app are full-season (they include games after the deadline), so these four tables are
downloaded again with ``DateTo`` = 2026-02-04. Approved by Owen 2026-12-07 (4 requests):

* ``catch_shoot``, ``drives``: ``LeagueDashPtStats`` (Player, Totals)
* ``hustle``: ``LeagueHustleStatsPlayer`` (Totals)
* ``rim_defense``: ``LeagueDashPtDefend`` (Less Than 6Ft, Totals)

Same design as the other downloads: one dated raw folder per download under
``data/raw/2025-26/backtest/<retrieved date>/`` (never overwritten) plus ``manifest.json``.
The processed files go in their own folder so nothing the app reads is touched:
``data/processed/backtest_2025-26/``.

Usage (venv active):

    python -m src.backtest_ingestion             # 4 requests to NBA.com
    python -m src.backtest_ingestion --from-raw  # rebuild, no network
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import date, datetime, timezone
from importlib.metadata import version as _pkg_version
from pathlib import Path

import pandas as pd

from src.data_ingestion import PROCESSED_DIR, PROJECT_ROOT, RAW_DIR, SOURCE_LABEL, \
    _call_with_retries
from src.deadline_snapshot import AS_OF, nba_date

SEASON = "2025-26"
SEASON_TYPE = "Regular Season"
TABLES = ["catch_shoot", "drives", "hustle", "rim_defense"]
MANIFEST = "manifest.json"
OUT_DIR = PROCESSED_DIR / "backtest_2025-26"
OUT_NAMES = {"catch_shoot": "tracking_catch_shoot", "drives": "tracking_drives",
             "hustle": "tracking_hustle", "rim_defense": "skill_rim_defense"}


def request_specs(timeout: int = 60) -> dict[str, tuple[type, dict]]:
    """(endpoint class, keyword arguments) per table; every one stops at ``AS_OF``."""
    from nba_api.stats.endpoints import (leaguedashptdefend, leaguedashptstats,
                                         leaguehustlestatsplayer)
    until = nba_date(AS_OF)

    def pt(measure):
        return (leaguedashptstats.LeagueDashPtStats,
                {"season": SEASON, "season_type_all_star": SEASON_TYPE,
                 "player_or_team": "Player", "pt_measure_type": measure,
                 "per_mode_simple": "Totals", "date_to_nullable": until,
                 "timeout": timeout})

    return {
        "catch_shoot": pt("CatchShoot"),
        "drives": pt("Drives"),
        "hustle": (leaguehustlestatsplayer.LeagueHustleStatsPlayer,
                   {"season": SEASON, "season_type_all_star": SEASON_TYPE,
                    "per_mode_time": "Totals", "date_to_nullable": until,
                    "timeout": timeout}),
        "rim_defense": (leaguedashptdefend.LeagueDashPtDefend,
                        {"season": SEASON, "season_type_all_star": SEASON_TYPE,
                         "defense_category": "Less Than 6Ft", "per_mode_simple": "Totals",
                         "date_to_nullable": until, "timeout": timeout}),
    }


def raw_folder(stamp: str) -> Path:
    return RAW_DIR / SEASON / "backtest" / stamp


def fetch_raw(timeout: int = 60, pause: float = 1.0, today: str | None = None) -> Path:
    """Download all four tables; write nothing unless all four arrive."""
    stamp = today or date.today().isoformat()
    retrieved_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    frames, bodies, details = {}, {}, {}
    for i, (name, (cls, kw)) in enumerate(request_specs(timeout).items()):
        if i:
            time.sleep(pause)
        print(f"Fetching {name} ({SEASON}, through {AS_OF})...")
        ep = _call_with_retries(lambda cls=cls, kw=kw: cls(**kw), name)
        df = ep.get_data_frames()[0]
        frames[name], bodies[name] = df, ep.nba_response.get_response()
        details[name] = {"endpoint": ep.endpoint, "parameters": dict(ep.parameters),
                         "rows": int(len(df)), "columns": list(map(str, df.columns))}
        print(f"  received {len(df)} rows")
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
        "season_type": SEASON_TYPE, "date_to": AS_OF, "source": SOURCE_LABEL,
        "nba_api_version": _pkg_version("nba_api"), "tables": details}, indent=2),
        encoding="utf-8")
    print(f"Saved raw download to {folder.relative_to(PROJECT_ROOT)}")
    return folder


def latest_raw_folder() -> Path:
    base = RAW_DIR / SEASON / "backtest"
    done = sorted(p for p in base.glob("*") if (p / MANIFEST).exists()) if base.exists() else []
    if not done:
        raise SystemExit(f"No saved backtest download in {base}; run without --from-raw.")
    return done[-1]


def build(folder: Path) -> dict[str, pd.DataFrame]:
    """Processed tables, built with the same transforms as the season files."""
    from src.skill_ingestion import transform_rim
    from src.tracking_ingestion import transform_tracking
    manifest = json.loads((folder / MANIFEST).read_text())
    if manifest.get("date_to") != AS_OF:
        raise SystemExit(f"{folder} was not downloaded through {AS_OF}.")
    raw = {t: pd.read_csv(folder / f"{t}.csv") for t in TABLES}
    out = {}
    for t in ("catch_shoot", "drives", "hustle"):
        out[t], issues = transform_tracking(raw[t], t, SEASON, manifest["retrieved_date"])
        for i in issues:
            print(f"  ! {t}: {i}")
    out["rim_defense"] = transform_rim(raw["rim_defense"], SEASON)
    return out


def out_path(table: str) -> Path:
    return OUT_DIR / f"{OUT_NAMES[table]}.csv"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--from-raw", nargs="?", const="latest", metavar="FOLDER")
    ap.add_argument("--timeout", type=int, default=60)
    args = ap.parse_args(argv)
    if args.from_raw:
        folder = latest_raw_folder() if args.from_raw == "latest" else Path(args.from_raw)
    else:
        try:
            folder = fetch_raw(timeout=args.timeout)
        except RuntimeError as err:
            raise SystemExit(f"\nDownload failed, nothing was saved: {err}")
    tables = build(folder)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for t, df in tables.items():
        df.to_csv(out_path(t), index=False)
        print(f"Wrote {len(df)} players to {out_path(t).relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
