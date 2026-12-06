"""NBA.com player index for a season: draft year/round/pick, size, experience (data only).

One request (``PlayerIndex``), approved by Owen 2026-12-06, for the upside list (draft
pedigree for every current player, rookies included). Same design as the other downloads:
a dated raw folder ``data/raw/<season>/player_index/<YYYY-MM-DD>/`` (never overwritten)
with the response exactly as sent, the table exactly as parsed, and a ``manifest.json``.

Derived file ``data/processed/player_index_<season>.csv``: one row per player with
``draft_year``, ``draft_round``, ``draft_number`` (missing for undrafted players, never 0),
``height_in``, ``weight``, ``position``, ``from_year`` (first NBA season) and team.

Usage (venv active):

    python -m src.player_index --season 2026-27             # 1 request
    python -m src.player_index --season 2026-27 --from-raw  # rebuild, no network
"""
from __future__ import annotations

import argparse
import json
import re
from datetime import date, datetime, timezone
from importlib.metadata import version as _pkg_version
from pathlib import Path

import pandas as pd

from src.data_ingestion import (PROCESSED_DIR, PROJECT_ROOT, RAW_DIR, SOURCE_LABEL,
                                _call_with_retries)

MANIFEST = "manifest.json"
TABLE = "player_index"
REQUIRED = ["PERSON_ID", "PLAYER_FIRST_NAME", "PLAYER_LAST_NAME", "TEAM_ID",
            "TEAM_ABBREVIATION", "POSITION", "HEIGHT", "WEIGHT", "DRAFT_YEAR", "DRAFT_ROUND",
            "DRAFT_NUMBER", "FROM_YEAR"]


def raw_folder(season: str, stamp: str) -> Path:
    return RAW_DIR / season / "player_index" / stamp


def fetch_raw(season: str, timeout: int = 60, today: str | None = None
              ) -> tuple[pd.DataFrame, Path]:
    from nba_api.stats.endpoints import playerindex
    stamp = today or date.today().isoformat()
    retrieved_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    print(f"Fetching player index ({season})...")
    ep = _call_with_retries(lambda: playerindex.PlayerIndex(season=season, timeout=timeout),
                            TABLE)
    df = ep.get_data_frames()[0]
    print(f"  received {len(df)} rows")
    check_columns(df)
    folder, n = raw_folder(season, stamp), 1
    while folder.exists():
        n += 1
        folder = raw_folder(season, f"{stamp}_{n}")
    folder.mkdir(parents=True)
    (folder / f"{TABLE}.response.json").write_text(ep.nba_response.get_response(),
                                                   encoding="utf-8")
    df.to_csv(folder / f"{TABLE}.csv", index=False)
    (folder / MANIFEST).write_text(json.dumps({
        "retrieved_at": retrieved_at, "retrieved_date": stamp, "season": season,
        "source": SOURCE_LABEL, "nba_api_version": _pkg_version("nba_api"),
        "endpoint": ep.endpoint, "parameters": dict(ep.parameters), "rows": int(len(df))},
        indent=2), encoding="utf-8")
    return df, folder


def latest_raw_folder(season: str) -> Path:
    base = RAW_DIR / season / "player_index"
    ok = sorted(p for p in base.glob("*") if p.is_dir() and (p / MANIFEST).exists()
                and (p / f"{TABLE}.csv").exists()) if base.exists() else []
    if not ok:
        raise FileNotFoundError(f"No complete download under {base}. Run without --from-raw.")
    return ok[-1]


def check_columns(df: pd.DataFrame) -> None:
    miss = [c for c in REQUIRED if c not in df.columns]
    if miss:
        raise ValueError(f"Unexpected NBA.com player-index schema: missing {miss}; "
                         f"got {list(df.columns)}")


def _height_in(h) -> float:
    m = re.fullmatch(r"\s*(\d+)-(\d+)\s*", str(h or ""))
    return float(int(m.group(1)) * 12 + int(m.group(2))) if m else float("nan")


def _whole(v) -> float:
    """Draft numbers come as numbers or text ('Undrafted', '', None): keep real ones only."""
    x = pd.to_numeric(v, errors="coerce")
    return float(x) if pd.notna(x) and x > 0 else float("nan")


def transform(raw: pd.DataFrame, season: str, retrieved_date: str) -> pd.DataFrame:
    check_columns(raw)
    df = pd.DataFrame({
        "player_id": pd.to_numeric(raw["PERSON_ID"], errors="coerce"),
        "player_name": (raw["PLAYER_FIRST_NAME"].fillna("").str.strip() + " "
                        + raw["PLAYER_LAST_NAME"].fillna("").str.strip()).str.strip(),
        "team_id": pd.to_numeric(raw["TEAM_ID"], errors="coerce"),
        "team": raw["TEAM_ABBREVIATION"], "position": raw["POSITION"],
        "height": raw["HEIGHT"], "height_in": raw["HEIGHT"].map(_height_in),
        "weight": pd.to_numeric(raw["WEIGHT"], errors="coerce"),
        "draft_year": raw["DRAFT_YEAR"].map(_whole),
        "draft_round": raw["DRAFT_ROUND"].map(_whole),
        "draft_number": raw["DRAFT_NUMBER"].map(_whole),
        "from_year": pd.to_numeric(raw["FROM_YEAR"], errors="coerce"),
    })
    df = df.dropna(subset=["player_id"]).astype({"player_id": "int64"})
    if df["player_id"].duplicated().any():
        raise ValueError("player index lists a player more than once")
    bad = df["draft_round"].notna() & ~df["draft_round"].isin([1.0, 2.0])
    if bad.any():
        raise ValueError(f"unexpected draft rounds: {df.loc[bad, 'draft_round'].unique()}")
    df["season"], df["retrieved_date"] = season, retrieved_date
    return df.sort_values("player_id").reset_index(drop=True)


def output_path(season: str) -> Path:
    return PROCESSED_DIR / f"player_index_{season}.csv"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--season", default="2026-27")
    ap.add_argument("--from-raw", action="store_true")
    args = ap.parse_args(argv)
    if args.from_raw:
        folder = latest_raw_folder(args.season)
        raw = pd.read_csv(folder / f"{TABLE}.csv")
    else:
        raw, folder = fetch_raw(args.season)
        print(f"Saved raw download to {folder.relative_to(PROJECT_ROOT)}")
    manifest = json.loads((folder / MANIFEST).read_text(encoding="utf-8"))
    out = transform(raw, args.season, manifest["retrieved_date"])
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out.to_csv(output_path(args.season), index=False)
    print(f"Players: {len(out)}  drafted: {int(out['draft_number'].notna().sum())}  "
          f"undrafted: {int(out['draft_number'].isna().sum())}")
    print(f"Wrote {output_path(args.season).relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
