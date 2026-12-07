"""Every team's trade exceptions from Spotrac's league-wide page (saved by Owen).

No network. Owen saves ``https://www.spotrac.com/nba/transactions/trade-exceptions``
(2026-12-06: 62 exceptions across 24 teams; OKC's three match the hand-entered
``okc_trade_exceptions.csv`` to the dollar).

* ``--import FILE`` copies the page unchanged to
  ``data/raw/spotrac/trade-exceptions/<YYYY-MM-DD>.html`` (``data/raw/`` is not in git).
* ``--build`` parses the newest saved page into
  ``data/processed/trade_exceptions_<season>.csv``: one row per exception with team slug,
  type, what created it, created / expiry date, original and available amount.

A traded-player exception lasts one year, so ``created`` = expiry minus one year. That date
matters: an exception created before July 1 of the season (e.g. at last February's deadline)
hard-caps the team at the first apron when used (``src.cap_rules``).

Usage:  python -m src.trade_exceptions --import "../NBA Trade Exceptions.html" --build
"""
from __future__ import annotations

import argparse
import html as htmllib
import re
import shutil
from datetime import date
from pathlib import Path

import pandas as pd

from src.data_ingestion import PROCESSED_DIR, PROJECT_ROOT, RAW_DIR

RAW = RAW_DIR / "spotrac" / "trade-exceptions"
COLUMNS = ["team_slug", "team", "type", "created_from", "created", "expires", "original",
           "available", "note"]


def team_slug(name: str) -> str:
    """'LA Clippers' -> 'la-clippers' (same slugs as the salary files)."""
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def _text(cell: str) -> str:
    cell = re.sub(r"<small>.*?</small>|<[^>]+>", " ", cell, flags=re.S)
    return re.sub(r"\s+", " ", htmllib.unescape(cell)).strip()


def _money(cell: str) -> int:
    digits = re.sub(r"[^\d]", "", _text(cell))
    return int(digits) if digits else 0


def parse(page: str) -> pd.DataFrame:
    start, end = page.find("<tbody"), page.find("</tbody>")
    if start < 0 or end < 0:
        raise ValueError("No exceptions table found: is this the trade-exceptions page?")
    rows = []
    for tr in re.findall(r"<tr>(.*?)</tr>", page[start:end], re.S):
        tds = re.findall(r"<td[^>]*>(.*?)</td>", tr, re.S)
        if len(tds) != 6:
            continue
        m = re.search(r'title="([^"]+)">([A-Z]{2,4})</a>', htmllib.unescape(tds[0]))
        if not m:
            raise ValueError(f"Row without a team link: {_text(tds[0])[:80]}")
        expires = pd.to_datetime(_text(tds[3]), format="%b %d, %Y").date()
        detail = _text(tds[2])
        note = "unusable if over 2nd apron" if "unusable if over 2nd Apron" in detail else ""
        rows.append({
            "team_slug": team_slug(m.group(1)), "team": m.group(2), "type": _text(tds[1]),
            "created_from": detail.replace(" - unusable if over 2nd Apron", ""),
            "created": expires.replace(year=expires.year - 1), "expires": expires,
            "original": _money(tds[4]), "available": _money(tds[5]), "note": note})
    if not rows:
        raise ValueError("The exceptions table is empty")
    df = pd.DataFrame(rows, columns=COLUMNS)
    bad = df[df["available"] > df["original"]]
    if len(bad):
        raise ValueError(f"Available above original for: {bad['created_from'].tolist()}")
    return df.sort_values(["team_slug", "available"], ascending=[True, False]).reset_index(
        drop=True)


def import_page(src: Path, today: date | None = None) -> Path:
    RAW.mkdir(parents=True, exist_ok=True)
    dest = RAW / f"{(today or date.today()).isoformat()}.html"
    shutil.copyfile(src, dest)
    return dest


def newest_page() -> Path:
    pages = sorted(RAW.glob("*.html")) if RAW.exists() else []
    if not pages:
        raise FileNotFoundError(f"No saved page under {RAW}. Run with --import FILE first.")
    return pages[-1]


def output_path(season: str) -> Path:
    return PROCESSED_DIR / f"trade_exceptions_{season}.csv"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--import", dest="src", type=Path, help="saved trade-exceptions page")
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--season", default="2026-27")
    args = ap.parse_args(argv)
    if args.src:
        print(f"Saved {import_page(args.src).relative_to(PROJECT_ROOT)}")
    if args.build:
        page = newest_page()
        df = parse(page.read_text(encoding="utf-8", errors="replace"))
        df["source_page"] = page.name
        df.to_csv(output_path(args.season), index=False)
        print(f"{len(df)} exceptions, {df['team_slug'].nunique()} teams "
              f"(${df['available'].sum() / 1e6:,.0f}M available)")
        print(f"Wrote {output_path(args.season).relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
