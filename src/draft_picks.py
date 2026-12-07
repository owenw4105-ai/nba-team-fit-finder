"""Every team's future draft picks from Spotrac's league page (saved by Owen).

No network. Owen saves ``https://www.spotrac.com/nba/draft/future-picks`` (2026-12-06:
628 entries, 420 distinct picks, 2027-2033; OKC's rows match the hand-made
``okc_draft_picks.csv``). The page has both rounds in one table, so one save is enough.

* ``--import FILE`` copies the page unchanged to
  ``data/raw/spotrac/future-picks/<YYYY-MM-DD>.html`` (``data/raw/`` is not in git).
* ``--build`` parses the newest saved page into ``data/processed/draft_picks_<season>.csv``:
  one row per pick per team with a claim on it.

Columns: ``holder`` (team listing the pick), ``year``, ``round``, ``original`` (team whose
pick it is), ``status`` and Spotrac's ``note``.

status
  owned        the holder gets this pick outright
  owed         the holder's own pick, owed elsewhere (``owed_to``); worth nothing to it
  conditional  protections, pools ("most favorable of ...") or other conditions
  swap         swap rights
  forfeit      taken away by the league

This module only reads the page. ``src.pick_values`` turns the notes into odds and value.

Usage:  python -m src.draft_picks --import "../NBA_Future_Draft_Picks.html" --build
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

RAW = RAW_DIR / "spotrac" / "future-picks"
COLUMNS = ["holder", "year", "round", "original", "status", "owed_to", "own", "note"]
TOKEN = re.compile(r'<button type="button" class="fp-token ([^"]*)" data-dt-tip="([^"]*)"'
                   r'(?: data-dt-tip-note="([^"]*)")?')


def _status(classes: str, note: str) -> str:
    if "is-elsewhere" in classes.split():
        return "owed"
    if "FORFEIT" in note.upper():
        return "forfeit"
    if note.startswith("Swap rights"):
        return "swap"
    if "is-conditional" in classes.split():
        return "conditional"
    return "owned"


def parse(page: str) -> pd.DataFrame:
    start = page.find('<table class="fp-table"')
    if start < 0:
        raise ValueError("No future-picks table found: is this Spotrac's future draft picks page?")
    table = page[start:page.find("</table>", start)]
    years = [int(y) for y in re.findall(r'<th scope="col" class="fp-c">(\d{4})</th>', table)]
    if not years:
        raise ValueError("No year columns in the future-picks table")
    rows = []
    body = table[table.find("<tbody"):]
    for tr in re.findall(r"<tr>(.*?)</tr>", body, re.S):
        m = re.search(r'class="fp-team".*?<span>([A-Z]{2,4})</span>', tr, re.S)
        if not m:
            continue
        holder = m.group(1)
        cells = re.findall(r'<td class="fp-c">(.*?)</td>', tr, re.S)
        for year, td in zip(years, cells):
            for classes, tip, note in TOKEN.findall(td):
                tip = htmllib.unescape(tip)
                note = htmllib.unescape(note or "").replace("\n", " | ").strip()
                t = re.match(r"(\d{4}) ([A-Z]{2,4}) (1st|2nd)", tip)
                if not t:
                    raise ValueError(f"Unreadable pick label: {tip!r}")
                if int(t.group(1)) != year:
                    raise ValueError(f"{tip!r} sits in the {year} column")
                status = _status(classes, note)
                owed = re.match(r"Owed to ([A-Z]{2,4})", note)
                rows.append({
                    "holder": holder, "year": year, "round": 1 if t.group(3) == "1st" else 2,
                    "original": t.group(2), "status": status,
                    "owed_to": owed.group(1) if owed else "",
                    "own": "is-own" in classes.split(), "note": note})
    if not rows:
        raise ValueError("The future-picks table is empty")
    df = pd.DataFrame(rows, columns=COLUMNS)
    if df["holder"].nunique() != 30:
        raise ValueError(f"Expected 30 teams, found {df['holder'].nunique()}")
    return df.sort_values(["holder", "year", "round", "original"]).reset_index(drop=True)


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
    return PROCESSED_DIR / f"draft_picks_{season}.csv"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--import", dest="src", type=Path, help="saved future draft picks page")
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
        counts = df["status"].value_counts().to_dict()
        print(f"{len(df)} pick entries, {df['holder'].nunique()} teams, "
              f"{df['year'].min()}-{df['year'].max()}: {counts}")
        print(f"Wrote {output_path(args.season).relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
