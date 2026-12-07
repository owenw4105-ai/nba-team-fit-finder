"""League injury list from ESPN's NBA injuries page (saved by Owen). No network.

Owen saves ``https://www.espn.com/nba/injuries`` (2026-12-06). The page lists every team's
injured players with status (Out / Day-To-Day), ESPN's estimated return date and a dated
note. The official NBA injury report has no return dates and comes as a PDF, so this page
is the default source; a team's hand-set file (OKC: ``okc_availability.csv``) still wins.

* ``--import FILE`` copies the page unchanged to
  ``data/raw/espn/injuries/<YYYY-MM-DD>.html`` (``data/raw/`` is not in git).
* ``--build`` writes ``data/processed/injuries_<season>.csv`` with the status mapped to the
  needs step's words:

  - *Out* for two weeks or less -> ``short_absence`` (treated as available: a few games
    isn't worth a trade, and ESPN lists many one-game absences as "Out");
  - *Out*, back later but before the trade deadline -> ``out_short`` (a need only until he
    returns);
  - *Out*, back after the deadline or no date -> ``out_long``;
  - *Day-To-Day* -> ``day_to_day`` (treated as available: not worth a trade).

ESPN shows return dates without a year ("Dec 8", "Mar 17"). A date more than a week before
the page date belongs to next year ("Oct 1" on a December page = next season, i.e. out for
the season).

Usage:  python -m src.injuries --import "../NBA Injury Status - 2026-27 Season - ESPN.html" --build
"""
from __future__ import annotations

import argparse
import html as htmllib
import re
import shutil
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd

from src.availability import TRADE_DEADLINE
from src.data_ingestion import PROCESSED_DIR, PROJECT_ROOT, RAW_DIR

RAW = RAW_DIR / "espn" / "injuries"
COLUMNS = ["team_slug", "team_name", "player_name", "espn_id", "position", "status_espn",
           "est_return", "status", "comment"]


def team_slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def _text(cell: str) -> str:
    return re.sub(r"\s+", " ", htmllib.unescape(re.sub(r"<[^>]+>", " ", cell))).strip()


def return_date(text: str, page_date: date) -> date | None:
    """'Mar 17' on a page from Dec 6, 2026 -> 2027-03-17. None when there's no date."""
    text = (text or "").strip()
    try:
        d = datetime.strptime(f"{text} {page_date.year}", "%b %d %Y").date()
    except ValueError:
        return None
    return d.replace(year=d.year + 1) if d < page_date - timedelta(days=7) else d


SHORT_ABSENCE_DAYS = 14


def map_status(status_espn: str, ret: date | None, page_date: date,
               deadline: date = TRADE_DEADLINE) -> str:
    s = status_espn.lower()
    if "day" in s:
        return "day_to_day"
    if ret is not None and ret <= page_date + timedelta(days=SHORT_ABSENCE_DAYS):
        return "short_absence"
    if ret is not None and ret <= deadline:
        return "out_short"
    return "out_long"


def parse(page: str, page_date: date) -> pd.DataFrame:
    blocks = page.split('class="ResponsiveTable Table__league-injuries"')[1:]
    if not blocks:
        raise ValueError("No injury tables found: is this ESPN's NBA injuries page?")
    rows = []
    for b in blocks:
        team = re.search(r'injuries__teamName[^>]*>([^<]+)<', b)
        if not team:
            raise ValueError("Injury table without a team name")
        tname = htmllib.unescape(team.group(1)).strip()
        body = b[b.find("<tbody"):b.find("</tbody>")]
        for tr in re.findall(r"<tr[^>]*>(.*?)</tr>", body, re.S):
            tds = re.findall(r"<td[^>]*>(.*?)</td>", tr, re.S)
            if len(tds) != 5:
                continue
            pid = re.search(r"/player/_/id/(\d+)/", tds[0])
            ret = return_date(_text(tds[2]), page_date)
            status_espn = _text(tds[3])
            rows.append({"team_slug": team_slug(tname), "team_name": tname,
                         "player_name": _text(tds[0]),
                         "espn_id": int(pid.group(1)) if pid else None,
                         "position": _text(tds[1]), "status_espn": status_espn,
                         "est_return": ret, "status": map_status(status_espn, ret, page_date),
                         "comment": _text(tds[4])})
    return pd.DataFrame(rows, columns=COLUMNS)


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
    return PROCESSED_DIR / f"injuries_{season}.csv"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--import", dest="src", type=Path, help="saved ESPN injuries page")
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--season", default="2026-27")
    args = ap.parse_args(argv)
    if args.src:
        print(f"Saved {import_page(args.src).relative_to(PROJECT_ROOT)}")
    if args.build:
        page = newest_page()
        page_date = date.fromisoformat(page.stem[:10])
        df = parse(page.read_text(encoding="utf-8", errors="replace"), page_date)
        df["page_date"] = page_date.isoformat()
        df.to_csv(output_path(args.season), index=False)
        print(f"{len(df)} injured players on {df['team_slug'].nunique()} teams "
              f"(page date {page_date})")
        print(df["status"].value_counts().to_string())
        print(f"Wrote {output_path(args.season).relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
