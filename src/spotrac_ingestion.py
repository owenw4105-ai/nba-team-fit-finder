"""Salaries from Spotrac team "yearly" pages that Owen saves from his browser.

No network: this module never downloads anything. Owen opens
``https://www.spotrac.com/nba/<team-slug>/yearly`` and saves it (Chrome: "Webpage, HTML
Only"; Safari: "Page Source").

Two steps:

* ``--import FILE ...`` copies the saved pages, byte for byte, into a dated folder
  ``data/raw/spotrac/<YYYY-MM-DD>/<team-slug>.html`` (the slug comes from the page's own
  canonical link) and writes ``manifest.json`` (file names, SHA-256, sizes, import time).
  ``data/raw/`` is not in git.
* ``--build`` parses every page in the newest (or given) folder and writes:

  - ``data/processed/salaries_<season>.csv``: one row per player, section and season
    (``active`` / ``dead`` / ``cap_hold`` / ``roster_charge``), with cap hit, status
    (salary, team / player / mutual option, non-guaranteed, UFA, RFA, two-way, estimate)
    and Spotrac's trade-restriction and extension-eligibility text. NBA.com player IDs are added where the name matches
    exactly one player in the league or roster files; ``data/manual/spotrac_id_map.csv``
    overrides; anything unmatched is listed, never guessed.
  - ``data/processed/team_cap_<season>.csv``: one row per team with Spotrac's own totals
    (cap allocations, tax salaries, apron salaries, estimated tax bill) and roster counts.

Checks (a failure stops the build): the page's player rows add up to Spotrac's "Active
Roster" and "Dead Cap" totals, and the row counts match the "(15 + 3 TW)" header.

Usage (venv active, from the project folder):

    python -m src.spotrac_ingestion --import ~/Downloads/*Multi-Year*.html
    python -m src.spotrac_ingestion --build --season 2026-27
"""
from __future__ import annotations

import argparse
import hashlib
import html as htmllib
import json
import re
import shutil
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from html.parser import HTMLParser
from pathlib import Path

import pandas as pd

from src.build_candidates import normalize_name
from src.data_ingestion import PROCESSED_DIR, PROJECT_ROOT, RAW_DIR

SPOTRAC_RAW = RAW_DIR / "spotrac"
ID_MAP_PATH = PROJECT_ROOT / "data" / "manual" / "spotrac_id_map.csv"
ALIASES_PATH = PROJECT_ROOT / "data" / "manual" / "name_aliases.csv"
MANIFEST = "manifest.json"
SECTIONS = {"table_active": "active", "table_dead": "dead", "table_cap-hold": "cap_hold"}
STATUS_CLASSES = {"yv-st-club": "team_option", "yv-st-player": "player_option",
                  "yv-st-mutual": "mutual_option", "yv-st-ufa": "ufa", "yv-st-rfa": "rfa",
                  "yv-st-non-guaranteed": "non_guaranteed"}
SALARY_COLUMNS = ["team_slug", "section", "player_name", "spotrac_id", "nba_player_id",
                  "position", "age", "trade_restriction", "extension_eligible", "season",
                  "cap_hit", "status", "is_estimate", "has_note"]
TEAM_COLUMNS = ["team_slug", "season", "active_roster", "dead_cap", "cap_holds",
                "cap_allocations", "tax_salaries", "apron_salaries", "est_tax_bill",
                "standard_players", "two_way_players", "page_sha256"]
TOTAL_ROWS = {"Active Roster": "active_roster", "Dead Cap": "dead_cap",
              "Cap Holds": "cap_holds", "Total Cap Allocations": "cap_allocations",
              "Tax Salaries": "tax_salaries", "Apron Salaries": "apron_salaries",
              "Est. Tax Bill": "est_tax_bill"}


class SpotracParseError(ValueError):
    pass


# --- HTML → tables ---------------------------------------------------------------------

@dataclass
class Cell:
    attrs: dict
    text: str = ""
    tags: list[str] = field(default_factory=list)   # e.g. "TO", "PO" badges
    href: str = ""


class _TableCollector(HTMLParser):
    """Collects <table id=...> (and the totals table) as rows of Cells."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.tables: dict[str, list[list[Cell]]] = {}
        self.canonical = ""
        self._table: str | None = None
        self._depth = 0
        self._row: list[Cell] | None = None
        self._cell: Cell | None = None
        self._span_stack: list[str] = []

    def handle_starttag(self, tag, attrs):
        a = {k: (v or "") for k, v in attrs}
        if tag == "link" and a.get("rel") == "canonical":
            self.canonical = a.get("href", "")
        if tag == "table":
            if self._table is not None:
                self._depth += 1
            elif a.get("id"):
                self._table, self._depth = a["id"], 0
                self.tables[self._table] = []
            return
        if self._table is None:
            return
        if tag == "tr":
            self._row = []
        elif tag in ("td", "th") and self._row is not None:
            self._cell = Cell(attrs=a)
        elif self._cell is not None:
            if tag == "a" and not self._cell.href and "/player/" in a.get("href", ""):
                self._cell.href = a["href"]
            if tag == "span":
                self._span_stack.append(a.get("class", ""))

    def handle_endtag(self, tag):
        if self._table is None:
            return
        if tag == "table":
            if self._depth:
                self._depth -= 1
            else:
                self._table = None
        elif tag in ("td", "th") and self._cell is not None and self._row is not None:
            self._cell.text = re.sub(r"\s+", " ", self._cell.text).strip()
            self._row.append(self._cell)
            self._cell = None
        elif tag == "tr" and self._row is not None:
            if self._row:
                self.tables[self._table].append(self._row)
            self._row = None
        elif tag == "span" and self._span_stack and self._cell is not None:
            self._span_stack.pop()

    def handle_data(self, data):
        if self._cell is None:
            return
        if self._span_stack and "yv-tag" in self._span_stack[-1].split():
            self._cell.tags.append(data.strip())
        self._cell.text += data


def _money(text: str) -> int | None:
    t = (text or "").strip().replace(",", "").replace("$", "")
    if not t:
        return None
    m = re.fullmatch(r"(-?\d+)", t)
    if not m:
        raise SpotracParseError(f"Not a dollar amount: {text!r}")
    return int(m.group(1))


def _export(cell: Cell) -> str:
    return htmllib.unescape(cell.attrs.get("data-export", "")).strip()


def _status(cell: Cell) -> str:
    classes = cell.attrs.get("class", "").split()
    for cls, name in STATUS_CLASSES.items():
        if cls in classes:
            return name
    if "Two-Way" in cell.text:
        return "two_way"
    if _export(cell):
        return "salary"   # signed salary; the yearly page doesn't show guarantees
    return ""


@dataclass
class TeamPage:
    team_slug: str
    seasons: list[str]
    rows: pd.DataFrame
    totals: dict[str, int | None]
    header_counts: tuple[int, int] | None


def parse_team_page(html_text: str) -> TeamPage:
    p = _TableCollector()
    p.feed(html_text)
    m = re.search(r"spotrac\.com/nba/([a-z0-9-]+)/yearly", p.canonical)
    if not m:
        raise SpotracParseError("Not a Spotrac team yearly page (no canonical team link).")
    slug = m.group(1)
    if "table_active" not in p.tables:
        raise SpotracParseError(f"{slug}: no active-roster table in the saved page. Was it "
                                "saved as 'Webpage, HTML Only' / 'Page Source'?")

    head = p.tables["table_active"][0]
    labels = [c.text for c in head]
    seasons = [t for t in labels if re.fullmatch(r"\d{4}-\d{2}", t)]
    first_season_col = labels.index(seasons[0])
    hc = re.search(r"\((\d+)\s*\+\s*(\d+)\s*TW\)", labels[0])
    header_counts = (int(hc.group(1)), int(hc.group(2))) if hc else None

    records = []
    for table_id, section in SECTIONS.items():
        for row in p.tables.get(table_id, [])[1:]:
            name = _export(row[0]) or row[0].text
            sid = re.search(r"/id/(\d+)/", row[0].href)
            sect = section if sid or section != "cap_hold" else "roster_charge"
            restr, ext = _export(row[3]), _export(row[4])
            for season, cell in zip(seasons, row[first_season_col:]):
                status = _status(cell)
                hit = _money(_export(cell))
                if hit is None and status == "non_guaranteed":
                    # shown as "$0NG" with no export value: a $0 current cap hit
                    amt = re.match(r"\$([\d,]+)", cell.text)
                    hit = _money(amt.group(1)) if amt else None
                if hit is None and not status:
                    continue
                records.append({
                    "team_slug": slug, "section": sect, "player_name": name,
                    "spotrac_id": int(sid.group(1)) if sid else pd.NA,
                    "position": row[1].text, "age": pd.to_numeric(row[2].text, errors="coerce"),
                    "trade_restriction": restr, "extension_eligible": ext,
                    "season": season, "cap_hit": hit, "status": status,
                    "is_estimate": "is-est" in cell.attrs.get("class", "").split(),
                    "has_note": "+" in cell.text.replace("$", ""),
                })
    rows = pd.DataFrame.from_records(records, columns=[c for c in SALARY_COLUMNS
                                                       if c != "nba_player_id"])
    rows["cap_hit"] = rows["cap_hit"].astype("Int64")
    rows["spotrac_id"] = rows["spotrac_id"].astype("Int64")

    # The totals table has its own section header rows ("Luxury Tax ... 2026-27 ...");
    # read each value from the column under the first season in the nearest header.
    totals: dict[str, int | None] = {}
    col = None
    for row in p.tables.get("yearly_totals", []):
        texts = [c.text for c in row]
        if seasons[0] in texts:
            col = texts.index(seasons[0])
            continue
        if texts[0] in TOTAL_ROWS and col is not None and len(row) > col:
            totals[TOTAL_ROWS[texts[0]]] = _money(row[col].text)
    return TeamPage(slug, seasons, rows, totals, header_counts)


def validate_team_page(page: TeamPage, season: str) -> list[str]:
    """Problems that should stop the build (empty list = fine)."""
    probs = []
    if season not in page.seasons:
        return [f"{page.team_slug}: page has no {season} column (seasons: {page.seasons})"]
    cur = page.rows[page.rows["season"] == season]
    for section, key in (("active", "active_roster"), ("dead", "dead_cap")):
        got = int(cur.loc[cur["section"] == section, "cap_hit"].fillna(0).sum())
        want = page.totals.get(key)
        if want is None and section == "dead" and got == 0:
            continue
        if want != got:
            probs.append(f"{page.team_slug}: {section} rows add up to ${got:,} but the "
                         f"page total is {want if want is None else f'${want:,}'}")
    if page.header_counts:
        act = cur[cur["section"] == "active"]
        tw = int((act["status"] == "two_way").sum())
        std = act["player_name"].nunique() - tw
        if (std, tw) != page.header_counts:
            probs.append(f"{page.team_slug}: found {std} standard + {tw} two-way players, "
                         f"page header says {page.header_counts[0]} + {page.header_counts[1]}")
    return probs


# --- NBA.com IDs -------------------------------------------------------------------------

_APOSTROPHES = str.maketrans({"\u2019": "'", "\u2018": "'", "\u02bc": "'", "`": "'"})


def match_key(name) -> str:
    """Name key for matching Spotrac to NBA.com spellings.

    Builds on v1's ``normalize_name`` (left unchanged) and additionally:
    curly apostrophes count as straight ones ("Jae\u2019Sean" = "Jae'Sean"), and initials
    match with or without dots ("C.J. McCollum" = "CJ McCollum").
    """
    if not isinstance(name, str):
        return ""
    s = normalize_name(name.translate(_APOSTROPHES))
    return re.sub(r"\b([a-z]) (?=[a-z]\b)", r"\1", s)


def match_nba_ids(rows: pd.DataFrame, people: pd.DataFrame,
                  id_map: pd.DataFrame | None = None,
                  aliases: pd.DataFrame | None = None) -> tuple[pd.Series, list[str]]:
    """NBA.com player_id per row: manual ID map first, then a unique name match.

    ``aliases`` (columns ``spotrac_name``, ``nba_name``) handles nicknames such as
    "Herb Jones" -> "Herbert Jones". Ambiguous or missing names stay unmatched.
    """
    by_name = (people.assign(_n=people["player_name"].map(match_key))
               .drop_duplicates(["player_id"]).groupby("_n")["player_id"].apply(list))
    manual = {}
    if id_map is not None and len(id_map):
        manual = dict(zip(id_map["spotrac_id"].astype("int64"),
                          id_map["nba_player_id"].astype("int64")))
    alias = {}
    if aliases is not None and len(aliases):
        alias = {match_key(a): match_key(b)
                 for a, b in zip(aliases["spotrac_name"], aliases["nba_name"])}
    ids, unmatched = [], {}
    for _, r in rows.iterrows():
        sid = r["spotrac_id"]
        if pd.notna(sid) and int(sid) in manual:
            ids.append(manual[int(sid)])
            continue
        key = match_key(r["player_name"])
        hits = by_name.get(alias.get(key, key), [])
        if len(hits) == 1:
            ids.append(int(hits[0]))
        else:
            ids.append(pd.NA)
            if r["section"] == "active":
                why = "no match" if not hits else f"{len(hits)} players share this name"
                unmatched[(r["player_name"], r["team_slug"])] = why
    problems = [f"{n} ({t}): {why}" for (n, t), why in sorted(unmatched.items())]
    return pd.Series(ids, index=rows.index, dtype="Int64"), problems


# --- files ---------------------------------------------------------------------------------

def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def import_pages(files: list[Path], raw_root: Path = SPOTRAC_RAW,
                 today: date | None = None) -> Path:
    """Copy saved pages unchanged into raw_root/<date>/<slug>.html and write a manifest."""
    folder = raw_root / (today or date.today()).isoformat()
    entries = []
    for f in files:
        page = parse_team_page(f.read_text(encoding="utf-8", errors="replace"))
        folder.mkdir(parents=True, exist_ok=True)
        dest = folder / f"{page.team_slug}.html"
        shutil.copyfile(f, dest)
        entries.append({"team_slug": page.team_slug, "file": dest.name,
                        "original_name": f.name, "bytes": dest.stat().st_size,
                        "sha256": _sha256(dest)})
    old = {}
    mpath = folder / MANIFEST
    if mpath.exists():
        old = {e["team_slug"]: e for e in json.loads(mpath.read_text())["pages"]}
    old.update({e["team_slug"]: e for e in entries})
    mpath.write_text(json.dumps({
        "source": "Spotrac team yearly pages, saved by hand from a browser",
        "imported_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "pages": sorted(old.values(), key=lambda e: e["team_slug"]),
    }, indent=2) + "\n")
    return folder


def newest_raw_folder(raw_root: Path = SPOTRAC_RAW) -> Path:
    folders = sorted(p for p in raw_root.glob("????-??-??") if p.is_dir())
    if not folders:
        raise FileNotFoundError(f"No saved Spotrac pages under {raw_root}. "
                                "Run --import first.")
    return folders[-1]


def build(folder: Path, season: str, people: pd.DataFrame,
          id_map: pd.DataFrame | None = None, aliases: pd.DataFrame | None = None
          ) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Parse every page in ``folder``. Returns (salaries, team_cap, unmatched names)."""
    pages = sorted(folder.glob("*.html"))
    if not pages:
        raise FileNotFoundError(f"No .html pages in {folder}")
    all_rows, teams, problems = [], [], []
    for path in pages:
        page = parse_team_page(path.read_text(encoding="utf-8", errors="replace"))
        problems += validate_team_page(page, season)
        all_rows.append(page.rows)
        cur = page.rows[(page.rows["season"] == season) & (page.rows["section"] == "active")]
        tw = int((cur["status"] == "two_way").sum())
        teams.append({"team_slug": page.team_slug, "season": season, **page.totals,
                      "standard_players": cur["player_name"].nunique() - tw,
                      "two_way_players": tw, "page_sha256": _sha256(path)})
    if problems:
        raise SpotracParseError("Spotrac pages failed checks:\n  " + "\n  ".join(problems))
    salaries = pd.concat(all_rows, ignore_index=True)
    salaries["nba_player_id"], unmatched = match_nba_ids(salaries, people, id_map, aliases)
    salaries = salaries[SALARY_COLUMNS].sort_values(
        ["team_slug", "section", "player_name", "season"], kind="mergesort")
    team_cap = pd.DataFrame(teams).reindex(columns=TEAM_COLUMNS)
    for c in TEAM_COLUMNS[2:9]:
        team_cap[c] = team_cap[c].astype("Int64")
    return salaries.reset_index(drop=True), team_cap, unmatched


def load_people(season_stats: str = "2025-26", current: str = "2026-27") -> pd.DataFrame:
    """Names + NBA.com IDs: last season's league file, the OKC roster file, and (if
    downloaded) this season's players-to-date file, which covers rookies and players who
    missed last season."""
    frames = []
    for p in (PROCESSED_DIR / f"league_players_{season_stats}.csv",
              PROCESSED_DIR / "okc_roster.csv",
              PROCESSED_DIR / f"players_{current}_to_date.csv"):
        if p.exists():
            frames.append(pd.read_csv(p, usecols=["player_id", "player_name"]))
    return pd.concat(frames, ignore_index=True) if frames else \
        pd.DataFrame(columns=["player_id", "player_name"])


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--import", dest="files", nargs="+", type=Path,
                    help="saved Spotrac yearly pages to copy into data/raw/spotrac/<today>/")
    ap.add_argument("--build", action="store_true", help="parse saved pages into CSVs")
    ap.add_argument("--season", default="2026-27")
    ap.add_argument("--raw", type=Path, help="raw folder to build from (default: newest)")
    args = ap.parse_args(argv)
    if not args.files and not args.build:
        ap.error("nothing to do: give --import FILE ... and/or --build")
    if args.files:
        folder = import_pages(args.files)
        print(f"Imported {len(args.files)} page(s) into {folder.relative_to(PROJECT_ROOT)}")
    if args.build:
        folder = args.raw or newest_raw_folder()
        id_map = pd.read_csv(ID_MAP_PATH) if ID_MAP_PATH.exists() else None
        aliases = pd.read_csv(ALIASES_PATH) if ALIASES_PATH.exists() else None
        salaries, team_cap, unmatched = build(folder, args.season, load_people(), id_map,
                                              aliases)
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        s_path = PROCESSED_DIR / f"salaries_{args.season}.csv"
        t_path = PROCESSED_DIR / f"team_cap_{args.season}.csv"
        salaries.to_csv(s_path, index=False)
        team_cap.to_csv(t_path, index=False)
        cur = salaries[(salaries["season"] == args.season) & (salaries["section"] == "active")]
        print(f"Teams: {len(team_cap)}  players this season: {cur['player_name'].nunique()}")
        print(f"Wrote {s_path.relative_to(PROJECT_ROOT)} and {t_path.relative_to(PROJECT_ROOT)}")
        print(f"No NBA.com ID ({len(unmatched)}; rookies/new players are expected here):")
        for u in unmatched:
            print("  -", u)


if __name__ == "__main__":
    main()
