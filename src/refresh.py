"""One command to bring the app up to date (h5).

    python -m src.refresh                 rebuild everything from what's already saved
    python -m src.refresh --download      first get fresh NBA.com stats (about 25 requests)
    python -m src.refresh --dry-run       list the steps, run nothing

NBA.com downloads happen only with ``--download``. They are the requests already approved
(2026-12-06), each saved in its own dated raw folder:

    current_season   2   season-to-date minutes, standings
    player_index     1   rookies, draft info
    skill_ingestion  4   box, advanced, pull-up, rim defense (this season)
    playtypes       11   play types (this season)
    tracking         3   catch-and-shoot, drives, hustle (this season)

Pages saved by hand from a browser (Spotrac salaries, trade exceptions, future picks; ESPN
injuries) can't be downloaded. Save a new copy into the folder above the project
(``~/Documents/NBA Fit Finder/``) and the refresh imports it if it's newer than the last
import. Spotrac salary pages (30 team pages) are not auto-imported; their age is reported.

Then everything is rebuilt offline, in order. A step that fails stops the steps after it
(they depend on it). At the end: what changed in each team's top targets, written to
``data/refresh_log/<date>.txt``.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import time
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Callable

import pandas as pd

from src.data_ingestion import PROCESSED_DIR, PROJECT_ROOT

SEASON = "2026-27"
LAST = "2025-26"
SAVED_PAGES_DIR = PROJECT_ROOT.parent          # ~/Documents/NBA Fit Finder/
LOG_DIR = PROJECT_ROOT / "data" / "refresh_log"
STALE_DAYS = 7


@dataclass
class Step:
    name: str
    module: str                 # src.<module>.main(argv)
    argv: list[str]
    network: bool = False       # makes NBA.com requests


def plan(download: bool, season: str = SEASON) -> list[Step]:
    """The steps in order. The NBA.com steps run only with --download (each also rebuilds
    its processed file); without it, the processed files already on disk are used."""
    s = ["--season", season]
    fetch = [
        Step("Season-to-date minutes and standings", "current_season", s, True),
        Step("Player index (rookies, draft info)", "player_index", s, True),
        Step("Box, advanced, pull-up, rim defense", "skill_ingestion", s, True),
        Step("Play types", "playtype_ingestion", s, True),
        Step("Tracking (catch-and-shoot, drives, hustle)", "tracking_ingestion", s, True),
        Step("Team stats (beside the needs)", "team_stats", s, True),
    ]
    steps = (fetch if download else []) + [
        Step("Salaries (Spotrac)", "spotrac_ingestion", ["--build"] + s),
        Step("Injuries (ESPN)", "injuries", ["--build"] + s),
        Step("Trade exceptions (Spotrac)", "trade_exceptions", ["--build"] + s),
        Step("Draft picks (Spotrac)", "draft_picks", ["--build"] + s),
        Step("Roles", "roles", s),
        Step("Skill scores", "skills", []),
        Step("Role scores (0-100)", "role_scores", s),
        Step("Needs, all teams", "needs", ["--all"] + s),
        Step("Needs, OKC", "needs", s),
        Step("Team stats beside the needs (saved download)", "team_stats",
             ["--from-raw"] + s),
        Step("Budgets and keep tiers", "league_budgets", s),
        Step("Pick values", "pick_values", s),
        Step("Targets and upside, all teams", "league_targets", s),
        Step("Season stats (this season and last)", "season_stats", s),
    ]
    return steps


# --- pages saved by hand ------------------------------------------------------------------

@dataclass
class Page:
    label: str
    module: str
    patterns: tuple[str, ...]


PAGES = [
    Page("ESPN injuries", "injuries", ("*Injur*.html",)),
    Page("Spotrac trade exceptions", "trade_exceptions", ("*Trade*Exception*.html",)),
    Page("Spotrac future picks", "draft_picks", ("*Future*Draft*Pick*.html",
                                                 "*Future_Draft_Pick*.html")),
]


def newest_saved(folder: Path, patterns: tuple[str, ...]) -> Path | None:
    files = {p for pat in patterns for p in folder.glob(pat) if p.is_file()}
    return max(files, key=lambda p: p.stat().st_mtime) if files else None


def last_import(module) -> Path | None:
    try:
        return module.newest_page()
    except (FileNotFoundError, ValueError):
        return None


def import_new_pages(folder: Path = SAVED_PAGES_DIR, log=print) -> list[str]:
    """Import a saved page when it's newer than the last imported copy. Returns notes."""
    import importlib
    notes = []
    for page in PAGES:
        mod = importlib.import_module(f"src.{page.module}")
        saved = newest_saved(folder, page.patterns)
        last = last_import(mod)
        if saved and (last is None or saved.stat().st_mtime > last.stat().st_mtime):
            dest = mod.import_page(saved)
            notes.append(f"{page.label}: imported {saved.name}")
            log(f"  imported {saved.name} -> {_rel(dest)}")
    return notes


def _rel(p: Path) -> str:
    try:
        return str(p.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(p)


def page_ages(today: date | None = None) -> dict[str, int | None]:
    """Days since each hand-saved source was last imported (None: never)."""
    import importlib

    from src import spotrac_ingestion as sp
    today = today or date.today()
    out = {}
    for page in PAGES:
        last = last_import(importlib.import_module(f"src.{page.module}"))
        out[page.label] = _age(last, today)
    try:
        out["Spotrac salaries"] = _age(sp.newest_raw_folder(), today)
    except (FileNotFoundError, ValueError):
        out["Spotrac salaries"] = None
    return out


def _age(path: Path | None, today: date) -> int | None:
    if path is None:
        return None
    try:
        d = date.fromisoformat(path.stem[:10] if path.suffix else path.name[:10])
    except ValueError:
        d = datetime.fromtimestamp(path.stat().st_mtime).date()
    return (today - d).days


def stale_warnings(ages: dict[str, int | None], limit: int = STALE_DAYS) -> list[str]:
    out = []
    for label, days in ages.items():
        if days is None:
            out.append(f"{label}: never imported")
        elif days > limit:
            out.append(f"{label}: last saved {days} days ago; save a fresh copy")
    return out


# --- running ------------------------------------------------------------------------------

@dataclass
class Result:
    step: Step
    ok: bool
    seconds: float
    error: str = ""
    output: str = ""


def run_step(step: Step, runner: Callable[[str, list[str]], None] | None = None) -> Result:
    """Run one step's main(argv), capturing its output. Never raises."""
    import importlib
    runner = runner or (lambda m, a: importlib.import_module(f"src.{m}").main(a))
    buf, t0 = io.StringIO(), time.time()
    try:
        with contextlib.redirect_stdout(buf):
            runner(step.module, step.argv)
        return Result(step, True, time.time() - t0, output=buf.getvalue())
    except SystemExit as e:                       # argparse errors
        if e.code in (0, None):
            return Result(step, True, time.time() - t0, output=buf.getvalue())
        return Result(step, False, time.time() - t0, f"exited with {e.code}", buf.getvalue())
    except Exception as e:                        # noqa: BLE001 - report, don't crash
        return Result(step, False, time.time() - t0, f"{type(e).__name__}: {e}",
                      buf.getvalue())


def run_all(steps: list[Step], runner=None, log=print) -> list[Result]:
    """Run in order; stop at the first failure (later steps depend on earlier ones)."""
    results = []
    for i, step in enumerate(steps, 1):
        log(f"[{i}/{len(steps)}] {step.name}" + (" (NBA.com)" if step.network else ""))
        r = run_step(step, runner)
        results.append(r)
        if not r.ok:
            log(f"  FAILED: {r.error}")
            tail = r.output.strip().splitlines()[-5:]
            for line in tail:
                log(f"    {line}")
            log(f"  Stopped. Steps after this one were not run.")
            break
        log(f"  ok ({r.seconds:.0f}s)")
    return results


# --- what changed ---------------------------------------------------------------------------

def top_by_team(targets: pd.DataFrame, n: int = 10) -> dict[str, list[str]]:
    if not len(targets):
        return {}
    t = targets.sort_values("score", ascending=False).groupby("buyer").head(n)
    return {b: g["player_name"].tolist() for b, g in t.groupby("buyer", sort=True)}


def changes(before: pd.DataFrame, after: pd.DataFrame, n: int = 10) -> list[str]:
    """One line per team: top 3 now, and who left or joined the top n."""
    old, new = top_by_team(before, n), top_by_team(after, n)
    lines = []
    for team in sorted(new):
        now, was = new[team], old.get(team, [])
        gone = [p for p in was if p not in now]
        came = [p for p in now if p not in was]
        top3 = ", ".join(now[:3])
        if not was:
            lines.append(f"{team}: top 3 {top3} (new)")
        elif not gone and now[:3] == was[:3]:
            lines.append(f"{team}: top 3 same ({top3})")
        else:
            bits = [f"top 3 {top3}" + ("" if now[:3] == was[:3] else " (changed)")]
            if came:
                bits.append("in: " + ", ".join(came))
            if gone:
                bits.append("out: " + ", ".join(gone))
            lines.append(f"{team}: " + "; ".join(bits))
    return lines


def report(results: list[Result], change_lines: list[str], warnings: list[str],
           notes: list[str], download: bool, when: datetime | None = None) -> str:
    when = when or datetime.now()
    ok = all(r.ok for r in results)
    head = [f"Fit Finder refresh, {when:%Y-%m-%d %H:%M}",
            f"Mode: {'download + rebuild' if download else 'rebuild from saved files'}",
            f"Result: {'all steps ok' if ok else 'STOPPED at ' + results[-1].step.name}",
            ""]
    body = [f"  {'ok ' if r.ok else 'FAIL'} {r.step.name} ({r.seconds:.0f}s)"
            + (f": {r.error}" if r.error else "") for r in results]
    parts = head + ["Steps:"] + body
    if notes:
        parts += ["", "Imported:"] + [f"  {x}" for x in notes]
    if warnings:
        parts += ["", "Check:"] + [f"  {x}" for x in warnings]
    if change_lines:
        parts += ["", "Top targets by team (top 10 compared with before):"] + \
                 [f"  {x}" for x in change_lines]
    return "\n".join(parts) + "\n"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--download", action="store_true",
                    help="get fresh NBA.com stats first (about 25 requests)")
    ap.add_argument("--dry-run", action="store_true", help="list the steps, run nothing")
    ap.add_argument("--season", default=SEASON)
    args = ap.parse_args(argv)
    steps = plan(args.download, args.season)
    if args.dry_run:
        for i, s in enumerate(steps, 1):
            print(f"{i:>2}. {s.name}: python -m src.{s.module} {' '.join(s.argv)}"
                  + ("   <- NBA.com" if s.network else ""))
        print(f"\nNBA.com requests: {'about 25' if args.download else 'none'}")
        return

    print("Saved pages:")
    notes = import_new_pages()
    if not notes:
        print("  nothing new to import")
    targets_path = PROCESSED_DIR / f"league_targets_{args.season}.csv"
    before = pd.read_csv(targets_path) if targets_path.exists() else pd.DataFrame()
    print()
    results = run_all(steps)
    after = pd.read_csv(targets_path) if targets_path.exists() else pd.DataFrame()
    text = report(results, changes(before, after) if results[-1].ok else [],
                  stale_warnings(page_ages()), notes, args.download)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    out = LOG_DIR / f"{date.today().isoformat()}.txt"
    n = 1
    while out.exists():
        n += 1
        out = LOG_DIR / f"{date.today().isoformat()}_{n}.txt"
    out.write_text(text, encoding="utf-8")
    print("\n" + text)
    print(f"Saved {_rel(out)}")


if __name__ == "__main__":
    main()
