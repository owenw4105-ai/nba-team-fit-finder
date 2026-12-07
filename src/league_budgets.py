"""Budgets and keep tiers for all 30 teams (market map, step 1). Data only: the app and the
OKC ranking don't use this yet.

For every team:

* **Cap position** and the **line it won't cross**: the second apron for teams below it
  (the rule OKC uses); a team already above it can't add salary at all, so its line is its
  current apron salary.
* **Trade exceptions** from Spotrac's league-wide page (``trade_exceptions_<season>.csv``).
  Exceptions created before July 1 hard-cap a team at the first apron when used; the cap
  rules apply that per trade.
* **Keep tiers** for its own players, automatic unless the team has a hand-set file
  (OKC: ``data/manual/okc_keep_tiers.csv``). The automatic rules reuse the deadline
  evidence (contender cores and recent high picks almost never moved):

  - *untouchable*: top-3 in minutes this season, a near-max deal (20%+ of the cap), or a
    poison pill (can't be traded);
  - *prefer to keep*: a top-10 pick from the last 4 drafts, or this year's first-rounder
    already playing 15+ mpg;
  - *available*: everyone else on a standard contract. Two-way players carry no salary
    for matching and are left out.

  For OKC the automatic rules give exactly Owen's six untouchables; Owen additionally keeps
  Hartenstein, Caruso, Sorber and Jaylin Williams.

Outputs: ``data/processed/budgets_<season>.csv`` (one row per team) and
``data/processed/keep_tiers_<season>.csv`` (one row per player on a standard contract).

Not handled yet (said so in the output, not guessed): draft picks for teams other than
OKC, and the 2-month no-aggregation rule for players other teams acquired by trade.

Usage:  python -m src.league_budgets
"""
from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

import pandas as pd

from src.availability import (KEEP_AVAILABLE, KEEP_PREFER, KEEP_UNTOUCHABLE, MANUAL_DIR,
                              Budget, _restriction_date, team_posture)
from src.cap_config import CapYear, cap_year
from src.cap_rules import TeamCap, TradeException, cap_position, luxury_tax
from src.data_ingestion import PROCESSED_DIR, PROJECT_ROOT

KEEP_RULES = {
    "core_minutes_rank": 3,     # top-N minutes on the team: untouchable
    "core_cap_share": 0.20,     # cap hit >= this share of the cap: untouchable
    "recent_drafts": 4,         # top-10 pick in the last N drafts: prefer to keep
    "high_pick": 10,
    "rookie_mpg": 15.0,         # this year's first-rounder playing this much: prefer to keep
    "starter_minutes_rank": 5,  # top-N minutes on a team that isn't selling: prefer to keep
}
MANUAL_PREFIX = {"oklahoma-city-thunder": "okc"}   # teams with a hand-set keep-tiers file


# --- keep tiers -----------------------------------------------------------------------------

def auto_tier(r: pd.Series, cy: CapYear, draft_year_now: int,
              rules: dict = KEEP_RULES) -> tuple[str, str]:
    """(tier, reason) for one player on his own team."""
    if "Poison pill" in str(r.get("trade_restriction") or ""):
        return KEEP_UNTOUCHABLE, "poison pill: can't be traded"
    if pd.notna(r.get("cap_hit")) and r["cap_hit"] >= rules["core_cap_share"] * cy.salary_cap:
        return KEEP_UNTOUCHABLE, f"core contract (${r['cap_hit'] / 1e6:.1f}M)"
    if pd.notna(r.get("minutes_rank")) and r["minutes_rank"] <= rules["core_minutes_rank"]:
        return KEEP_UNTOUCHABLE, f"top-{int(r['minutes_rank'])} in minutes this season"
    if (pd.notna(r.get("minutes_rank")) and r["minutes_rank"] <= rules["starter_minutes_rank"]
            and r.get("posture") in ("buyer", "middle")):
        return KEEP_PREFER, (f"top-{int(r['minutes_rank'])} in minutes on a team that "
                             "isn't selling")
    dy, dn = r.get("draft_year"), r.get("draft_number")
    if pd.notna(dy) and pd.notna(dn) and dy > draft_year_now - rules["recent_drafts"] \
            and dn <= rules["high_pick"]:
        return KEEP_PREFER, f"recent top-10 pick (#{int(dn)}, {int(dy)})"
    if pd.notna(dy) and dy == draft_year_now and r.get("draft_round") == 1 \
            and pd.notna(r.get("mpg_now")) and r["mpg_now"] >= rules["rookie_mpg"]:
        return KEEP_PREFER, f"this year's first-rounder playing {r['mpg_now']:.0f} mpg"
    return KEEP_AVAILABLE, ""


def roster_table(salaries: pd.DataFrame, current: pd.DataFrame,
                 player_index: pd.DataFrame | None, season: str) -> pd.DataFrame:
    """Every standard-contract player this season with minutes and draft info."""
    s = salaries[(salaries["section"] == "active") & (salaries["season"] == season)
                 & (salaries["status"] != "two_way")].copy()
    cur = current.drop_duplicates("player_id").set_index("player_id")
    s["minutes_now"] = s["nba_player_id"].map(cur["minutes"])
    s["mpg_now"] = s["nba_player_id"].map(cur["mpg"])
    s["minutes_rank"] = (s.assign(m=s["minutes_now"].fillna(0))
                         .groupby("team_slug")["m"].rank(ascending=False, method="first"))
    for c in ("draft_year", "draft_round", "draft_number"):
        s[c] = float("nan")
    if player_index is not None and len(player_index):
        idx = player_index.drop_duplicates("player_id").set_index("player_id")
        for c in ("draft_year", "draft_round", "draft_number"):
            s[c] = s["nba_player_id"].map(idx[c])
    return s


def keep_tiers(roster: pd.DataFrame, cy: CapYear, season: str,
               manual_dir: Path = MANUAL_DIR, postures: dict | None = None) -> pd.DataFrame:
    """Keep tier per player. ``postures`` (team slug -> buyer/middle/seller) turns on the
    starter rule: a non-seller's top-5 minutes players are 'prefer to keep'."""
    draft_year_now = int(season[:4])
    if postures:
        roster = roster.assign(posture=roster["team_slug"].map(postures))
    out = roster[["team_slug", "player_name", "nba_player_id", "cap_hit", "mpg_now",
                  "minutes_rank", "trade_restriction"]].copy()
    tiers = roster.apply(lambda r: auto_tier(r, cy, draft_year_now), axis=1)
    out["tier"] = [t for t, _ in tiers]
    out["reason"] = [w for _, w in tiers]
    out["source"] = "auto"
    out["no_aggregate_until"] = ""
    for slug, prefix in MANUAL_PREFIX.items():
        path = manual_dir / f"{prefix}_keep_tiers.csv"
        if not path.exists():
            continue
        man = pd.read_csv(path, dtype=str).set_index("player_name")
        rows = out["team_slug"] == slug
        for i in out.index[rows]:
            name = out.at[i, "player_name"]
            if name in man.index:
                out.at[i, "tier"] = man.at[name, "tier"]
                out.at[i, "reason"] = man.at[name, "note"] if pd.notna(
                    man.at[name, "note"]) else ""
                out.at[i, "source"] = "manual"
                nag = man.at[name, "no_aggregate_until"]
                out.at[i, "no_aggregate_until"] = nag if pd.notna(nag) else ""
    return out.sort_values(["team_slug", "minutes_rank"]).reset_index(drop=True)


# --- budgets --------------------------------------------------------------------------------

def team_exceptions(exceptions: pd.DataFrame | None, slug: str,
                    as_of: date) -> tuple[TradeException, ...]:
    if exceptions is None or not len(exceptions):
        return ()
    e = exceptions[(exceptions["team_slug"] == slug) & (exceptions["type"] == "Traded Player")
                   & (exceptions["available"] > 0)]
    out = []
    for _, r in e.iterrows():
        if date.fromisoformat(str(r["expires"])[:10]) <= as_of:
            continue
        out.append(TradeException(int(r["available"]),
                                  date.fromisoformat(str(r["created"])[:10]),
                                  str(r["created_from"])))
    return tuple(sorted(out, key=lambda t: t.amount, reverse=True))


def team_budget(slug: str, team_cap: pd.DataFrame, tiers: pd.DataFrame,
                exceptions: pd.DataFrame | None, cy: CapYear, as_of: date,
                years: dict | None = None) -> Budget:
    """The same Budget OKC uses, for any team. ``years`` (player -> seasons left after
    this one) lets the package builder send shorter contracts first."""
    t = team_cap.set_index("team_slug").loc[slug]
    cap = TeamCap(slug, int(t["cap_allocations"]), int(t["tax_salaries"]),
                  int(t["apron_salaries"]), int(t["standard_players"]))
    line = cy.second_apron if cap.apron_salary <= cy.second_apron else cap.apron_salary
    mine = tiers[(tiers["team_slug"] == slug) & (tiers["tier"] != KEEP_UNTOUCHABLE)
                 & tiers["cap_hit"].notna()]
    out = tuple((r["player_name"], int(r["cap_hit"]),
                 _restriction_date(r["trade_restriction"])) for _, r in mine.iterrows())
    no_agg = {r["player_name"]: date.fromisoformat(str(r["no_aggregate_until"])[:10])
              for _, r in mine.iterrows()
              if pd.notna(r["no_aggregate_until"]) and str(r["no_aggregate_until"]).strip()}
    return Budget(slug, cap, team_exceptions(exceptions, slug, as_of), out, line,
                  max(0, 3 - int(t["two_way_players"])),
                  dict(zip(mine["player_name"], mine["tier"])), no_agg,
                  {n: (0.0 if pd.isna(m) else float(m))
                   for n, m in zip(mine["player_name"], mine["mpg_now"])},
                  years or {})


def budgets_table(team_cap: pd.DataFrame, standings: pd.DataFrame, tiers: pd.DataFrame,
                  exceptions: pd.DataFrame | None, cy: CapYear, as_of: date) -> pd.DataFrame:
    pos = standings.set_index("team_slug")
    rows = []
    for slug in sorted(team_cap["team_slug"]):
        b = team_budget(slug, team_cap, tiers, exceptions, cy, as_of)
        mine = tiers[tiers["team_slug"] == slug]
        avail = mine[mine["tier"] == KEEP_AVAILABLE]
        win = pos["win_pct"].get(slug)
        rows.append({
            "team_slug": slug,
            "record": (f"{int(pos.at[slug, 'wins'])}-{int(pos.at[slug, 'losses'])}"
                       if slug in pos.index else ""),
            "posture": team_posture(win) if win is not None else "unknown",
            "cap_position": cap_position(b.cap.cap_salary, b.cap.tax_salary,
                                         b.cap.apron_salary, cy),
            "cap_salary": b.cap.cap_salary, "apron_salary": b.cap.apron_salary,
            "budget_line": b.budget_line,
            "room_to_line": b.budget_line - b.cap.apron_salary,
            "cap_room": max(0, cy.salary_cap - b.cap.cap_salary),
            "tax_bill": luxury_tax(b.cap.tax_salary, cy),
            "roster": b.cap.standard_roster, "two_way_open": b.two_way_open,
            "n_exceptions": len(b.exceptions),
            "largest_exception": max((e.amount for e in b.exceptions), default=0),
            "exceptions_total": sum(e.amount for e in b.exceptions),
            "untouchable": int((mine["tier"] == KEEP_UNTOUCHABLE).sum()),
            "prefer_keep": int((mine["tier"] == KEEP_PREFER).sum()),
            "available": len(avail),
            "available_salary": int(avail["cap_hit"].fillna(0).sum()),
            "keep_source": "manual" if (mine["source"] == "manual").any() else "auto",
            "picks_known": slug in MANUAL_PREFIX,
            "as_of": as_of.isoformat()})
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--season", default="2026-27")
    args = ap.parse_args(argv)
    cy = cap_year(args.season)
    rd = lambda n: pd.read_csv(PROCESSED_DIR / n)  # noqa: E731
    opt = lambda n: (pd.read_csv(PROCESSED_DIR / n)  # noqa: E731
                     if (PROCESSED_DIR / n).exists() else None)
    salaries, team_cap = rd(f"salaries_{args.season}.csv"), rd(f"team_cap_{args.season}.csv")
    current, standings = rd(f"players_{args.season}_to_date.csv"), rd(
        f"standings_{args.season}.csv")
    exceptions = opt(f"trade_exceptions_{args.season}.csv")
    if exceptions is None:
        print("NOTE: no trade_exceptions file; run python -m src.trade_exceptions --build")
    as_of = date.fromisoformat(str(current["as_of"].iloc[0]))
    roster = roster_table(salaries, current, opt(f"player_index_{args.season}.csv"),
                          args.season)
    postures = dict(zip(standings["team_slug"], standings["win_pct"].map(team_posture)))
    tiers = keep_tiers(roster, cy, args.season, postures=postures)
    budgets = budgets_table(team_cap, standings, tiers, exceptions, cy, as_of)
    tiers.to_csv(PROCESSED_DIR / f"keep_tiers_{args.season}.csv", index=False)
    budgets.to_csv(PROCESSED_DIR / f"budgets_{args.season}.csv", index=False)
    show = budgets.sort_values("room_to_line", ascending=False)
    show = show.assign(room=(show["room_to_line"] / 1e6).round(1),
                       tpe=(show["largest_exception"] / 1e6).round(1),
                       avail=(show["available_salary"] / 1e6).round(1))
    print(show[["team_slug", "record", "posture", "cap_position", "room", "tpe",
                "untouchable", "prefer_keep", "available", "avail",
                "keep_source"]].to_string(index=False))
    print(f"\nWrote data/processed/budgets_{args.season}.csv and keep_tiers_{args.season}.csv")


if __name__ == "__main__":
    main()
