"""Availability, targets and upside bets for every team (market map, step 3).

Runs the same steps OKC uses, once per team, with each team's own budget and keep tiers
(``src.league_budgets``) and needs (``src.needs --all``). The app's team picker reads the
three files this writes, so switching teams is instant; rerun this after any data change.

Outputs (one row per buyer and player, ``buyer`` = the team doing the acquiring):

* ``data/processed/league_availability_<season>.csv``
* ``data/processed/league_targets_<season>.csv``
* ``data/processed/league_upside_<season>.csv``

Packages are shaped like last deadline's deals and name the buyer's own picks
(``src.comparables``, step g1).

Two differences from the single-team OKC files (``targets_okc`` etc.):

* players are also off the table when **their own team** keeps them (its keep tiers:
  untouchable = core, prefer to keep = unlikely), not only by the contender rule. That is
  what makes 30 teams consistent: OKC's own untouchables can't show up on Utah's list;
* every team's injuries come from ESPN.

Usage:  python -m src.league_targets            (all 30 teams; a minute or two)
        python -m src.league_targets --team utah-jazz
"""
from __future__ import annotations

import argparse
import dataclasses
import time
from datetime import date
from pathlib import Path

import pandas as pd

from src import availability as av
from src import big_swings as bs
from src import comparables as cp
from src import package_fit as pf
from src import targets as tg
from src import upside as up
from src.cap_config import cap_year
from src.data_ingestion import PROCESSED_DIR, PROJECT_ROOT
from src.league_budgets import team_budget


def paths(season: str) -> dict[str, Path]:
    return {k: PROCESSED_DIR / f"league_{k}_{season}.csv"
            for k in ("availability", "targets", "upside", "swings")}


def load_inputs(season: str, last: str) -> dict:
    rd = lambda n: pd.read_csv(PROCESSED_DIR / n)  # noqa: E731
    opt = lambda n: pd.read_csv(PROCESSED_DIR / n) if (PROCESSED_DIR / n).exists() else None  # noqa: E731
    d = {"salaries": rd(f"salaries_{season}.csv"), "team_cap": rd(f"team_cap_{season}.csv"),
         "current": rd(f"players_{season}_to_date.csv"), "last": rd(f"league_players_{last}.csv"),
         "standings": rd(f"standings_{season}.csv"), "roles": rd(f"roles_{season}.csv"),
         "tiers": rd(f"keep_tiers_{season}.csv"), "needs": rd(f"needs_{season}.csv"),
         "exceptions": opt(f"trade_exceptions_{season}.csv"),
         "player_index": opt(f"player_index_{season}.csv"),
         "deadline_moves": opt(f"deadline_moves_{last}.csv"),
         "skills": opt(f"skills_{season}.csv"),
         "role_scores": opt(f"role_scores_{season}.csv"),
         "injuries": opt(f"injuries_{season}.csv"),
         "pick_values": opt(f"pick_values_{season}.csv"),
         "coverage": opt(f"coverage_{season}.csv")}
    d["deal_sides"] = comp_pool(last)
    budgets = opt(f"budgets_{season}.csv")      # h7f: postures set by src.league_budgets
    d["postures"] = (dict(zip(budgets["team_slug"], budgets["posture"]))
                     if budgets is not None and "posture" in budgets else None)
    return d


def comp_pool(last: str) -> pd.DataFrame:
    """Last deadline's deals from the side that paid (empty if the file is missing)."""
    trades = PROCESSED_DIR.parent / "manual" / f"deadline_trades_{last}.csv"
    return cp.deal_sides(pd.read_csv(trades)) if trades.exists() else pd.DataFrame()


def team_tables(d: dict, season: str) -> pd.DataFrame:
    """Every team's player table with injury status (the same one the needs step used)."""
    from src.needs import alias_map, build_league
    _, tables = build_league(season, d["salaries"], d["roles"], d["current"], d["last"],
                             d["injuries"], {}, alias_map())
    return tables


def _names(text) -> list[str]:
    from src.trade_finder import outgoing_names
    return outgoing_names(text) if isinstance(text, str) else []


def mark_unverified(t: pd.DataFrame, buyer: str, d: dict) -> pd.DataFrame:
    """h7l (QA L1, ChatGPT: "mark as unverified rather than passing all checks"): a deal
    that leaves either team above 15 standard players because the team already shows more
    than 15 on Spotrac (Houston, Phoenix and Memphis at 16 in December 2026: $0
    non-guaranteed listings or a hardship signing) isn't presented as passing. $0 deals
    still count toward the roster; nothing is excluded automatically."""
    if t is None or not len(t):
        return t
    t = t.copy()
    caps = other_caps(d)
    notes = []
    for _, r in t.iterrows():
        n_sent = len(_names(r.get("send_out")))
        n_back = len(_names(r.get("returns")))
        b0 = caps[buyer].standard_roster if buyer in caps else 15
        s0 = caps[r["team_slug"]].standard_roster if r["team_slug"] in caps else 15
        two_way = str(r.get("route", "")).startswith("two-way")
        b1 = b0 + (0 if two_way else 1) + n_back - n_sent - len(_names(r.get("waive")))
        s1 = s0 - 1 - n_back + n_sent - len(_names(r.get("other_waive")))
        why = []
        if b0 > 15 and b1 > 15:
            why.append(f"{abbr(buyer)} lists {b0} standard players")
        if s0 > 15 and s1 > 15:
            why.append(f"{abbr(r['team_slug'])} lists {s0} standard players")
        notes.append(("Unverified roster count: " + "; ".join(why)
                      + " on Spotrac (not confirmed); the deal would leave it above 15")
                     if why else "")
    t["unverified"] = notes
    return t


def abbr(slug: str) -> str:
    from src.ui import TEAM_COLORS
    return TEAM_COLORS.get(slug, (slug,))[0]


def other_caps(d: dict) -> dict:
    """h7l: team_slug -> TeamCap for every team (the other side's salary check)."""
    if "caps" not in d:
        from src.cap_rules import TeamCap
        d["caps"] = {r["team_slug"]: TeamCap(r["team_slug"], int(r["cap_allocations"]),
                                             int(r["tax_salaries"]), int(r["apron_salaries"]),
                                             int(r["standard_players"]))
                     for _, r in d["team_cap"].iterrows()}
    return d["caps"]


def team_views(d: dict, tables: pd.DataFrame) -> dict:
    """h7i: team_slug -> rotation view (src.package_fit), built once per run."""
    if "views" not in d:
        d["views"] = {}
        for slug, t in tables.groupby("team_slug"):
            v = pf.build_view(slug, d["coverage"], t, d.get("role_scores"))
            if v is not None:
                d["views"][slug] = v
    return d["views"]


def other_rooms(d: dict, season: str) -> dict:
    """h7h: every team's open roster spots and end-of-bench players (cached in ``d``)."""
    if "rooms" not in d:
        sal = d["salaries"]
        cur = sal[(sal["season"] == season) & (sal["section"] == "active")]
        no_waive = {slug: rookie_firsts(g, d.get("player_index"), season)
                    for slug, g in cur.groupby("team_slug")}
        d["rooms"] = av.roster_rooms(d["team_cap"], d["tiers"],
                                     dict(zip(cur["player_name"], cur["status"])), no_waive)
    return d["rooms"]


ROOKIE_SCALE_YEARS = 4       # a first-round rookie deal runs four seasons


def rookie_firsts(roster: pd.DataFrame, player_index: pd.DataFrame | None,
                  season: str) -> frozenset:
    """h7e2: names of first-round picks from the last four drafts (still on rookie deals),
    who aren't waived to open a roster spot."""
    if player_index is None or not len(player_index) or "draft_round" not in player_index:
        return frozenset()
    idx = player_index.drop_duplicates("player_id").set_index("player_id")
    rnd = roster["nba_player_id"].map(idx["draft_round"])
    yr = roster["nba_player_id"].map(idx["draft_year"])
    first = (pd.to_numeric(rnd, errors="coerce") == 1) & \
        (pd.to_numeric(yr, errors="coerce") > int(season[:4]) - ROOKIE_SCALE_YEARS)
    return frozenset(roster.loc[first, "player_name"])


def vacated_split(table: pd.DataFrame, roles: pd.DataFrame) -> tuple[float, float]:
    """(big minutes, perimeter minutes) of players out right now, for the upside
    tiebreak (h7b: from the team table, since the needs file no longer lists vacated
    minutes)."""
    out = table[table["status"].isin(["out_short", "out_long"])]
    big = roles.drop_duplicates("player_id").set_index("player_id")["f_is_big"]
    is_big = out["nba_player_id"].map(big) == 1
    mins = out["expected_mpg"].fillna(0)
    return float(mins[is_big].sum()), float(mins[~is_big].sum())


def injured(tables: pd.DataFrame) -> pd.DataFrame:
    """Players out right now (ESPN), by team: status and expected return."""
    t = tables[tables["status"].isin(["out_short", "out_long"])]
    return t[["team_slug", "player_name", "status", "expected_return"]]


def mark_injured(a: pd.DataFrame, hurt: pd.DataFrame) -> pd.DataFrame:
    """Targets who are hurt: out past the deadline -> not realistic; back before it -> kept,
    with a note ("out until Jan 2")."""
    a = a.copy()
    st = {(t, n): s for t, n, s in zip(hurt["team_slug"], hurt["player_name"], hurt["status"])}
    ret = {(t, n): r for t, n, r in zip(hurt["team_slug"], hurt["player_name"],
                                         hurt["expected_return"])}
    key = list(zip(a["team_slug"], a["player_name"]))
    status = pd.Series([st.get(k) for k in key], index=a.index, dtype=object)
    back = pd.Series([ret.get(k) for k in key], index=a.index, dtype=object)
    a["injury"] = [("" if s is None else
                    ("out past the deadline" if s == "out_long"
                     else f"injured, back ~{b}" if isinstance(b, str) and b
                     else "injured")) for s, b in zip(status, back)]
    a.loc[status == "out_long", "realistic"] = False
    return a


def build_team(slug: str, d: dict, tables: pd.DataFrame, season: str,
               as_of: date) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    cy = cap_year(season)
    budget = team_budget(slug, d["team_cap"], d["tiers"], d["exceptions"], cy, as_of,
                         years=av.contract_years(d["salaries"], season, slug))
    sal = d["salaries"]                         # h7e2: who could be waived
    mine = sal[(sal["team_slug"] == slug) & (sal["season"] == season)
               & (sal["section"] == "active")]
    budget = dataclasses.replace(budget, contract_status=dict(zip(mine["player_name"],
                                                                  mine["status"])),
                                 no_waive=rookie_firsts(mine, d.get("player_index"), season),
                                 other_rooms=other_rooms(d, season),
                                 other_caps=other_caps(d))
    if d.get("coverage") is not None:          # h7e: what each package costs in coverage
        views = team_views(d, tables)            # h7i: every team's rotation, both sides
        budget = dataclasses.replace(budget, coverage=views.get(slug), other_views=views)
    hurt = injured(tables)
    a = av.build(slug, season, d["salaries"], d["team_cap"], d["current"], d["last"],
                 d["standings"], budget, as_of, player_index=d["player_index"],
                 deadline_moves=d["deadline_moves"], owner_tiers=d["tiers"],
                 postures=d.get("postures"))
    a = mark_injured(a, hurt)
    needs = d["needs"][d["needs"]["team_slug"] == slug]
    posture = (d.get("postures") or {}).get(slug, "middle")
    stars = bs.swings(slug, posture, a, budget, bs.star_pool(d["tiers"]), needs, d, as_of,
                    season)                     # h7g: sellers' stars, before the filter
    a = cp.add_packages(a, d.get("pick_values"), slug, d.get("deal_sides"))
    t = tables[tables["team_slug"] == slug]
    targets = tg.rank(a, d["roles"], needs, t, d["last"], d["skills"], d.get("role_scores"))
    targets = mark_unverified(targets, slug, d)          # h7l (QA L1)
    stars = mark_unverified(stars, slug, d)
    big, per = vacated_split(t, d["roles"])
    upside = (up.rank(a, d["player_index"], d["last"], d["roles"], big, per)
              if d["player_index"] is not None else pd.DataFrame())
    # keep only players this team could realistically get: the app reads nothing else, and
    # all ~470 rows x 30 teams would make a 7 MB file
    a = a[a["realistic"]]
    return (a.assign(buyer=slug), targets.assign(buyer=slug), upside.assign(buyer=slug),
            stars.assign(buyer=slug) if len(stars) else stars)


def build_all(d: dict, season: str, teams: list[str] | None = None,
              verbose: bool = True) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    as_of = date.fromisoformat(str(d["current"]["as_of"].iloc[0]))
    tables = team_tables(d, season)
    teams = teams or sorted(d["team_cap"]["team_slug"])
    out_a, out_t, out_u, out_s = [], [], [], []
    for slug in teams:
        start = time.time()
        a, t, u, s = build_team(slug, d, tables, season, as_of)
        out_a.append(a)
        out_t.append(t)
        out_u.append(u)
        out_s.append(s)
        if verbose:
            top = ", ".join(t["player_name"].head(3))
            print(f"  {slug}: {int(a['realistic'].sum())} realistic, top: {top} "
                  f"({time.time() - start:.1f}s)")
    swings = [s for s in out_s if len(s)]
    return (pd.concat(out_a, ignore_index=True), pd.concat(out_t, ignore_index=True),
            pd.concat(out_u, ignore_index=True),
            pd.concat(swings, ignore_index=True) if swings else pd.DataFrame(columns=["buyer"]))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--season", default="2026-27")
    ap.add_argument("--last-season", default="2025-26")
    ap.add_argument("--team", action="append", help="only these teams (repeatable)")
    args = ap.parse_args(argv)
    d = load_inputs(args.season, args.last_season)
    start = time.time()
    a, t, u, sw = build_all(d, args.season, args.team)
    p = paths(args.season)
    if args.team:      # update just these teams inside the existing files
        for frame, key in ((a, "availability"), (t, "targets"), (u, "upside"),
                           (sw, "swings")):
            if p[key].exists():
                old = pd.read_csv(p[key])
                frame = pd.concat([old[~old["buyer"].isin(args.team)], frame],
                                  ignore_index=True)
            frame.to_csv(p[key], index=False)
    else:
        a.to_csv(p["availability"], index=False)
        t.to_csv(p["targets"], index=False)
        u.to_csv(p["upside"], index=False)
        sw.to_csv(p["swings"], index=False)
    print(f"\n{t['buyer'].nunique()} teams in {time.time() - start:.0f}s")
    for f in p.values():
        print(f"Wrote {f.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
