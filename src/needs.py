"""What a team (OKC first) is missing, in two horizons (build step 4). Rules, not a model.

**Since h7b (2026-12-07) the needs files come from role coverage** (``src.coverage``:
0-100 role scores x expected minutes, ranked against the league, with an adequacy floor).
The head-count checklist and vacated-minutes logic below are kept for the team tables
(expected minutes, injury status) and for reference; ``main`` no longer writes them.

Earlier design (h6 and before):

Approach agreed with Owen (2026-12-06): **replace what was lost, plus a basic checklist.**
(Comparing role counts with good teams was tried and rejected: good and bad teams' top-9
role mixes are nearly the same; good teams just have better players in them.)

1. **Vacated minutes**: each injured player's normal minutes, credited to his offensive
   roles (primary and secondary) and his defensive activity profile. Summed by role.
2. **Checklist** for the top 9 available players (by expected minutes): at least one
   engine, three creators in total, three shooters, two bigs, one rim protector, two
   perimeter defenders. Thresholds in ``CHECKLIST``.

Two horizons:

* **now**: through the trade deadline, with the current injury list
  (``data/manual/<team>_availability.csv``);
* **full health**: everyone back (the playoff picture).

Output ``data/processed/needs_<team>_<season>.csv``: one row per need and horizon, with
minutes, who the minutes came from, and a plain-English reason. Not used by the app yet.

**All 30 teams** (market map, step 2): ``--all`` runs the same logic for every team and
writes ``data/processed/needs_<season>.csv`` (with a ``team_slug`` column). Injuries come
from ESPN's injury page (``injuries_<season>.csv``, ``src.injuries``); a team's hand-set
file (OKC's ``okc_availability.csv``) replaces ESPN for that team. Day-to-day players and
absences of two weeks or less count as available.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.data_ingestion import PROCESSED_DIR, PROJECT_ROOT

MANUAL_DIR = PROJECT_ROOT / "data" / "manual"
ROTATION_SIZE = 9
MAX_MINUTES = 40.0          # sanity cap on one player's expected minutes (h7k: was 34,
                            # which cut starters like Jokic who average 37)
MIN_GAMES_NOW = 8           # games this season to use this season's minutes (role on THIS team)
MIN_GAMES_LAST = 20         # otherwise last season's, if he played enough then
NOT_A_ROLE = {"Not enough data", "No standout activity", "Role player (no clear role)", ""}
# Profiles that describe a player but aren't something a team needs to replace (Owen,
# 2026-12-06: deflections on easy assignments don't fill a defensive hole).
NOT_A_NEED = {"Active hands (deflections + steals, easier assignments)"}

ENGINE = {"Primary creator", "Offensive hub (high usage)"}
CREATOR = ENGINE | {"Secondary creator"}
SHOOTER = {"Spot-up spacer", "Movement shooter", "Stretch big"}
RIM = {"Rim protector (blocks + 2PT contests)"}
PERIMETER_D = {"Point-of-attack defender (guards top options)",
               "Active hands (deflections + steals, easier assignments)",
               "Perimeter contester (3PT contests)"}

# need name -> (test on the rotation table, minimum count, what to look for)
CHECKLIST = {
    "engine": (lambda r: r["off_primary"].isin(ENGINE), 1,
               "a primary creator or high-usage hub"),
    "creators": (lambda r: r["off_primary"].isin(CREATOR) | r["off_secondary"].isin(CREATOR),
                 3, "players who can run pick-and-roll or create (primary or secondary role)"),
    "shooters": (lambda r: r["off_primary"].isin(SHOOTER) | r["off_secondary"].isin(SHOOTER),
                 3, "spot-up, movement or stretch-big shooters"),
    "bigs": (lambda r: r["is_big"] == 1, 2, "bigs"),
    "rim_protector": (lambda r: r["def_primary"].isin(RIM) | r["def_secondary"].isin(RIM), 1,
                      "a rim protector"),
    "perimeter_defenders": (lambda r: r["def_primary"].isin(PERIMETER_D)
                            | r["def_secondary"].isin(PERIMETER_D), 2,
                            "perimeter defenders (disruptors or contesters)"),
}


def expected_minutes(team_players: pd.DataFrame) -> pd.Series:
    """Minutes per game in his role on this team.

    * 8+ games this season (``MIN_GAMES_NOW``): this season's minutes.
    * Fewer, with a real season last year (``MIN_GAMES_LAST``): a blend that moves from
      last season to this one game by game, this season's share = games / 8 (h7e,
      2026-12-07). Before h7e it was last season's alone until game 8, which gave
      Steven Adams 23 mpg after 7 games at 14 and pushed Clint Capela out of Houston's
      240 minutes. A pure switch to this season would go wrong the other way for stars
      just back from injury (Kon Knueppel: 1 game at 6 mpg, 31 last season).
    * Otherwise (rookies, no real season last year): whatever this season shows.

    Players who are out get last season's minutes back in ``apply_availability``: for an
    injured player a few games at partial minutes say little about his normal role."""
    g = team_players["games_now"].fillna(0)
    last_ok = team_players["games_last"].fillna(0) >= MIN_GAMES_LAST
    now = team_players["mpg_now"]
    last = team_players["mpg_last"]
    share = (g / MIN_GAMES_NOW).clip(upper=1.0)
    blend = share * now.fillna(0) + (1 - share) * last
    mpg = now.where(g >= MIN_GAMES_NOW)
    mpg = mpg.fillna(blend.where(last_ok))
    return mpg.fillna(now).fillna(0).clip(upper=MAX_MINUTES)


def team_table(team_slug, salaries, roles, current, last, season) -> pd.DataFrame:
    s = salaries[(salaries["team_slug"] == team_slug) & (salaries["section"] == "active")
                 & (salaries["season"] == season)]   # two-way players play too
    t = s[["player_name", "nba_player_id"]].copy()
    cur = current.set_index("player_id")
    lst = last.drop_duplicates("player_id").set_index("player_id")
    rl = roles.drop_duplicates("player_id").set_index("player_id")
    pid = t["nba_player_id"]
    t["mpg_now"] = pid.map(cur["mpg"])
    t["games_now"] = pid.map(cur["games"])
    t["mpg_last"] = pid.map(lst["minutes"] / lst["games"].where(lst["games"] > 0))
    t["games_last"] = pid.map(lst["games"])
    for c in ("off_primary", "off_secondary", "def_primary", "def_secondary"):
        t[c] = pid.map(rl[c]).fillna("")
    t["is_big"] = pid.map(rl["f_is_big"])
    t["expected_mpg"] = expected_minutes(t)
    return t.reset_index(drop=True)


def apply_availability(t: pd.DataFrame, avail: pd.DataFrame | None) -> pd.DataFrame:
    t = t.copy()
    t["status"], t["expected_return"] = "available", ""
    if avail is not None and len(avail):
        a = avail.set_index("player_name")
        hit = t["player_name"].isin(a.index)
        t.loc[hit, "status"] = t.loc[hit, "player_name"].map(a["status"])
        t.loc[hit, "expected_return"] = t.loc[hit, "player_name"].map(
            a["expected_return"]).fillna("").astype(str)
    if "games_now" in t:        # h7e: injured with few games -> last season's minutes
        out = t["status"].isin(["out_short", "out_long"])
        few = t["games_now"].fillna(0) < MIN_GAMES_NOW
        last_ok = t["games_last"].fillna(0) >= MIN_GAMES_LAST
        use = out & few & last_ok
        t.loc[use, "expected_mpg"] = t.loc[use, "mpg_last"].clip(upper=MAX_MINUTES)
    return t


def rotation(t: pd.DataFrame, horizon: str) -> pd.DataFrame:
    pool = t if horizon == "full_health" else t[t["status"] == "available"]
    return pool.sort_values("expected_mpg", ascending=False).head(ROTATION_SIZE)


def vacated(t: pd.DataFrame) -> pd.DataFrame:
    """Minutes of currently unavailable players, credited to each of their roles."""
    rows = []
    for _, p in t[t["status"] != "available"].iterrows():
        if p["expected_mpg"] <= 0:
            continue
        # offense: both roles; defense: the main activity profile only (avoids double counting)
        for side, cols in (("offense", ("off_primary", "off_secondary")),
                           ("defense", ("def_primary",))):
            for c in cols:
                if p[c] not in NOT_A_ROLE and p[c] not in NOT_A_NEED:
                    rows.append({"side": side, "role": p[c], "player": p["player_name"],
                                 "minutes": p["expected_mpg"], "status": p["status"],
                                 "expected_return": p["expected_return"]})
    return pd.DataFrame(rows, columns=["side", "role", "player", "minutes", "status",
                                       "expected_return"])


def checklist(rot: pd.DataFrame) -> list[dict]:
    out = []
    for name, (test, minimum, what) in CHECKLIST.items():
        have = rot.loc[test(rot), "player_name"].tolist()
        if len(have) < minimum:
            out.append({"need": name, "have": len(have), "minimum": minimum,
                        "players": ", ".join(have), "looking_for": what})
    return out


def build(team_slug, season, salaries, roles, current, last,
          avail: pd.DataFrame | None) -> tuple[pd.DataFrame, pd.DataFrame]:
    t = apply_availability(team_table(team_slug, salaries, roles, current, last, season),
                           avail)
    rows = []
    v = vacated(t)
    if len(v):
        g = (v.groupby(["side", "role"])
             .agg(minutes=("minutes", "sum"), players=("player", lambda s: ", ".join(s)),
                  short_term_only=("status", lambda s: (s == "out_short").all()))
             .reset_index())
        for _, r in g.iterrows():
            rows.append({"horizon": "now", "need": r["role"], "side": r["side"],
                         "kind": "vacated minutes", "minutes": round(r["minutes"], 1),
                         "from_players": r["players"],
                         "short_term_only": bool(r["short_term_only"]),
                         "reason": f"{r['minutes']:.0f} mpg out ({r['players']})"})
    for horizon in ("now", "full_health"):
        for c in checklist(rotation(t, horizon)):
            rows.append({"horizon": horizon, "need": c["need"], "side": "",
                         "kind": "checklist", "minutes": float("nan"),
                         "from_players": c["players"], "short_term_only": False,
                         "reason": f"top {ROTATION_SIZE} has {c['have']} of {c['minimum']} "
                                   f"{c['looking_for']}" + (f" ({c['players']})"
                                                            if c["players"] else "")})
    needs = pd.DataFrame(rows, columns=["horizon", "need", "side", "kind", "minutes",
                                        "from_players", "short_term_only", "reason"])
    needs["priority"] = needs["minutes"].fillna(0) + (needs["kind"] == "checklist") * 15
    needs = needs.sort_values(["horizon", "priority"], ascending=[False, False],
                              kind="mergesort").reset_index(drop=True)
    return needs, t


# team -> prefix of a hand-set injury file that replaces ESPN for that team. Empty since
# 2026-12-06: Owen chose ESPN for OKC too ("trust espn"); okc_availability.csv is kept as
# a record and is only used for OKC when there is no ESPN file.
MANUAL_AVAILABILITY: dict[str, str] = {}
IGNORED_STATUSES = {"day_to_day", "short_absence"}


def injury_availability(injuries: pd.DataFrame | None, team_slug: str,
                        team_players: pd.DataFrame,
                        aliases: dict[str, str] | None = None) -> pd.DataFrame:
    """ESPN's injury rows for one team, in the hand-set file's shape (player_name as on
    the salary list, status, expected_return). Players ESPN lists who aren't on the
    roster are dropped; short absences are left out (available)."""
    from src.spotrac_ingestion import match_key
    cols = ["player_name", "status", "expected_return", "source"]
    if injuries is None or not len(injuries):
        return pd.DataFrame(columns=cols)
    aliases = aliases or {}
    key = lambda n: aliases.get(match_key(n), match_key(n))  # noqa: E731
    roster = {key(n): n for n in team_players["player_name"]}
    inj = injuries[(injuries["team_slug"] == team_slug)
                   & ~injuries["status"].isin(IGNORED_STATUSES)]
    rows = []
    for _, r in inj.iterrows():
        name = roster.get(key(r["player_name"]))
        if name:
            rows.append({"player_name": name, "status": r["status"],
                         "expected_return": "" if pd.isna(r["est_return"])
                         else str(r["est_return"]), "source": "ESPN"})
    return pd.DataFrame(rows, columns=cols)


def alias_map() -> dict[str, str]:
    from src.spotrac_ingestion import match_key
    path = MANUAL_DIR / "name_aliases.csv"
    if not path.exists():
        return {}
    al = pd.read_csv(path)
    return {match_key(a): match_key(b) for a, b in zip(al["spotrac_name"], al["nba_name"])}


def build_league(season, salaries, roles, current, last, injuries: pd.DataFrame | None,
                 manual: dict[str, pd.DataFrame] | None = None,
                 aliases: dict[str, str] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Needs for every team. Returns (needs with team_slug, team tables with team_slug)."""
    manual = manual or {}
    teams = sorted(salaries.loc[salaries["season"] == season, "team_slug"].unique())
    all_needs, all_tables = [], []
    for slug in teams:
        t0 = team_table(slug, salaries, roles, current, last, season)
        avail = manual.get(slug)
        if avail is None:
            avail = injury_availability(injuries, slug, t0, aliases)
        needs, t = build(slug, season, salaries, roles, current, last, avail)
        all_needs.append(needs.assign(team_slug=slug,
                                      injury_source="manual" if slug in manual else "ESPN"))
        all_tables.append(t.assign(team_slug=slug))
    return (pd.concat(all_needs, ignore_index=True),
            pd.concat(all_tables, ignore_index=True))


def coverage_output_path(season: str) -> Path:
    return PROCESSED_DIR / f"coverage_{season}.csv"


def league_output_path(season: str) -> Path:
    return PROCESSED_DIR / f"needs_{season}.csv"


def output_path(prefix: str, season: str) -> Path:
    return PROCESSED_DIR / f"needs_{prefix}_{season}.csv"


def load_league(season: str, last_season: str):
    """(team tables with injury status, role scores) for every team."""
    rd = lambda n: pd.read_csv(PROCESSED_DIR / n)  # noqa: E731
    inj_path = PROCESSED_DIR / f"injuries_{season}.csv"
    injuries = pd.read_csv(inj_path) if inj_path.exists() else None
    if injuries is None:
        print("NOTE: no injuries file (python -m src.injuries --build): nobody is out")
    manual = {slug: pd.read_csv(MANUAL_DIR / f"{p}_availability.csv")
              for slug, p in MANUAL_AVAILABILITY.items()
              if (MANUAL_DIR / f"{p}_availability.csv").exists()}
    _, tables = build_league(season, rd(f"salaries_{season}.csv"), rd(f"roles_{season}.csv"),
                             rd(f"players_{season}_to_date.csv"),
                             rd(f"league_players_{last_season}.csv"), injuries, manual,
                             alias_map())
    rs_path = PROCESSED_DIR / f"role_scores_{season}.csv"
    if not rs_path.exists():
        raise SystemExit("Missing role scores: run python -m src.role_scores first")
    return tables, pd.read_csv(rs_path)


def print_team(cov: pd.DataFrame, slug: str) -> None:
    from src.coverage import reason
    for h, title in (("now", "RIGHT NOW"), ("full_health", "FULL HEALTH")):
        g = cov[(cov["team_slug"] == slug) & (cov["horizon"] == h)]
        print(f"\n{title}")
        for _, r in g.iterrows():
            print(f"  {r['label']:<18} {r['tier']:<16} {reason(r)}")


def main(argv: list[str] | None = None) -> None:
    """Needs from role coverage (h7b, ``src.coverage``) for every team; with ``--all``
    the league files, otherwise one team's file (OKC by default)."""
    from src import coverage as cv
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--team", default="oklahoma-city-thunder")
    ap.add_argument("--prefix", default="okc")
    ap.add_argument("--season", default="2026-27")
    ap.add_argument("--last-season", default="2025-26")
    ap.add_argument("--all", action="store_true", help="every team (market map)")
    args = ap.parse_args(argv)
    tables, rs = load_league(args.season, args.last_season)
    cov = cv.league_coverage(tables, rs)
    needs = cv.needs_rows(cov)
    if args.all:
        cov.to_csv(coverage_output_path(args.season), index=False)
        needs.to_csv(league_output_path(args.season), index=False)
        out = tables[tables["status"] != "available"]
        print(f"Players out (not day-to-day or a short absence): {len(out)} on "
              f"{out['team_slug'].nunique()} teams")
        print("\nTeams per tier, right now:")
        print(cv.tier_counts(cov, "now").to_string())
        now = needs[(needs["horizon"] == "now") & (needs["tier"] == "need")]
        print("\nNeeds right now:")
        for slug, g in now.groupby("team_slug"):
            print(f"  {slug}: " + "; ".join(
                r["need"] + (" [until return]" if r["short_term_only"] else "")
                for _, r in g.iterrows()))
        quiet = sorted(set(tables["team_slug"]) - set(now["team_slug"]))
        if quiet:
            print("  no needs: " + ", ".join(quiet))
        print(f"\nWrote {coverage_output_path(args.season).relative_to(PROJECT_ROOT)}")
        print(f"Wrote {league_output_path(args.season).relative_to(PROJECT_ROOT)}")
        return
    mine = needs[needs["team_slug"] == args.team].drop(columns=["team_slug"])
    mine.to_csv(output_path(args.prefix, args.season), index=False)
    print_team(cov, args.team)
    print(f"\nWrote {output_path(args.prefix, args.season).relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
