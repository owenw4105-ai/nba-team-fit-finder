"""Who could a team (OKC first) realistically get, by what route, at roughly what price?

Build step 2 of the budget -> availability -> need -> fit redesign. Rules only, no model:
every row says in words why it got its tier and route. Not used by the app yet.

Inputs (all committed files, no network):

* ``salaries_<season>.csv`` / ``team_cap_<season>.csv``: Spotrac contracts and team totals.
* ``players_<season>_to_date.csv``: this season's games and minutes.
* ``league_players_<last season>.csv``: last season's games, minutes and PIE.
* ``standings_<season>.csv``: team posture (buyer / middle / seller).
* ``data/manual/<team>_trade_exceptions.csv`` and ``<team>_outgoing_salary.csv``.

Output: ``data/processed/availability_<team>_<season>.csv`` (one row per player on another
team's standard roster or two-way deal).

The thresholds in ``RULES`` started as hand-set guesses (2026-12-06). Step 3 (c6, same
day) reset the price tiers and added availability checks from the 2025-26 trade deadline
(``deadline_moves_2025-26.csv``, see the project doc "deadline-2025-26-findings"):

* Only 10 first-round picks moved all deadline; most rotation players went for seconds or
  in player swaps. So a rotation player (15-28 mpg, up to $15M) now costs *several
  seconds*, not a protected first. Firsts are for young players who play (McCain) or a
  starter on a cheap deal; 28+ mpg on a bigger deal is a real asset (Jackson Jr., Zubac).
* **Untouchable**: top-3 in minutes on a contender (0 of 30 moved).
* **Unlikely**: a top-10 pick from the last 4 drafts on a contender or middle team (2 of 35
  moved, both from sellers).
* **Likely to move**: how often players with the same team position and age group were
  traded at the 2025-26 deadline, pulled toward the overall rate for small groups.
"""
from __future__ import annotations

import argparse
import itertools
import re
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

import pandas as pd

from src.cap_config import CapYear, cap_year
from src.cap_rules import TeamCap, TradeException, check_trade
from src.data_ingestion import PROCESSED_DIR, PROJECT_ROOT

MANUAL_DIR = PROJECT_ROOT / "data" / "manual"

TIER_MINIMUM = "1 minimum / two-way"
TIER_SECONDS = "2 one or two second-round picks"
TIER_SEVERAL = "3 several second-round picks"
TIER_FIRST = "4 protected first / prospect"
TIER_ASSET = "5 real asset"
REALISTIC_TIERS = (TIER_MINIMUM, TIER_SECONDS, TIER_SEVERAL, TIER_FIRST)

AVAILABLE = "available"
UNTOUCHABLE = "untouchable (top-3 minutes on a contender)"
UNLIKELY = "unlikely (recent top-10 pick)"

ROUTE_TPE = "picks only (trade exception)"
ROUTE_MATCH = "salary matching"
ROUTE_TWO_WAY = "two-way slot"
ROUTE_NONE = "no route under the budget line"

RULES = {
    # team posture from win %
    "seller_max_win_pct": 0.40,
    "buyer_min_win_pct": 0.60,
    # minutes
    "fringe_mpg": 15.0,            # below this, outside the rotation
    "starter_mpg": 28.0,           # at or above this, a starter-level role
    "minutes_drop": 0.35,          # mpg down at least 35% vs last season
    "seller_bench_mpg": 20.0,      # on a seller, a bench player (< this) can go for seconds
    "min_games_for_trend": 5,      # this season; fewer = trend unknown
    # contracts
    "seconds_max_cap_hit": 6_000_000,
    "first_max_cap_hit": 15_000_000,
    "young_age": 22,               # age <= this with real minutes: prospect premium
    "young_starter_age": 24,       # age <= this with starter minutes: a core piece
    "high_pie": 12.0,              # last season PIE at/above this: real asset
    # availability (2025-26 deadline evidence)
    "core_minutes_rank": 3,        # top-N minutes on a contender: untouchable
    "recent_drafts": 4,            # top-10 picks from this many drafts: unlikely ...
    "high_pick": 10,               # ... unless the team is a seller
    "likelihood_prior": 20,        # small groups pulled toward the overall trade rate
}


@dataclass(frozen=True)
class Budget:
    team_slug: str
    cap: TeamCap
    exceptions: tuple[TradeException, ...]
    outgoing: tuple[tuple[str, int, date | None], ...]   # name, cap hit, tradable from
    budget_line: int                                      # hard line on apron salary
    two_way_open: int


def _restriction_date(text) -> date | None:
    m = re.search(r"until ([A-Z][a-z]{2} \d{1,2}, \d{4})", str(text or ""))
    return datetime.strptime(m.group(1), "%b %d, %Y").date() if m else None


def team_posture(win_pct: float, rules: dict = RULES) -> str:
    if pd.isna(win_pct):
        return "unknown"
    if win_pct <= rules["seller_max_win_pct"]:
        return "seller"
    if win_pct >= rules["buyer_min_win_pct"]:
        return "buyer"
    return "middle"


# --- inputs ---------------------------------------------------------------------------------

def load_budget(team_slug: str, salaries: pd.DataFrame, team_cap: pd.DataFrame,
                cy: CapYear, prefix: str = "okc", manual_dir: Path = MANUAL_DIR,
                hard_line: str = "second_apron") -> Budget:
    t = team_cap.set_index("team_slug").loc[team_slug]
    cap = TeamCap(team_slug, int(t["cap_allocations"]), int(t["tax_salaries"]),
                  int(t["apron_salaries"]), int(t["standard_players"]))
    tpes = []
    p = manual_dir / f"{prefix}_trade_exceptions.csv"
    if p.exists():
        for _, r in pd.read_csv(p).iterrows():
            tpes.append(TradeException(int(r["amount"]),
                                       date.fromisoformat(str(r["created"])[:10]),
                                       str(r["label"])))
    out = []
    p = manual_dir / f"{prefix}_outgoing_salary.csv"
    if p.exists():
        mine = salaries[(salaries["team_slug"] == team_slug) & (salaries["section"] == "active")
                        & (salaries["season"] == cy.season)].set_index("player_name")
        for name in pd.read_csv(p)["player_name"]:
            if name in mine.index and pd.notna(mine.loc[name, "cap_hit"]):
                out.append((name, int(mine.loc[name, "cap_hit"]),
                            _restriction_date(mine.loc[name, "trade_restriction"])))
    line = {"second_apron": cy.second_apron, "first_apron": cy.first_apron}[hard_line]
    two_way_open = max(0, 3 - int(t["two_way_players"]))
    return Budget(team_slug, cap, tuple(tpes), tuple(out), line, two_way_open)


def player_table(salaries: pd.DataFrame, current: pd.DataFrame, last: pd.DataFrame,
                 standings: pd.DataFrame, season: str) -> pd.DataFrame:
    """One row per player on a standard or two-way deal this season, with usage joined."""
    act = salaries[(salaries["section"] == "active")]
    now = act[act["season"] == season].copy()
    later = act[act["season"] > season]
    years = (later[later["cap_hit"].notna()].groupby(["team_slug", "player_name"])
             .size().rename("future_years_with_salary"))
    nxt = sorted(later["season"].unique())[:1]
    next_status = (later[later["season"].isin(nxt)].set_index(["team_slug", "player_name"])
                   ["status"].rename("next_season_status"))
    df = (now.set_index(["team_slug", "player_name"]).join(years).join(next_status)
          .reset_index())
    df["future_years_with_salary"] = df["future_years_with_salary"].fillna(0).astype(int)

    cur = current.rename(columns={"games": "games_now", "minutes": "minutes_now",
                                  "mpg": "mpg_now"})[["player_id", "games_now", "minutes_now",
                                                      "mpg_now"]]
    lst = last.assign(mpg_last=last["minutes"] / last["games"].where(last["games"] > 0))
    lst = lst.rename(columns={"games": "games_last", "pie": "pie_last",
                              "team": "team_last"})[["player_id", "games_last", "mpg_last",
                                                     "pie_last", "team_last"]]
    df = (df.merge(cur, left_on="nba_player_id", right_on="player_id", how="left")
            .drop(columns="player_id")
            .merge(lst, left_on="nba_player_id", right_on="player_id", how="left")
            .drop(columns="player_id"))
    pos = standings.set_index("team_slug")
    df["team_win_pct"] = df["team_slug"].map(pos["win_pct"])
    df["team_record"] = df["team_slug"].map(pos["wins"].astype(str) + "-"
                                            + pos["losses"].astype(str))
    return df


# --- rules ----------------------------------------------------------------------------------

def price_tier(r: pd.Series, rules: dict = RULES) -> tuple[str, list[str]]:
    why = []
    status, hit = r["status"], r["cap_hit"]
    if status in ("two_way", "non_guaranteed"):
        return TIER_MINIMUM, [f"{status.replace('_', '-')} contract"]
    mpg, games = r.get("mpg_now"), r.get("games_now")
    mpg_last = r.get("mpg_last")
    has_now = pd.notna(games) and games >= rules["min_games_for_trend"]
    fringe = has_now and mpg < rules["fringe_mpg"]
    starter = has_now and mpg >= rules["starter_mpg"]
    dropped = (has_now and pd.notna(mpg_last) and mpg_last > 0
               and (mpg_last - mpg) / mpg_last >= rules["minutes_drop"])
    seller = r.get("posture") == "seller"
    young = pd.notna(r.get("age")) and r["age"] <= rules["young_age"]

    if has_now:
        why.append(f"{mpg:.1f} mpg this season" + (f" (was {mpg_last:.1f})"
                                                   if pd.notna(mpg_last) else ""))
    elif pd.notna(games):
        why.append(f"only {int(games)} game(s) this season")
    else:
        why.append("no NBA minutes this season")
    if dropped:
        why.append("minutes down sharply")
    if pd.notna(r.get("pie_last")) and r["pie_last"] >= rules["high_pie"]:
        why.append(f"PIE {r['pie_last']:.1f} last season")
        return TIER_ASSET, why
    if hit > rules["first_max_cap_hit"]:
        why.append("big contract")
        return TIER_ASSET, why
    if starter and pd.notna(r.get("age")) and r["age"] <= rules["young_starter_age"]:
        why.append(f"age {int(r['age'])} and starting: a core piece "
                   "(Mathurin was the main price for Zubac)")
        return TIER_ASSET, why
    if starter:
        why.append("starter minutes on a cheap deal")
        return TIER_FIRST, why
    if young and has_now and not fringe:
        why.append(f"age {int(r['age'])} and playing: prospect premium")
        return TIER_FIRST, why
    seller_bench = seller and has_now and mpg < rules["seller_bench_mpg"]
    if hit <= rules["seconds_max_cap_hit"] and (fringe or dropped or seller_bench
                                                 or not has_now):
        if fringe:
            why.append("outside the rotation")
        if seller:
            why.append(f"team is a seller ({r.get('team_record')})")
        return TIER_SECONDS, why
    was_starter = pd.notna(mpg_last) and mpg_last >= rules["starter_mpg"]
    if was_starter and not dropped:
        why.append(f"starter-level minutes last season ({mpg_last:.1f} mpg)")
    why.append("rotation player (last deadline: seconds or a player swap, not firsts)")
    return TIER_SEVERAL, why


# --- availability: who's off the table, who tends to move ------------------------------------

def age_band(age) -> str:
    """Same bands as src.deadline_moves (kept here so availability has no analysis import)."""
    if pd.isna(age):
        return "unknown"
    if age <= 23:
        return "23 and under"
    if age <= 27:
        return "24-27"
    if age <= 31:
        return "28-31"
    return "32+"


def move_rates(moves: pd.DataFrame | None, prior: float) -> dict:
    """(posture, age band) -> shrunk share traded at the last deadline, plus 'overall'."""
    if moves is None or not len(moves):
        return {}
    overall = moves["traded"].mean()
    g = moves.groupby(["team_posture", "age_band"])["traded"].agg(["sum", "size"])
    rates = {k: (r["sum"] + prior * overall) / (r["size"] + prior) for k, r in g.iterrows()}
    rates["overall"] = overall
    return rates


def move_likelihood(posture: str, age, rates: dict) -> float:
    if not rates:
        return float("nan")
    key = ("contender" if posture == "buyer" else posture, age_band(age))
    return float(rates.get(key, rates["overall"]))


def availability_status(r: pd.Series, rules: dict, draft_year_now: int) -> str:
    if r.get("posture") == "buyer" and pd.notna(r.get("team_minutes_rank")) \
            and r["team_minutes_rank"] <= rules["core_minutes_rank"]:
        return UNTOUCHABLE
    recent = (pd.notna(r.get("draft_year")) and pd.notna(r.get("draft_number"))
              and r["draft_year"] > draft_year_now - rules["recent_drafts"]
              and r["draft_number"] <= rules["high_pick"])
    if recent and r.get("posture") != "seller":
        return UNLIKELY
    return AVAILABLE


def okc_route(r: pd.Series, b: Budget, cy: CapYear, as_of: date) -> dict:
    """Cheapest legal route that keeps the team under its budget line."""
    hit = int(r["cap_hit"]) if pd.notna(r["cap_hit"]) else 0
    if r["status"] == "two_way":
        ok = b.two_way_open > 0
        return {"route": ROUTE_TWO_WAY if ok else ROUTE_NONE, "send_out": "",
                "tax_change": 0.0, "roster_note": "" if ok else "two-way slots full (3/3)",
                "route_note": "two-way contracts don't count against the cap"}
    options = []
    for tpe in sorted(b.exceptions, key=lambda t: t.amount):
        chk = check_trade(b.cap, [], [hit], cy, tpe=tpe)
        if chk.legal and b.cap.apron_salary + hit <= b.budget_line:
            options.append((0, chk.tax_change, ROUTE_TPE, "", chk, tpe.label))
            break
    usable = [(n, s) for n, s, d in b.outgoing if d is None or d <= as_of]
    later = [(n, d) for n, s, d in b.outgoing if d is not None and d > as_of]
    for k in (1, 2, 3):
        for combo in itertools.combinations(usable, k):
            chk = check_trade(b.cap, [s for _, s in combo], [hit], cy)
            post = b.cap.apron_salary + hit - sum(s for _, s in combo)
            if chk.legal and post <= b.budget_line:
                options.append((k, chk.tax_change, ROUTE_MATCH,
                                " + ".join(n for n, _ in combo), chk, ""))
    if not options:
        note = (f"${hit:,} won't fit under the budget line with picks or the listed "
                "outgoing players")
        if later:
            note += "; more options after " + ", ".join(f"{n} ({d:%b %d})" for n, d in later)
        return {"route": ROUTE_NONE, "send_out": "", "tax_change": float("nan"),
                "roster_note": "", "route_note": note}
    k, tax, route, send, chk, label = min(options, key=lambda o: (o[0], o[1]))
    roster = (f"must waive/trade {chk.roster_spots_needed} to open a roster spot"
              if chk.roster_spots_needed else "")
    return {"route": route, "send_out": send, "tax_change": round(tax),
            "roster_note": roster, "route_note": label}


def build(team_slug: str, season: str, salaries, team_cap, current, last, standings,
          budget: Budget, as_of: date, rules: dict = RULES,
          player_index: pd.DataFrame | None = None,
          deadline_moves: pd.DataFrame | None = None) -> pd.DataFrame:
    cy = cap_year(season)
    df = player_table(salaries, current, last, standings, season)
    df["team_minutes_rank"] = (df.groupby("team_slug")["minutes_now"]
                               .rank(ascending=False, method="first"))
    df = df[df["team_slug"] != team_slug].copy()
    df["posture"] = df["team_win_pct"].map(lambda w: team_posture(w, rules))
    if player_index is not None and len(player_index):
        idx = player_index.drop_duplicates("player_id").set_index("player_id")
        df["draft_year"] = df["nba_player_id"].map(idx["draft_year"])
        df["draft_number"] = df["nba_player_id"].map(idx["draft_number"])
    else:
        df["draft_year"] = df["draft_number"] = float("nan")
    draft_year_now = int(season[:4])          # 2026-27 -> the 2026 draft is the latest
    df["availability"] = df.apply(lambda r: availability_status(r, rules, draft_year_now),
                                  axis=1)
    rates = move_rates(deadline_moves, rules["likelihood_prior"])
    df["move_likelihood"] = [move_likelihood(p, a, rates)
                             for p, a in zip(df["posture"], df["age"])]
    rd = df["trade_restriction"].map(_restriction_date)
    df["tradable_now"] = ~(rd.notna() & (rd > as_of)) & ~df["trade_restriction"].fillna(
        "").str.contains("Poison pill")
    df["tradable_from"] = rd.map(lambda d: d.isoformat() if d and d > as_of else "")
    tiers = df.apply(lambda r: price_tier(r, rules), axis=1)
    df["price_tier"] = [t for t, _ in tiers]
    df["tier_reasons"] = ["; ".join(w) for _, w in tiers]
    routes = pd.DataFrame([okc_route(r, budget, cy, as_of) for _, r in df.iterrows()],
                          index=df.index)
    df = pd.concat([df, routes], axis=1)
    df["realistic"] = (df["tradable_now"] & (df["route"] != ROUTE_NONE)
                       & df["price_tier"].isin(REALISTIC_TIERS)
                       & (df["availability"] == AVAILABLE))
    cols = ["player_name", "nba_player_id", "team_slug", "team_record", "posture", "position",
            "age", "status", "cap_hit", "future_years_with_salary", "next_season_status",
            "games_now", "mpg_now", "mpg_last", "pie_last", "team_minutes_rank",
            "draft_year", "draft_number", "availability", "move_likelihood",
            "price_tier", "tier_reasons",
            "tradable_now", "tradable_from", "trade_restriction", "route", "send_out",
            "tax_change", "roster_note", "route_note", "realistic"]
    df["as_of"] = as_of.isoformat()
    return (df[cols + ["as_of"]].sort_values(["realistic", "price_tier", "mpg_last"],
                                             ascending=[False, True, False], kind="mergesort")
            .reset_index(drop=True))


def output_path(prefix: str, season: str) -> Path:
    return PROCESSED_DIR / f"availability_{prefix}_{season}.csv"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--team", default="oklahoma-city-thunder")
    ap.add_argument("--prefix", default="okc", help="prefix of the team's manual files")
    ap.add_argument("--season", default="2026-27")
    ap.add_argument("--last-season", default="2025-26")
    ap.add_argument("--budget-line", default="second_apron",
                    choices=["second_apron", "first_apron"])
    args = ap.parse_args(argv)
    cy = cap_year(args.season)
    rd = lambda n: pd.read_csv(PROCESSED_DIR / n)  # noqa: E731
    salaries = rd(f"salaries_{args.season}.csv")
    team_cap = rd(f"team_cap_{args.season}.csv")
    current = rd(f"players_{args.season}_to_date.csv")
    standings = rd(f"standings_{args.season}.csv")
    last = rd(f"league_players_{args.last_season}.csv")
    opt = lambda n: (pd.read_csv(PROCESSED_DIR / n)  # noqa: E731
                     if (PROCESSED_DIR / n).exists() else None)
    player_index = opt(f"player_index_{args.season}.csv")
    moves = opt(f"deadline_moves_{args.last_season}.csv")
    for name, frame in (("player index", player_index), ("deadline moves", moves)):
        if frame is None:
            print(f"NOTE: no {name} file; that availability check is skipped")
    as_of = date.fromisoformat(str(current["as_of"].iloc[0]))
    budget = load_budget(args.team, salaries, team_cap, cy, args.prefix,
                         hard_line=args.budget_line)
    out = build(args.team, args.season, salaries, team_cap, current, last, standings,
                budget, as_of, player_index=player_index, deadline_moves=moves)
    path = output_path(args.prefix, args.season)
    out.to_csv(path, index=False)
    room = budget.budget_line - budget.cap.apron_salary
    print(f"{args.team}: ${room:,} under the {args.budget_line.replace('_', ' ')} "
          f"(as of {as_of}); roster {budget.cap.standard_roster}/15")
    print(out.groupby(["realistic", "price_tier"]).size().to_string())
    print(out["availability"].value_counts().to_string())
    print(f"Wrote {path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
