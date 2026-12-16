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
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path

import pandas as pd

from src.cap_config import CapYear, cap_year
from src.cap_rules import aggregation_relied_on, TeamCap, TradeException, check_trade
from src import coverage as cv
from src import package_fit as pf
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
ROOKIE = "unlikely (this season's rookie)"   # h4: teams almost never move a rookie in year one
# market map (d3): the owning team's own keep tiers (src.league_budgets)
UNTOUCHABLE_OWNER = "untouchable (a core player for his team)"
UNLIKELY_OWNER = "unlikely (his team would rather keep him)"

ROUTE_TPE = "picks only (trade exception)"
ROUTE_MATCH = "salary matching"
ROUTE_TWO_WAY = "two-way slot"
ROUTE_NONE = "no route under the budget line"

# Step 4 (c8): the team's own players, from data/manual/<team>_keep_tiers.csv
KEEP_UNTOUCHABLE, KEEP_PREFER, KEEP_AVAILABLE = "untouchable", "prefer_keep", "available"
TRADE_DEADLINE = date(2027, 2, 11)   # 2026-27 deadline as used in the app
# Most players a team sends in one deal. h7h (Owen, 2026-12-08: "a team can't dump their
# roster for one player"): at the 2025-26 deadline 39 of 54 trade sides sent one player,
# 11 sent two, and the four that sent 3-4 were both star trades (JJJ, Anthony Davis), with
# players going both ways. Star deals (src.big_swings) allow 4.
MAX_PACKAGE = 2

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
    "rookies_unlikely": True,      # this season's draft class: unlikely, whatever the team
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
    # step c8: keep tier per outgoing player (missing = available) and the date a recently
    # acquired player can first be combined with other salary
    tiers: dict = field(default_factory=dict)
    no_aggregate: dict = field(default_factory=dict)
    minutes: dict = field(default_factory=dict)   # mpg this season: cost of losing him
    # step g1: seasons left after this one, so a shorter deal goes out first as salary filler
    years: dict = field(default_factory=dict)
    # h7e: the buyer's role coverage (src.package_fit.CoverageView); None = don't check
    coverage: object = None
    # h7e2: contract status per player (salary / non_guaranteed / ...), to pick who would
    # be waived when a deal needs a roster spot
    contract_status: dict = field(default_factory=dict)
    # h7e2: first-round picks still on their rookie deals: teams don't waive them to open
    # a roster spot (they'd trade them first)
    no_waive: frozenset = frozenset()
    # h7h: the other teams' roster room: team_slug -> (open standard spots, names of
    # end-of-bench players it could waive). A 2-for-1 puts an extra body on their roster
    other_rooms: dict = field(default_factory=dict)
    # h7i: every team's rotation view (src.package_fit), for the other side of the deal
    other_views: dict = field(default_factory=dict)
    # h7l (QA B1): every team's cap position, so the other side's salary matching is
    # checked too; empty = not checked (the single-team OKC path)
    other_caps: dict = field(default_factory=dict)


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
                hard_line: str = "second_apron",
                current: pd.DataFrame | None = None) -> Budget:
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
    out, tiers, no_agg = [], {}, {}
    mine = salaries[(salaries["team_slug"] == team_slug) & (salaries["section"] == "active")
                    & (salaries["season"] == cy.season)].set_index("player_name")
    keep = manual_dir / f"{prefix}_keep_tiers.csv"
    if keep.exists():           # step c8: every non-untouchable player can go in a package
        k = pd.read_csv(keep)
        bad = set(k["tier"]) - {KEEP_UNTOUCHABLE, KEEP_PREFER, KEEP_AVAILABLE}
        if bad:
            raise ValueError(f"{keep.name}: unknown tier(s) {sorted(bad)}")
        for _, r in k[k["tier"] != KEEP_UNTOUCHABLE].iterrows():
            name = r["player_name"]
            if name not in mine.index or pd.isna(mine.loc[name, "cap_hit"]):
                continue
            restriction = mine.loc[name, "trade_restriction"]
            if "Poison pill" in str(restriction or ""):
                continue
            out.append((name, int(mine.loc[name, "cap_hit"]), _restriction_date(restriction)))
            tiers[name] = r["tier"]
            if pd.notna(r.get("no_aggregate_until")) and str(r["no_aggregate_until"]).strip():
                no_agg[name] = date.fromisoformat(str(r["no_aggregate_until"])[:10])
    else:                       # older setup: a plain list of players OKC would send out
        p = manual_dir / f"{prefix}_outgoing_salary.csv"
        if p.exists():
            for name in pd.read_csv(p)["player_name"]:
                if name in mine.index and pd.notna(mine.loc[name, "cap_hit"]):
                    out.append((name, int(mine.loc[name, "cap_hit"]),
                                _restriction_date(mine.loc[name, "trade_restriction"])))
    line = {"second_apron": cy.second_apron, "first_apron": cy.first_apron}[hard_line]
    two_way_open = max(0, 3 - int(t["two_way_players"]))
    minutes = {}
    if current is not None and len(current):
        mpg = current.drop_duplicates("player_id").set_index("player_id")["mpg"]
        for name, _, _ in out:
            pid = mine.loc[name, "nba_player_id"] if name in mine.index else None
            minutes[name] = float(mpg.get(pid, 0.0)) if pd.notna(pid) else 0.0
    status = mine["status"].to_dict() if "status" in mine else {}
    return Budget(team_slug, cap, tuple(tpes), tuple(out), line, two_way_open, tiers, no_agg,
                  {k: (0.0 if pd.isna(v) else v) for k, v in minutes.items()},
                  contract_status=status)


def contract_years(salaries: pd.DataFrame, season: str, team_slug: str) -> dict[str, int]:
    """{player: seasons with salary after this one} for one team."""
    act = salaries[(salaries["section"] == "active") & (salaries["team_slug"] == team_slug)
                   & (salaries["season"] > season) & salaries["cap_hit"].notna()]
    return act.groupby("player_name").size().astype(int).to_dict()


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
    if rules.get("rookies_unlikely", True) and pd.notna(r.get("draft_year")) \
            and int(r["draft_year"]) == draft_year_now:
        return ROOKIE
    recent = (pd.notna(r.get("draft_year")) and pd.notna(r.get("draft_number"))
              and r["draft_year"] > draft_year_now - rules["recent_drafts"]
              and r["draft_number"] <= rules["high_pick"])
    if recent and r.get("posture") != "seller":
        return UNLIKELY
    return AVAILABLE


def _package_text(names, when: date, as_of: date) -> str:
    return " + ".join(names) + (f" (from {when:%b} {when.day})" if when > as_of else "")


WAIVE_MAX_MPG = 10.0          # h7e2: only end-of-bench players get waived ...
WAIVE_MAX_SALARY = 4_000_000  # ... on about a minimum deal, or a non-guaranteed one


def waivers(b: Budget, sent: tuple, spots: int) -> tuple:
    """h7e2: who a full team would waive to open ``spots`` roster spots: end-of-bench
    players only (under ``WAIVE_MAX_MPG`` this season, and non-guaranteed or on about a
    minimum salary). Non-guaranteed first, then the smallest salary (in $1M steps, so most
    minimum deals tie), then the fewest minutes. Never a prefer-to-keep player or one
    already in the package; untouchables aren't in ``b.outgoing`` at all. May return fewer
    than ``spots`` names: then the option is roster-blocked (see ``okc_route``)."""
    if spots <= 0:
        return ()

    def fringe(n, c):
        ng = b.contract_status.get(n) == "non_guaranteed"
        return b.minutes.get(n, 0.0) < WAIVE_MAX_MPG and (ng or c <= WAIVE_MAX_SALARY)

    pool = [(n, c) for n, c, _ in b.outgoing
            if n not in sent and b.tiers.get(n) != KEEP_PREFER and n not in b.no_waive
            and fringe(n, c)]
    pool.sort(key=lambda x: (b.contract_status.get(x[0]) != "non_guaranteed",
                             round(x[1] / 1e6), b.minutes.get(x[0], 0.0)))
    return tuple(n for n, _ in pool[:spots])


def roster_rooms(team_cap: pd.DataFrame, tiers: pd.DataFrame, statuses: dict,
                 no_waive: dict | None = None, max_roster: int = 15) -> dict:
    """h7h: team_slug -> (open standard spots, end-of-bench players it could waive), using
    the same end-of-bench rule as ``waivers``. ``statuses``: player name -> contract
    status; ``no_waive``: team_slug -> rookie first-rounders."""
    rooms = {}
    no_waive = no_waive or {}
    for slug, g in tiers.groupby("team_slug"):
        row = team_cap[team_cap["team_slug"] == slug]
        open_spots = (max(0, max_roster - int(row["standard_players"].iloc[0]))
                      if len(row) else 0)
        b = Budget(slug, TeamCap(slug, 0, 0, 0, 0), (), tuple(
            (n, int(c) if pd.notna(c) else 0, None)
            for n, c, t in zip(g["player_name"], g["cap_hit"], g["tier"])
            if t != KEEP_UNTOUCHABLE), 0, 0,
            dict(zip(g["player_name"], g["tier"])), {},
            {n: (0.0 if pd.isna(m) else float(m)) for n, m in zip(g["player_name"],
                                                                g["mpg_now"])},
            contract_status=statuses, no_waive=no_waive.get(slug, frozenset()))
        rooms[slug] = (open_spots, waivers(b, (), len(g)))
    return rooms


def waive_note(b: Budget, cut: tuple) -> str:
    """'his $2.4M stays on the books' for guaranteed deals ('' for non-guaranteed ones)."""
    money = [c for n, c, _ in b.outgoing
             if n in cut and b.contract_status.get(n) != "non_guaranteed" and c > 0]
    if not money:
        return ""
    total = sum(money) / 1e6
    who = "his" if len(cut) == 1 else "their"
    return f"{who} ${total:.1f}M stays on the books"


def okc_route(r: pd.Series, b: Budget, cy: CapYear, as_of: date,
              deadline: date = TRADE_DEADLINE, max_package: int = MAX_PACKAGE) -> dict:
    """Best legal way for the team to take on this player, plus the other legal packages.

    Packages (step c8) come from the team's own non-untouchable players. Preference:
    fewest prefer-to-keep players, then the fewest of *their* minutes (an injured prospect
    before a rotation vet: sending Caruso to fill Caruso's role makes no sense), then fewest
    players, then (step g1) the fewest minutes sent in 5-mpg steps and the fewest contract
    years sent, then smallest tax bill. A package that only becomes legal later (trade
    restriction, or the 2-month no-aggregation rule for a recently acquired player) counts
    if it's possible before the trade deadline; if the best package has to wait, the best
    one possible *now* is shown next to it.
    """
    hit = int(r["cap_hit"]) if pd.notna(r["cap_hit"]) else 0
    base = {"uses_keep": "", "available_from": "", "n_packages": 0, "other_packages": "",
            "now_option": "", "loses": "", "leaves_thin": "", "coverage_change": "",
            "waive": "", "waive_note": "", "other_waive": "", "other_note": "",
            "minutes_change": "", "seller_change": "", "seller_minutes": ""}
    view = b.coverage
    gain = (pf.target_arrival(view, r, b.other_views.get(r.get("team_slug")))
            if view is not None else None)                     # h7i/h7k: an arrival
    hurt_cache: dict = {}
    cut_cache: dict = {}

    def cuts(o) -> tuple:
        """h7e2: who'd be waived to open the roster spots this option needs."""
        if o[4] not in cut_cache:
            cut_cache[o[4]] = waivers(b, o[4], o[5].roster_spots_needed)
        return cut_cache[o[4]]

    seller = r.get("team_slug")
    open_spots, their_fringe = b.other_rooms.get(seller, (None, ()))

    def their_cuts(o) -> tuple[tuple, bool]:
        """h7h: who the other team waives to fit the extra players it takes in, and
        whether that's impossible (nobody at the end of its bench)."""
        if open_spots is None:
            return (), False
        need = max(0, len(o[4]) - 1 - open_spots)
        return tuple(their_fringe[:need]), need > len(their_fringe)

    def hurts(o) -> list[str]:
        """h7e: families this option drops a tier, counting anyone waived (empty without
        a coverage view)."""
        names = o[4] + cuts(o)
        if view is None or not names:
            return []
        if names not in hurt_cache:
            hurt_cache[names] = pf.hurt(view, names, gain)
        return hurt_cache[names]

    if r["status"] == "two_way":
        ok = b.two_way_open > 0
        return {**base, "route": ROUTE_TWO_WAY if ok else ROUTE_NONE, "send_out": "",
                "tax_change": 0.0, "roster_note": "" if ok else "two-way slots full (3/3)",
                "route_note": "two-way contracts don't count against the cap"}
    their_cap = b.other_caps.get(r.get("team_slug"))

    def their_side_ok(sal: list) -> bool:
        """h7l (QA B1): the other team sends ``hit`` and takes ``sal`` back; it has to
        pass the same salary rules (before h7l only the buyer was checked, and 830 of
        2,293 packages broke them for the other team)."""
        if their_cap is None:
            return True
        return check_trade(their_cap, [hit], list(sal), cy).legal

    options = []   # (keep names, k, tax, route, send names, chk, label, when)
    for tpe in sorted(b.exceptions, key=lambda t: t.amount):
        chk = check_trade(b.cap, [], [hit], cy, tpe=tpe)
        if chk.legal and b.cap.apron_salary + hit <= b.budget_line:
            options.append(((), 0, chk.tax_change, ROUTE_TPE, (), chk, tpe.label, as_of))
            break
    for k in range(1, max_package + 1):
        for combo in itertools.combinations(b.outgoing, k):
            when = max([as_of] + [d for _, _, d in combo if d is not None])
            sal = [s for _, s, _ in combo]
            if k > 1:
                # h7z4: a recently traded player's salary can't be *aggregated* before his
                # date (CBA Art. VII, Sec. 6(j)(4)(i)); he can still go in a bigger package
                # when the matching works without his salary, or the team ends under the cap
                held = [(n, s) for n, s, _ in combo
                        if n in b.no_aggregate and b.no_aggregate[n] > when]
                if held and aggregation_relied_on(b.cap, sal, [s for _, s in held], [hit],
                                                  cy):
                    when = max([when] + [b.no_aggregate[n] for n, _ in held])
            if when > deadline:
                continue
            chk = check_trade(b.cap, sal, [hit], cy)
            if chk.legal and b.cap.apron_salary + hit - sum(sal) <= b.budget_line \
                    and their_side_ok(sal):
                names = tuple(n for n, _, _ in combo)
                keep = tuple(n for n in names if b.tiers.get(n) == KEEP_PREFER)
                options.append((keep, k, chk.tax_change, ROUTE_MATCH, names, chk, "", when))
    if not options:
        return {**base, "route": ROUTE_NONE, "send_out": "", "tax_change": float("nan"),
                "roster_note": "",
                "route_note": f"${hit:,} won't fit under the budget line with a trade "
                              "exception or a legal package before the deadline"}

    if view is not None:                       # h7e: one pass over every legal package
        packs = [o[4] + cuts(o) for o in options]
        for names, fams in zip(packs, pf.hurt_counts(view, packs, gain)):
            hurt_cache[names] = fams

    def key(o):
        # step g1: among packages equal on protected players and size, send the smaller
        # role (fewer minutes, in 5-mpg steps) and the shorter contracts first.
        # h7e: right after protected players, fewer families dropping a tier
        # h7e2: an option whose roster spot can only be opened by cutting a real player
        # (nobody at the end of the bench) goes after every option that doesn't need that
        blocked = len(cuts(o)) < o[5].roster_spots_needed
        # h7h: same for the other team's roster when it takes more players than it sends
        their_blocked = their_cuts(o)[1]
        return (len(o[0]), round(sum(b.minutes.get(n, 0.0) for n in o[0]), 1), blocked,
                their_blocked, len(hurts(o)), o[1],
                round(sum(b.minutes.get(n, 0.0) for n in o[4]) / 5),
                sum(b.years.get(n, 0) for n in o[4]), o[2])
    options.sort(key=key)
    best = options[0]
    now = [o for o in options if o[7] <= as_of]
    now_alt = now[0] if best[7] > as_of and now else None
    keep, k, tax, route, names, chk, label, when = best
    cut = cuts(best)
    roster = (f"must waive/trade {chk.roster_spots_needed} to open a roster spot"
              if chk.roster_spots_needed else "")
    if cut:
        roster = f"roster full: waive {' + '.join(cut)}"
    if len(cut) < chk.roster_spots_needed:
        roster = ("roster full: " + (f"waive {' + '.join(cut)} and " if cut else "")
                  + "cut or trade a rotation player (no end-of-bench player to waive)")
    others = [_package_text(o[4], o[7], as_of) for o in options
              if o is not best and o[3] == ROUTE_MATCH][:4]
    fit = {"loses": "", "leaves_thin": "", "coverage_change": "", "minutes_change": "",
           "seller_change": "", "seller_minutes": ""}
    if view is not None:
        thin = hurts(best)
        gone = names + cut
        fit = {"loses": pf.loses_text(view, gone, waived=cut) if gone else "",
               "leaves_thin": "; ".join(cv.FAMILY_LABEL[f] for f in thin),
               "coverage_change": pf.change_text(view, gone, gain),
               "minutes_change": pf.minutes_text(view, gone, gain)}
        other = b.other_views.get(seller)
        if other is not None:              # h7i: the other team's rotation after the deal
            arrivals = pf.departures(view, names)
            leaving = (r.get("player_name"),) + tuple(their_cuts(best)[0])
            fit["seller_change"] = pf.change_text(other, leaving, arrivals)
            fit["seller_minutes"] = pf.minutes_text(other, leaving, arrivals)
    fit["waive"] = " + ".join(cut)
    fit["waive_note"] = waive_note(b, cut)
    other_cut, other_blocked = their_cuts(best)
    fit["other_waive"] = " + ".join(other_cut)
    fit["other_note"] = ("they'd have to cut a rotation player to fit the extra players"
                         if other_blocked else
                         f"they'd waive {' + '.join(other_cut)} to make room" if other_cut
                         else "")
    return {**fit, "route": route,
            "send_out": _package_text(names, when, as_of) if names else "",
            "tax_change": round(tax), "roster_note": roster, "route_note": label,
            "uses_keep": " + ".join(keep),
            "available_from": when.isoformat() if when > as_of else "",
            "n_packages": len([o for o in options if o[3] == ROUTE_MATCH]),
            "other_packages": "; ".join(others),
            "now_option": ("possible now: " + ("trade exception" if not now_alt[4] else
                                               "send " + " + ".join(now_alt[4]))
                           + (f" (needs prefer-to-keep: {' + '.join(now_alt[0])})"
                              if now_alt[0] else "")) if now_alt else ""}


def build(team_slug: str, season: str, salaries, team_cap, current, last, standings,
          budget: Budget, as_of: date, rules: dict = RULES,
          player_index: pd.DataFrame | None = None,
          deadline_moves: pd.DataFrame | None = None,
          owner_tiers: pd.DataFrame | None = None,
          postures: dict | None = None) -> pd.DataFrame:
    """``owner_tiers`` (market map): each player's keep tier on his own team. A player his
    team treats as untouchable is off the table; one it would rather keep is unlikely."""
    cy = cap_year(season)
    df = player_table(salaries, current, last, standings, season)
    df["team_minutes_rank"] = (df.groupby("team_slug")["minutes_now"]
                               .rank(ascending=False, method="first"))
    df = df[df["team_slug"] != team_slug].copy()
    df["posture"] = df["team_win_pct"].map(lambda w: team_posture(w, rules))
    if postures:                       # h7f: standings + payroll + Owen's overrides
        df["posture"] = df["team_slug"].map(postures).fillna(df["posture"])
    if player_index is not None and len(player_index):
        idx = player_index.drop_duplicates("player_id").set_index("player_id")
        df["draft_year"] = df["nba_player_id"].map(idx["draft_year"])
        df["draft_number"] = df["nba_player_id"].map(idx["draft_number"])
    else:
        df["draft_year"] = df["draft_number"] = float("nan")
    draft_year_now = int(season[:4])          # 2026-27 -> the 2026 draft is the latest
    df["availability"] = df.apply(lambda r: availability_status(r, rules, draft_year_now),
                                  axis=1)
    if owner_tiers is not None and len(owner_tiers):
        ot = owner_tiers.set_index(["team_slug", "player_name"])["tier"]
        tier = pd.Series([ot.get((t, n)) for t, n in zip(df["team_slug"], df["player_name"])],
                         index=df.index)
        free = df["availability"] == AVAILABLE
        df.loc[free & (tier == KEEP_UNTOUCHABLE), "availability"] = UNTOUCHABLE_OWNER
        df.loc[free & (tier == KEEP_PREFER), "availability"] = UNLIKELY_OWNER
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
            "tax_change", "roster_note", "route_note", "uses_keep", "available_from",
            "n_packages", "other_packages", "now_option", "loses", "leaves_thin",
            "coverage_change", "waive", "waive_note", "other_waive", "other_note",
            "minutes_change", "seller_change", "seller_minutes", "realistic"]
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
                         hard_line=args.budget_line, current=current)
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
