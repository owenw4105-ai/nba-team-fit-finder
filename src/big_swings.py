"""Big swings: sellers' core players a buyer could go after (h7g). Rules, not a model.

The cheap target lists ("Help now") leave out anyone priced as a real asset, so a seller's
best players never show up there (Owen, 2026-12-08: "selling teams potentially moving
their best players, with the caveat being their age"). This module builds a separate list.

* **Pool**: core players (big contract or top-3 minutes) on sellers, 26 or older, from the
  keep-tiers file (``seller_core``, ``src.league_budgets``). 30+ "could be moved" (sellers
  moved 3 of 8 such players at the 2025-26 deadline); 26-29 are "hard to pry loose"
  (none of 8 moved). Model assumptions, not reported availability. 25 and under stay untouchable and aren't here.
* **Buyers**: contenders and middle teams (sellers don't buy stars).
* **Deal**: the usual package builder (``src.availability.okc_route``) with up to
  ``MAX_STAR_PACKAGE`` players, since matching a $35-58M salary usually takes 3-4. A
  contender's rotation players may go in (they're "prefer to keep: only in a bigger deal",
  and this is that deal); the card still flags them. Out for the season or no legal
  package before the deadline: left out.
* **Fit**: the same need fit as the main list (``src.targets.rank``); only players who
  cover a thin spot of the buyer's are kept, ranked by the same score.
* **Price**: "real asset: firsts or young players". Pricing from past trades didn't work
  (rank correlation ~0.25), so no pick count is guessed.

Written to ``data/processed/league_swings_<season>.csv`` (``buyer`` column). Nothing here
changes the main lists, the needs or the backtest.
"""
from __future__ import annotations

from datetime import date

import pandas as pd

from src import availability as av
from src import targets as tg
from src import package_fit as pf
from src.cap_config import cap_year
from src.cap_rules import TeamCap, aggregation_relied_on, check_trade

MAX_STAR_PACKAGE = 4
BUYER_POSTURES = ("buyer", "middle")
# h7i (Owen + ChatGPT, 2026-12-08): plain labels that don't claim more than we know; the
# age rule and the evidence live in the tooltip (STAR_TIP) and on How it works
STAR_LABEL = {av.KEEP_AVAILABLE: "Could be moved", av.KEEP_PREFER: "Hard to pry loose"}
STAR_TIP = ("A model assumption, not reported availability: from the seller's posture, the "
            "player's age (30+ could be moved, 26-29 hard to pry loose) and one deadline of "
            "evidence (2025-26: sellers moved 3 of 8 core players aged 30+, none of 18 "
            "younger).")
STAR_PRICE = "real asset: firsts or young players"


def star_pool(tiers: pd.DataFrame) -> pd.DataFrame:
    """Sellers' core players 26+ (the keep-tiers file's ``seller_core`` rows)."""
    if tiers is None or not len(tiers) or "seller_core" not in tiers:
        return pd.DataFrame(columns=["team_slug", "player_name", "tier", "reason", "age"])
    t = tiers[tiers["seller_core"].astype(str).str.lower().isin(["true", "1"])]
    return t[["team_slug", "player_name", "tier", "reason", "age"]].reset_index(drop=True)


def swings(slug: str, posture: str, everyone: pd.DataFrame, budget: av.Budget,
           pool: pd.DataFrame, needs: pd.DataFrame, d: dict, as_of,
           season: str = "2026-27") -> pd.DataFrame:
    """Big-swing targets for one buyer. ``everyone``: the buyer's full availability table
    (``src.availability.build``, before the realistic filter)."""
    if posture not in BUYER_POSTURES or not len(pool) or not len(everyone):
        return pd.DataFrame()
    key = set(zip(pool["team_slug"], pool["player_name"]))
    a = everyone[[k in key for k in zip(everyone["team_slug"], everyone["player_name"])]]
    a = a[a.get("injury", pd.Series("", index=a.index)).fillna("") != "out past the deadline"]
    if not len(a):
        return pd.DataFrame()
    cy = cap_year(season)
    routes = pd.DataFrame([av.okc_route(r, budget, cy, as_of, max_package=MAX_STAR_PACKAGE)
                           for _, r in a.iterrows()], index=a.index)
    a = pd.concat([a.drop(columns=[c for c in routes.columns if c in a]), routes], axis=1)
    a = a[a["route"] != av.ROUTE_NONE].copy()
    if not len(a):
        return pd.DataFrame()
    a["returns"], a["expanded_note"], a["expand_fail"] = "", "", ""   # h7j
    for i in a.index[needs_expanding(a)]:
        upd = expand(a.loc[i], budget, d, season, cy)
        for k, v in upd.items():
            a.at[i, k] = v
    a["realistic"] = True                    # rank() reads only realistic rows
    t = tg.rank(a, d["roles"], needs, None, d["last"], d.get("skills"), d.get("role_scores"))
    t = t[t["need_score"] > 0].copy()
    if not len(t):
        return t
    tier = pool.set_index(["team_slug", "player_name"])
    t["star_tier"] = [STAR_LABEL.get(tier["tier"].get((s, n)), "")
                      for s, n in zip(t["team_slug"], t["player_name"])]
    t["star_reason"] = [tier["reason"].get((s, n), "")
                        for s, n in zip(t["team_slug"], t["player_name"])]
    t["star_price"] = STAR_PRICE + firsts_text(slug, d.get("pick_values"))
    t["sweetener"] = ""
    return t.reset_index(drop=True)


def firsts_text(slug: str, pick_values: pd.DataFrame | None) -> str:
    """h7h (Owen: "we could look into adding picks"): the buyer's tradable first-round picks,
    so the price line says what it could actually offer (picks likely to convey: 50%+).
    No pick count is guessed.
    '; can trade 2028 OKC (swap), 2029, 2031 1sts' or '; no tradable firsts'."""
    from src.ui import TEAM_COLORS
    if pick_values is None or not len(pick_values):
        return ""
    abbr = TEAM_COLORS.get(slug, ("",))[0]
    p = pick_values[(pick_values["holder"] == abbr) & (pick_values["round"] == 1)
                    & pick_values["tradable"].astype(str).str.lower().eq("true")
                    & (pd.to_numeric(pick_values["p_pick"], errors="coerce") >= 0.5)]
    if not len(p):
        return "; no tradable firsts (young players only)"
    p = p.sort_values("year")
    parts = [f"{int(y)}" + ("" if o == abbr else f" {o}")
             + (" (swap)" if str(st).lower() == "swap" else "")
             for y, o, st in zip(p["year"], p["original"], p.get("status", p["method"]))]
    more = f" +{len(parts) - 5} more" if len(parts) > 5 else ""
    return "; can trade " + ", ".join(parts[:5]) + more + " 1sts"


# --- h7j: two-way star deals ------------------------------------------------------------------
# A star deal can send the seller 3-4 players for one, and a full seller can't fit them.
# Real star trades send players back (the Davis trade was 4-for-3). For a package flagged
# only because the seller can't fit the extra bodies, add the fewest returning players that
# fix it, then re-run every check for both teams (ChatGPT review, 2026-12-08).
EXPANDED_LABEL = "Expanded star package: players added for roster room"


def needs_expanding(a: pd.DataFrame) -> pd.Series:
    """Only packages flagged because the seller can't fit the extra players; every other
    package, legal or not, is left exactly as it is."""
    return a["other_note"].fillna("").str.contains("rotation player")


def filler_pool(seller: str, star: str, d: dict, season: str, deadline=av.TRADE_DEADLINE):
    """The seller's players who could come back: tradable before the deadline, not core
    or a keeper (untouchable / prefer to keep), not the star. Each: (name, cap hit,
    minutes, seasons left after this one)."""
    t = d["tiers"]
    t = t[(t["team_slug"] == seller) & (t["player_name"] != star)
          & (t["tier"] == av.KEEP_AVAILABLE) & t["cap_hit"].notna()]
    years = av.contract_years(d["salaries"], season, seller)
    out = []
    for _, r in t.iterrows():
        when = av._restriction_date(r.get("trade_restriction"))
        if "Poison pill" in str(r.get("trade_restriction") or "") or (when and when > deadline):
            continue
        out.append((r["player_name"], int(r["cap_hit"]),
                    0.0 if pd.isna(r.get("mpg_now")) else float(r["mpg_now"]),
                    int(years.get(r["player_name"], 0))))
    return out


def held_dates(tiers: pd.DataFrame, team: str) -> dict:
    """h7z4: a team's players -> first day each may be aggregated (only those with a date)."""
    if "no_aggregate_until" not in tiers:
        return {}
    t = tiers[(tiers["team_slug"] == team) & tiers["no_aggregate_until"].notna()]
    return {r["player_name"]: date.fromisoformat(str(r["no_aggregate_until"])[:10])
            for _, r in t.iterrows() if str(r["no_aggregate_until"]).strip()}


def _team_cap(d: dict, slug: str) -> TeamCap | None:
    row = d["team_cap"][d["team_cap"]["team_slug"] == slug]
    if not len(row):
        return None
    r = row.iloc[0]
    return TeamCap(slug, int(r["cap_allocations"]), int(r["tax_salaries"]),
                   int(r["apron_salaries"]), int(r["standard_players"]))


def aggregation_date(row, budget: av.Budget, seller_cap: TeamCap, sent: list,
                     sent_sal: list, returns: list, cy, as_of, seller_held: dict) -> date:
    """h7z4: the first day this two-way star deal is legal under the no-aggregation rule
    (CBA Art. VII, Sec. 6(j)(4)(i)), on both sides: the buyer's outgoing players (``sent``)
    and the seller's (the star plus ``returns``). ``seller_held``: the seller's player ->
    first day his salary may be aggregated. Starts from the package's own date."""
    when = (date.fromisoformat(str(row["available_from"])[:10])
            if str(row.get("available_from") or "").strip() else as_of)
    star_sal = int(row["cap_hit"]) if pd.notna(row["cap_hit"]) else 0
    back = [c for _, c, _, _ in returns]
    held = [(n, s) for n, s in zip(sent, sent_sal)
            if n in budget.no_aggregate and budget.no_aggregate[n] > when]
    if held and aggregation_relied_on(budget.cap, sent_sal, [s for _, s in held],
                                      [star_sal] + back, cy):
        when = max([when] + [budget.no_aggregate[n] for n, _ in held])
    theirs = [(row["player_name"], star_sal)] + [(n, c) for n, c, _, _ in returns]
    held = [(n, s) for n, s in theirs if n in seller_held and seller_held[n] > when]
    if held and aggregation_relied_on(seller_cap, [s for _, s in theirs],
                                      [s for _, s in held], sent_sal, cy):
        when = max([when] + [seller_held[n] for n, _ in held])
    return when


def try_returns(row, budget: av.Budget, seller_cap: TeamCap, sent: list, sent_sal: list,
                returns: list, rooms: tuple, cy, as_of,
                seller_held: dict | None = None) -> tuple[dict | None, str]:
    """Check a star deal with ``returns`` coming back. (fields, '') when it passes, else
    (None, which check failed: 'buyer salary' / 'seller salary' / 'buyer roster' /
    'seller roster' / 'aggregation after the deadline')."""
    star_sal = int(row["cap_hit"]) if pd.notna(row["cap_hit"]) else 0
    back = [c for _, c, _, _ in returns]
    names_back = tuple(n for n, _, _, _ in returns)
    buy = check_trade(budget.cap, sent_sal, [star_sal] + back, cy)
    if not buy.legal or budget.cap.apron_salary + star_sal + sum(back) - sum(sent_sal) \
            > budget.budget_line:
        return None, "buyer salary"
    sell = check_trade(seller_cap, [star_sal] + back, sent_sal, cy)
    if not sell.legal:
        return None, "seller salary"
    dated = {}
    if as_of is not None:                                         # h7z4
        when = aggregation_date(row, budget, seller_cap, sent, sent_sal, returns, cy, as_of,
                                seller_held or {})
        if when > av.TRADE_DEADLINE:
            return None, "aggregation after the deadline"
        dated = {"available_from": when.isoformat() if when > as_of else "",
                 "send_out": av._package_text(tuple(sent), when, as_of)}
    cut = av.waivers(budget, tuple(sent), buy.roster_spots_needed)
    if len(cut) < buy.roster_spots_needed:
        return None, "buyer roster"
    open_spots, fringe = rooms
    fringe = tuple(f for f in fringe if f not in names_back)     # can't waive a returner
    need = max(0, len(sent) - 1 - len(returns) - open_spots)
    if need > len(fringe):
        return None, "seller roster"
    their = tuple(fringe[:need])
    return {**dated, "returns": " + ".join(names_back), "expanded_note": EXPANDED_LABEL,
            "waive": " + ".join(cut), "waive_note": av.waive_note(budget, cut),
            "other_waive": " + ".join(their),
            "other_note": (f"they'd waive {' + '.join(their)} to make room" if their else ""),
            "tax_change": round(buy.tax_change),
            "roster_note": (f"roster full: waive {' + '.join(cut)}" if cut else "")}, ""


def expand(row, budget: av.Budget, d: dict, season: str, cy) -> dict:
    """h7j: the fewest returning players that let a full seller take this star package,
    in at most two meaningfully different tries. When it can't be fixed the package stays
    as it was, flagged, with the reason in ``expand_fail``."""
    from src.trade_finder import outgoing_names
    seller = row["team_slug"]
    sent = outgoing_names(row.get("send_out"))
    rooms = budget.other_rooms.get(seller)
    seller_cap = _team_cap(d, seller)
    if not sent or rooms is None or seller_cap is None:
        return {"expand_fail": "no package data"}
    open_spots, fringe = rooms
    need = max(0, len(sent) - 1 - open_spots - len(fringe))    # minimum players back
    pool = filler_pool(seller, row["player_name"], d, season)
    if need == 0:
        return {"expand_fail": "no players needed"}
    if len(pool) < need:
        return {"expand_fail": "seller has too few non-core players to send back"}
    sal = dict((n, c) for n, c, _ in budget.outgoing)
    sent_sal = [sal.get(n, 0) for n in sent]
    as_of = (date.fromisoformat(str(d["current"]["as_of"].iloc[0])[:10])     # h7z4
             if "current" in d and len(d["current"]) else None)
    seller_held = held_dates(d["tiers"], seller)
    # try 1: the players a seller parts with most easily: fewest minutes, then expiring,
    # then the smallest salary
    first = sorted(pool, key=lambda p: (p[2], p[3], p[1]))[:need]
    ok, why = try_returns(row, budget, seller_cap, sent, sent_sal, first, rooms, cy, as_of,
                          seller_held)
    if ok is None:
        # try 2 aims at what failed: the buyer can't take more salary -> the cheapest
        # players; the seller has to send more salary -> the biggest salaries
        if why == "buyer salary":
            second = sorted(pool, key=lambda p: (p[1], p[2]))[:need]
        elif why == "seller salary":
            second = sorted(pool, key=lambda p: (-p[1], p[2]))[:need]
        else:
            return {"expand_fail": why}
        if [p[0] for p in second] == [p[0] for p in first]:
            return {"expand_fail": why}
        ok, why = try_returns(row, budget, seller_cap, sent, sent_sal, second, rooms, cy,
                              as_of, seller_held)
        if ok is None:
            return {"expand_fail": why}
    # re-run the rotation and coverage checks for both teams with the returns included
    returns = ok["returns"].split(" + ")
    view = budget.coverage
    other = budget.other_views.get(seller)
    cut = tuple(x for x in ok["waive"].split(" + ") if x)
    if view is not None:
        star = pf.target_arrival(view, row, other)
        back = pf.departures(other, returns) if other is not None else []
        arrivals = [star] + back
        gone = tuple(sent) + cut
        ok["leaves_thin"] = "; ".join(cv_label(f) for f in pf.hurt(view, gone, arrivals))
        ok["coverage_change"] = pf.change_text(view, gone, arrivals)
        ok["minutes_change"] = pf.minutes_text(view, gone, arrivals)
        ok["loses"] = pf.loses_text(view, gone, waived=cut)
        if other is not None:
            leaving = (row["player_name"],) + tuple(returns) + tuple(
                x for x in ok["other_waive"].split(" + ") if x)
            incoming = pf.departures(view, sent)
            ok["seller_change"] = pf.change_text(other, leaving, incoming)
            ok["seller_minutes"] = pf.minutes_text(other, leaving, incoming)
    return ok


def cv_label(fam: str) -> str:
    from src.coverage import FAMILY_LABEL
    return FAMILY_LABEL[fam]


def could_sell(team: str, tiers: pd.DataFrame, all_swings: pd.DataFrame,
               roles_line=None) -> pd.DataFrame:
    """For a seller's Team page: one row per core player 26+, with the buyers he fits and
    can be matched with ("Big swings" rows)."""
    pool = star_pool(tiers)
    pool = pool[pool["team_slug"] == team]
    if not len(pool):
        return pd.DataFrame()
    mine = tiers[tiers["team_slug"] == team].set_index("player_name")
    rows = []
    for _, p in pool.iterrows():
        s = (all_swings[(all_swings["team_slug"] == team)
                        & (all_swings["player_name"] == p["player_name"])]
             if len(all_swings) else pd.DataFrame())
        s = s.sort_values("score", ascending=False) if len(s) else s
        rows.append({
            "player_name": p["player_name"], "nba_player_id": mine["nba_player_id"].get(
                p["player_name"]),
            "age": p["age"], "cap_hit": mine["cap_hit"].get(p["player_name"]),
            "mpg": mine["mpg_now"].get(p["player_name"]),
            "status": STAR_LABEL.get(p["tier"], ""),
            "why": p["reason"],
            "fits": len(s),
            "buyers": list(s["buyer"]) if len(s) else [],
        })
    out = pd.DataFrame(rows)
    order = {STAR_LABEL[av.KEEP_AVAILABLE]: 0, STAR_LABEL[av.KEEP_PREFER]: 1}
    return out.sort_values(["status", "fits"], key=lambda c: c.map(order) if c.name == "status"
                           else -c).reset_index(drop=True)
