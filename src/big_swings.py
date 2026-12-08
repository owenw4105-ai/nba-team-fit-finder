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

import pandas as pd

from src import availability as av
from src import targets as tg
from src.cap_config import cap_year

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
