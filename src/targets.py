"""Rank realistic targets for a team (OKC first): build step 5.

Order of the questions, as agreed with Owen: **budget, then need, then fit/quality**.

1. **Budget / availability** (step 2): only players marked ``realistic`` in
   ``availability_<team>_<season>.csv`` are ranked. They are tradable now, have a legal
   route under the second apron, and are priced at most a protected first.
2. **Need** (step 4): how much of the team's *current* needs the player's roles cover.
   * A role match is worth the need's vacated minutes (primary offensive role or defensive
     profile = full credit, secondary offensive role = 60%).
   * A checklist gap (e.g. no rim protector in the top 9) counts as 15 minutes.
   * **Position fallback:** vacated perimeter or big minutes are also a need. A player of
     the right size gets 50% credit even without a matching role. That is how a "body for
     the wing minutes" like Clifford still registers.
   * Needs that end when an injured player returns are tagged "until return". The
     ``lasting_need_fit`` column counts only needs that don't end soon.
3. **Quality**: last season's PIE as a percentile among players with 500+ minutes (missing
   for rookies, shown as unknown, not as zero).

``score`` = 60% need fit + 30% quality percentile + 10% cost (cheaper tier and smaller tax
bill = higher). Need fit is half "now" and half "lasting" (each scaled 0-1 within the
list), so players who help now *and* after the injured players return rank highest. The weights are a hand-set starting
point to review, not fitted. Every component is in the output, so the ranking can be read
and re-sorted.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_ingestion import PROCESSED_DIR, PROJECT_ROOT
from src.needs import NOT_A_ROLE

WEIGHTS = {"need": 0.6, "quality": 0.3, "cost": 0.1}
SECONDARY_CREDIT = 0.6
POSITION_CREDIT = 0.5
CHECKLIST_MINUTES = 15.0
CHECKLIST_ROLE = {          # checklist need -> roles that satisfy it
    "rim_protector": {"Rim protector (blocks + 2PT contests)"},
    "engine": {"Primary creator", "Offensive hub (high usage)"},
    "creators": {"Primary creator", "Offensive hub (high usage)", "Secondary creator"},
    "shooters": {"Spot-up spacer", "Movement shooter", "Stretch big"},
    "perimeter_defenders": {"Point-of-attack defender (guards top options)",
                            "Perimeter contester (3PT contests)"},
}
TIER_COST = {"1 minimum / two-way": 1.0, "2 second-round picks": 0.8,
             "3 protected first / prospect": 0.4, "4 real asset": 0.0}


def position_needs(team_table: pd.DataFrame, roles: pd.DataFrame) -> dict[str, dict]:
    """Vacated minutes by size group ('perimeter' / 'big') from unavailable players."""
    out = {"perimeter": {"minutes": 0.0, "short": True, "players": []},
           "big": {"minutes": 0.0, "short": True, "players": []}}
    big = roles.drop_duplicates("player_id").set_index("player_id")["f_is_big"]
    for _, p in team_table[team_table["status"] != "available"].iterrows():
        if p["expected_mpg"] <= 0:
            continue
        g = "big" if big.get(p["nba_player_id"]) == 1 else "perimeter"
        out[g]["minutes"] += p["expected_mpg"]
        out[g]["short"] &= p["status"] == "out_short"
        out[g]["players"].append(p["player_name"])
    return out


def need_fit(player: pd.Series, needs_now: pd.DataFrame, pos: dict) -> tuple[float, float, list]:
    """(fit for current needs, fit for lasting needs, reasons)."""
    fit = lasting = 0.0
    why = []
    roles = {"off1": player.get("off_primary", ""), "off2": player.get("off_secondary", ""),
             "def1": player.get("def_primary", "")}
    matched_role = False
    for _, n in needs_now.iterrows():
        if n["kind"] == "vacated minutes":
            credit = (1.0 if n["need"] in (roles["off1"], roles["def1"]) else
                      SECONDARY_CREDIT if n["need"] == roles["off2"] else 0.0)
            mins = n["minutes"]
        else:
            ok = CHECKLIST_ROLE.get(n["need"], set())
            credit = 1.0 if ok & {roles["off1"], roles["def1"]} else (
                SECONDARY_CREDIT if roles["off2"] in ok else 0.0)
            mins = CHECKLIST_MINUTES
        if credit:
            matched_role = True
            fit += credit * mins
            if not n["short_term_only"]:
                lasting += credit * mins
            tag = " (until return)" if n["short_term_only"] else ""
            why.append(f"{n['need']}{tag}")
    g = "big" if player.get("is_big") == 1 else (
        "perimeter" if player.get("is_big") == 0 else None)
    if g and pos[g]["minutes"] > 0:
        add = POSITION_CREDIT * pos[g]["minutes"]
        fit += add
        if not pos[g]["short"]:
            lasting += add
        if not matched_role:
            why.append(f"{g} minutes ({', '.join(pos[g]['players'])})")
    return fit, lasting, why


def rank(availability, roles, needs, team_table, league_last) -> pd.DataFrame:
    a = availability[availability["realistic"]].copy()
    r = roles.drop_duplicates("player_id").set_index("player_id")
    for c in ("off_primary", "off_secondary", "def_primary"):
        a[c] = a["nba_player_id"].map(r[c]).fillna("")
    a["is_big"] = a["nba_player_id"].map(r["f_is_big"])
    now = needs[needs["horizon"] == "now"]
    pos = position_needs(team_table, roles)
    fits = [need_fit(p, now, pos) for _, p in a.iterrows()]
    a["need_fit"] = [f for f, _, _ in fits]
    a["lasting_need_fit"] = [l for _, l, _ in fits]
    a["fills"] = ["; ".join(w) for _, _, w in fits]

    pool = league_last[league_last["minutes"] >= 500]["pie"].dropna().sort_values().to_numpy()
    a["quality_pct"] = a["pie_last"].map(
        lambda v: np.nan if pd.isna(v) else float(np.searchsorted(pool, v, side="right")
                                                   / len(pool)))
    tax = a["tax_change"].clip(lower=0)
    tax_score = 1 - (tax / tax.max()) if tax.max() > 0 else 1.0
    a["cost_score"] = 0.5 * a["price_tier"].map(TIER_COST).fillna(0) + 0.5 * tax_score
    top = a["need_fit"].max() or 1.0
    top_l = a["lasting_need_fit"].max() or 1.0
    need = 0.5 * a["need_fit"] / top + 0.5 * a["lasting_need_fit"] / top_l
    a["score"] = (WEIGHTS["need"] * need
                  + WEIGHTS["quality"] * a["quality_pct"].fillna(0.25)   # unknown = low-ish
                  + WEIGHTS["cost"] * a["cost_score"])
    a["role"] = a["off_primary"].where(a["off_secondary"].isin(NOT_A_ROLE | {""}),
                                       a["off_primary"] + " / " + a["off_secondary"])
    cols = ["player_name", "team_slug", "team_record", "age", "position", "role",
            "def_primary", "cap_hit", "price_tier", "route", "send_out", "tax_change",
            "need_fit", "lasting_need_fit", "fills", "quality_pct", "pie_last", "mpg_now",
            "mpg_last", "cost_score", "score", "tier_reasons", "roster_note"]
    return a.sort_values("score", ascending=False)[cols].reset_index(drop=True)


def _tax(x) -> str:
    if pd.isna(x):
        return "tax ?"
    return f"tax +${x / 1e6:.1f}M" if x >= 0 else f"saves ${-x / 1e6:.1f}M in tax"


def output_path(prefix: str, season: str) -> Path:
    return PROCESSED_DIR / f"targets_{prefix}_{season}.csv"


def main(argv: list[str] | None = None) -> None:
    from src.needs import apply_availability, team_table
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--team", default="oklahoma-city-thunder")
    ap.add_argument("--prefix", default="okc")
    ap.add_argument("--season", default="2026-27")
    ap.add_argument("--last-season", default="2025-26")
    ap.add_argument("--top", type=int, default=15)
    args = ap.parse_args(argv)
    rd = lambda n: pd.read_csv(PROCESSED_DIR / n)  # noqa: E731
    salaries, roles = rd(f"salaries_{args.season}.csv"), rd(f"roles_{args.season}.csv")
    current, last = rd(f"players_{args.season}_to_date.csv"), rd(
        f"league_players_{args.last_season}.csv")
    avail_path = PROJECT_ROOT / "data" / "manual" / f"{args.prefix}_availability.csv"
    t = apply_availability(team_table(args.team, salaries, roles, current, last, args.season),
                           pd.read_csv(avail_path) if avail_path.exists() else None)
    out = rank(rd(f"availability_{args.prefix}_{args.season}.csv"), roles,
               rd(f"needs_{args.prefix}_{args.season}.csv"), t, last)
    out.to_csv(output_path(args.prefix, args.season), index=False)
    for i, r in out.head(args.top).iterrows():
        q = "rookie/unknown" if pd.isna(r["quality_pct"]) else f"{r['quality_pct']:.0%} PIE pct"
        via = r["route"] + (f" (send {r['send_out']})" if isinstance(r["send_out"], str)
                            and r["send_out"] else "")
        print(f"{i + 1:>2}. {r['player_name']} ({r['team_slug']}, ${r['cap_hit'] / 1e6:.1f}M) "
              f"{r['role']} | {r['def_primary']}\n    fills: {r['fills']} | {q} | "
              f"{r['price_tier']} | {via} | {_tax(r['tax_change'])}")
    print(f"\nWrote {output_path(args.prefix, args.season).relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
