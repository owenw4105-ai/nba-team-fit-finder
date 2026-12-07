"""Rank realistic targets for a team (OKC first): build step 5.

Order of the questions, as agreed with Owen: **budget, then need, then fit/quality**.

1. **Budget / availability** (step 2): only players marked ``realistic`` in
   ``availability_<team>_<season>.csv`` are ranked. They are tradable now, have a legal
   route under the second apron, are priced at most a protected first, and aren't
   untouchable or unlikely (step c6).
2. **Need** (step 4): how much of the team's *current* needs the player's roles cover.
   * A role match is worth the need's vacated minutes (primary offensive role or defensive
     profile = full credit, secondary offensive role = 60%).
   * A checklist gap (e.g. no rim protector in the top 9) counts as 15 minutes.
   * **Position fallback:** vacated perimeter or big minutes are also a need. A player of
     the right size gets 50% credit even without a matching role. That is how a "body for
     the wing minutes" like Clifford still registers.
   * Needs that end when an injured player returns are tagged "until return". The
     ``lasting_need_fit`` column counts only needs that don't end soon.
3. **Quality** (2026-12-06, step c5): 70% **role skill** + 30% general impact (last
   season's PIE percentile among players with 500+ minutes).
   * Role skill comes from ``skills_<season>.csv`` (``src.skills``): the player's
     percentile among players with the same role. It uses the roles that fill the team's
     needs (averaged if several), so a defender filling a defensive hole is rated on his
     defense, not on a skill the team doesn't need.
   * A player who only fills by position (no role match) gets the average of his
     offensive and defensive skill.
   * With no skill score, quality is the PIE percentile alone; with neither (rookies), it
     is unknown and counted as low-ish (0.25), as before.

``score`` = 60% need fit + 30% quality percentile + 10% cost and availability (one third
each: cheaper price tier, smaller tax bill, and how often similar players were traded at
the 2025-26 deadline, scaled to the most likely candidate). Need fit is half "now" and half "lasting" (each scaled 0-1 within the
list), so players who help now *and* after the injured players return rank highest. The weights are a hand-set starting
point to review, not fitted. Every component is in the output, so the ranking can be read
and re-sorted.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.availability import (TIER_ASSET, TIER_FIRST, TIER_MINIMUM, TIER_SECONDS,
                              TIER_SEVERAL)
from src.data_ingestion import PROCESSED_DIR, PROJECT_ROOT
from src.needs import NOT_A_ROLE

WEIGHTS = {"need": 0.6, "quality": 0.3, "cost": 0.1}
QUALITY_MIX = {"skill": 0.7, "pie": 0.3}
KEEP_FACTOR = 0.5           # price score multiplier per prefer-to-keep player in the package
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
PACKAGE_COLUMNS = ["sweetener", "send_picks", "picks_note", "deal_shape", "n_precedents",
                   "precedents", "plausibility"]     # from src.comparables (step g1)
TIER_COST = {TIER_MINIMUM: 1.0, TIER_SECONDS: 0.85, TIER_SEVERAL: 0.65, TIER_FIRST: 0.35,
             TIER_ASSET: 0.0}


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


def matched_slots(player: pd.Series, needs_now: pd.DataFrame) -> list[str]:
    """Which of the player's role slots ('off1', 'off2', 'def1') fill a current need."""
    labels = {"off1": player.get("off_primary", ""), "off2": player.get("off_secondary", ""),
              "def1": player.get("def_primary", "")}
    wanted: set = set()
    for _, n in needs_now.iterrows():
        if n["kind"] == "vacated minutes":
            wanted.add(n["need"])
        else:
            wanted |= CHECKLIST_ROLE.get(n["need"], set())
    return [slot for slot, lab in labels.items() if lab and lab in wanted]


SLOT_SKILL = {"off1": "off_primary", "off2": "off_secondary", "def1": "def_primary"}


def role_skill(skill_row, slots: list[str]) -> tuple[float, str]:
    """(skill percentile, 'Role NN%, ...') averaged over the matched slots (he is rated on
    every need he fills), else the average of the primary offensive and defensive skills.
    (nan, '') when there's no skill score."""
    if skill_row is None:
        return np.nan, ""
    best = [(skill_row.get(f"{SLOT_SKILL[s]}_skill"), skill_row.get(SLOT_SKILL[s]))
            for s in slots]
    best = [(v, lab) for v, lab in best if pd.notna(v)]
    if best:
        v = float(np.mean([x for x, _ in best]))
        return v, ", ".join(f"{_short(lab)} {x:.0%}" for x, lab in best)
    vals = [skill_row.get(c) for c in ("off_primary_skill", "def_primary_skill")]
    vals = [v for v in vals if pd.notna(v)]
    if not vals:
        return np.nan, ""
    v = float(np.mean(vals))
    return v, f"overall {v:.0%}"


def _short(label) -> str:
    """'Point-of-attack defender (guards top options)' -> 'Point-of-attack defender'."""
    return str(label).split(" (")[0]


COST_MIX = {"price": 1 / 3, "tax": 1 / 3, "move": 1 / 3}
SCORE_COLUMNS = ["need_score", "skill_pct", "pie_pct", "price_score", "tax_score",
                 "move_score"]


def _share(d: dict) -> dict:
    """Scale weights to sum to 1 (all zero = equal weights)."""
    tot = sum(d.values())
    return {k: (v / tot if tot > 0 else 1 / len(d)) for k, v in d.items()}


def score_targets(a: pd.DataFrame, weights: dict | None = None,
                  quality_mix: dict | None = None,
                  cost_mix: dict | None = None) -> pd.DataFrame:
    """Combine the 0-1 components into quality, cost and the final score.

    Pure and cheap, so the app's sliders can re-rank without rebuilding anything. Weights
    are rescaled to sum to 1. Missing likelihood (older files) drops out of the cost mix.
    """
    w = _share(weights or WEIGHTS)
    qm = _share(quality_mix or QUALITY_MIX)
    cm = dict(cost_mix or COST_MIX)
    if a["move_score"].isna().all():
        cm["move"] = 0.0
    cm = _share(cm)
    a = a.copy()
    a["quality_pct"] = np.where(
        a["skill_pct"].notna() & a["pie_pct"].notna(),
        qm["skill"] * a["skill_pct"] + qm["pie"] * a["pie_pct"],
        a["skill_pct"].fillna(a["pie_pct"]))
    a["cost_score"] = (cm["price"] * a["price_score"] + cm["tax"] * a["tax_score"]
                       + cm["move"] * a["move_score"].fillna(0))
    a["score"] = (w["need"] * a["need_score"]
                  + w["quality"] * a["quality_pct"].fillna(0.25)   # unknown = low-ish
                  + w["cost"] * a["cost_score"])
    return a


def rank(availability, roles, needs, team_table, league_last,
         skills: pd.DataFrame | None = None) -> pd.DataFrame:
    a = availability[availability["realistic"]].copy()
    for c in ("uses_keep", "available_from", "other_packages", "now_option", "injury"):
        if c not in a:
            a[c] = ""
    if "n_packages" not in a:
        a["n_packages"] = float("nan")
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
    a["pie_pct"] = a["pie_last"].map(
        lambda v: np.nan if pd.isna(v) else float(np.searchsorted(pool, v, side="right")
                                                   / len(pool)))
    sk = (skills.drop_duplicates("player_id").set_index("player_id")
          if skills is not None and len(skills) else None)
    rs = [role_skill(sk.loc[pid] if sk is not None and pid in sk.index else None,
                     matched_slots(p, now))
          for pid, (_, p) in zip(a["nba_player_id"], a.iterrows())]
    a["skill_pct"] = [v for v, _ in rs]
    a["skill_text"] = [t for _, t in rs]
    tax = a["tax_change"].clip(lower=0)
    a["tax_score"] = 1 - (tax / tax.max()) if tax.max() > 0 else 1.0
    a["price_score"] = a["price_tier"].map(TIER_COST).fillna(0)
    # step c8: a package that needs a prefer-to-keep player costs more (halved per player)
    keep_n = a.get("uses_keep", pd.Series("", index=a.index)).fillna("").map(
        lambda s: len([x for x in str(s).split(" + ") if x]))
    a["keep_players"] = keep_n
    a["price_score"] = a["price_score"] * KEEP_FACTOR ** keep_n
    if "move_likelihood" in a and a["move_likelihood"].notna().any():
        lk = a["move_likelihood"]
        a["move_score"] = (lk / lk.max()).fillna(0)
    else:                                       # older availability file: no likelihood
        a["move_likelihood"] = a.get("move_likelihood", float("nan"))
        a["move_score"] = float("nan")
    top = a["need_fit"].max() or 1.0
    top_l = a["lasting_need_fit"].max() or 1.0
    a["need_score"] = 0.5 * a["need_fit"] / top + 0.5 * a["lasting_need_fit"] / top_l
    a = score_targets(a)
    a["role"] = a["off_primary"].where(a["off_secondary"].isin(NOT_A_ROLE | {""}),
                                       a["off_primary"] + " / " + a["off_secondary"])
    cols = ["player_name", "nba_player_id", "team_slug", "team_record", "age", "position", "role",
            "def_primary", "cap_hit", "price_tier", "move_likelihood", "route", "send_out",
            "uses_keep", "available_from", "n_packages", "other_packages", "now_option",
            "injury",
            "tax_change",
            "need_fit", "lasting_need_fit", "fills", "quality_pct", "skill_pct", "skill_text",
            "pie_pct", "pie_last", "mpg_now", "mpg_last", "need_score", "price_score",
            "tax_score", "move_score", "cost_score", "score", "tier_reasons", "roster_note"]
    cols += [c for c in PACKAGE_COLUMNS if c in a]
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
    skills_path = PROCESSED_DIR / f"skills_{args.season}.csv"
    skills = pd.read_csv(skills_path) if skills_path.exists() else None
    if skills is None:
        print("NOTE: no skills file; quality is PIE only (run python -m src.skills)")
    out = rank(rd(f"availability_{args.prefix}_{args.season}.csv"), roles,
               rd(f"needs_{args.prefix}_{args.season}.csv"), t, last, skills)
    out.to_csv(output_path(args.prefix, args.season), index=False)
    for i, r in out.head(args.top).iterrows():
        q = ("rookie/unknown" if pd.isna(r["quality_pct"]) else
             f"quality {r['quality_pct']:.0%} ({r['skill_text'] or 'no skill score'}"
             + ("" if pd.isna(r["pie_pct"]) else f", PIE {r['pie_pct']:.0%}") + ")")
        via = r["route"] + (f" (send {r['send_out']})" if isinstance(r["send_out"], str)
                            and r["send_out"] else "")
        if isinstance(r["uses_keep"], str) and r["uses_keep"]:
            via += f" [needs prefer-to-keep: {r['uses_keep']}]"
        print(f"{i + 1:>2}. {r['player_name']} ({r['team_slug']}, ${r['cap_hit'] / 1e6:.1f}M) "
              f"{r['role']} | {r['def_primary']}\n    fills: {r['fills']} | {q} | "
              f"{r['price_tier']} | {via} | {_tax(r['tax_change'])}")
    print(f"\nWrote {output_path(args.prefix, args.season).relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
