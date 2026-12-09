"""Rank realistic targets for a team (OKC first): build step 5.

Order of the questions, as agreed with Owen: **budget, then need, then fit/quality**.

1. **Budget / availability** (step 2): only players marked ``realistic`` in
   ``availability_<team>_<season>.csv`` are ranked. They are tradable now, have a legal
   route under the second apron, are priced at most a protected first, and aren't
   untouchable or unlikely (step c6).
2. **Need** (h7b, 2026-12-07): **how much of the team's coverage gap he closes**. For each
   role family where the team has a *need* (``src.coverage``: bottom 25% of the league and
   below the adequacy level), the gain is his likely minutes (his minutes per game now,
   else last season, kept between 12 and 30) x his credit in that family (0-1 from his
   role score), capped at the gap. His biggest gain counts fully and gains in other
   families half (``EXTRA_FAMILY_SHARE``: one player's minutes can't fill three holes at
   once). A player who also
   connects well (connecting score 65+) gets a small bonus where creation is a need.
   * "Weaker than most" families (25th-40th percentile) are a light tiebreak, never
     demand (``need_scores``), and only for a team with no needs at all: up to 0.25 of
     need score, so quality and cost still decide. Listed in ``also_helps``.
   * Needs that are gone once injured players return are tagged "until return". The
     ``lasting_need_fit`` column counts only the needs that remain with everyone healthy.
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
from src.coverage import FAMILIES, FAMILY_LABEL, LABEL_FAMILY, credit, family_scores
from src.needs import NOT_A_ROLE

WEIGHTS = {"need": 0.6, "quality": 0.3, "cost": 0.1}
QUALITY_MIX = {"skill": 0.7, "pie": 0.3}
KEEP_FACTOR = 0.5           # price score multiplier per prefer-to-keep player in the package
MIN_PLAYER_MINUTES, MAX_PLAYER_MINUTES = 12.0, 30.0
CONNECT_BONUS = 3.0          # mpg-equivalent bonus for a 65+ connector where creation is a need
CONNECT_SCORE = 65.0
EXTRA_FAMILY_SHARE = 0.5     # his biggest gain counts fully, gains in other families half
# "Weaker than most" families (h7b review, option 1): a light tiebreak, never demand.
WEAKER_CAP = 12.0            # mpg counted per weaker family
WEAKER_NO_NEEDS = 0.25       # need_score share for a team with no needs at all
WEAKER_WITH_NEEDS = 0.0      # teams with needs: needs only (review round 3, 2026-12-07)
PACKAGE_COLUMNS = ["sweetener", "send_picks", "picks_note", "deal_shape", "n_precedents",
                   "precedents", "plausibility"]     # from src.comparables (step g1)
TIER_COST = {TIER_MINIMUM: 1.0, TIER_SECONDS: 0.85, TIER_SEVERAL: 0.65, TIER_FIRST: 0.35,
             TIER_ASSET: 0.0}


def player_minutes(mpg_now, mpg_last) -> float:
    """Minutes he'd likely play for the buyer: his minutes now (else last season), kept
    between 12 and 30."""
    base = mpg_now if pd.notna(mpg_now) and mpg_now > 0 else mpg_last
    base = MIN_PLAYER_MINUTES if pd.isna(base) else float(base)
    return float(np.clip(base, MIN_PLAYER_MINUTES, MAX_PLAYER_MINUTES))


def family_gaps(needs: pd.DataFrame, horizon: str, tier: str = "need") -> dict[str, float]:
    """family -> gap in minutes a night (needs) or 0 (moderate), for one horizon."""
    if not len(needs) or "family" not in needs:
        return {}
    g = needs[(needs["horizon"] == horizon) & (needs["tier"] == tier)]
    return {f: float(m) if pd.notna(m) else 0.0 for f, m in zip(g["family"], g["minutes"])}


def coverage_gain(fs_row, minutes: float, gaps: dict[str, float]) -> dict[str, float]:
    """family -> minutes of the gap he closes (only families with a gap)."""
    out = {}
    for fam, gap in gaps.items():
        sc = None if fs_row is None else fs_row.get(fam)
        c = float(credit(sc)) if sc is not None and pd.notna(sc) else 0.0
        g = min(gap, minutes * c)
        if g > 0:
            out[fam] = g
    if fs_row is not None and "creation" in gaps and pd.notna(fs_row.get("connecting")) \
            and fs_row["connecting"] >= CONNECT_SCORE:
        out["connecting"] = CONNECT_BONUS
    return out


def weaker_fit(fs_row, minutes: float, needs: pd.DataFrame) -> float:
    """Gain over the team's 'weaker than most' families right now, WEAKER_CAP each."""
    gaps = {f: WEAKER_CAP for f in family_gaps(needs, "now", "moderate")}
    g = coverage_gain(fs_row, minutes, gaps)
    g.pop("connecting", None)
    return combine(g)


def coverage_fit(fs_row, minutes: float, needs: pd.DataFrame) -> tuple[float, float, list, list]:
    """(fit now, fit lasting, 'fills' parts, 'also helps' parts)."""
    now = coverage_gain(fs_row, minutes, family_gaps(needs, "now"))
    later = coverage_gain(fs_row, minutes, family_gaps(needs, "full_health"))
    fills = []
    for fam, g in sorted(now.items(), key=lambda x: -x[1]):
        if fam == "connecting":
            fills.append("connects (bonus)")
            continue
        tag = "" if fam in later else " (until return)"
        fills.append(f"{FAMILY_LABEL[fam]} +{g:.0f} mpg{tag}")
    for fam, g in sorted(later.items(), key=lambda x: -x[1]):
        if fam not in now and fam != "connecting":
            fills.append(f"{FAMILY_LABEL[fam]} +{g:.0f} mpg (when healthy)")
    also = []
    for fam in family_gaps(needs, "now", "moderate"):
        sc = None if fs_row is None else fs_row.get(fam)
        if sc is not None and pd.notna(sc) and credit(sc) >= 0.5:
            also.append(FAMILY_LABEL[fam])
    return combine(now), combine(later), fills, also


def need_scores(fit: pd.Series, lasting: pd.Series, weaker: pd.Series) -> pd.Series:
    """0-1. Needs: half now, half lasting, each against the best target. Weaker-than-most
    families add a little (WEAKER_WITH_NEEDS); for a team with no needs they are the only
    team-specific signal but stay small (WEAKER_NO_NEEDS), so quality and cost decide."""
    wk = (weaker / (WEAKER_CAP * (1 + EXTRA_FAMILY_SHARE))).clip(0, 1)
    if fit.max() > 0 or lasting.max() > 0:
        top, top_l = fit.max() or 1.0, lasting.max() or 1.0
        base = 0.5 * fit / top + 0.5 * lasting / top_l
        return (base + WEAKER_WITH_NEEDS * wk).clip(upper=1.0)
    return WEAKER_NO_NEEDS * wk


def combine(gains: dict[str, float]) -> float:
    """Biggest gain in full, the rest at EXTRA_FAMILY_SHARE: one player's minutes can't
    fully fill three holes at once (and it keeps multi-role bigs from topping every list)."""
    v = sorted(gains.values(), reverse=True)
    return (v[0] + EXTRA_FAMILY_SHARE * sum(v[1:])) if v else 0.0


def matched_slots(player: pd.Series, families: set[str]) -> list[str]:
    """Which of the player's role slots ('off1', 'off2', 'def1') belong to a family he
    fills (for rating his quality on the skill the team needs)."""
    labels = {"off1": player.get("off_primary", ""), "off2": player.get("off_secondary", ""),
              "def1": player.get("def_primary", "")}
    return [slot for slot, lab in labels.items() if LABEL_FAMILY.get(lab) in families]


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
         skills: pd.DataFrame | None = None,
         role_scores: pd.DataFrame | None = None) -> pd.DataFrame:
    """``needs``: the coverage-based needs for the buyer (``src.coverage.needs_rows``);
    ``team_table`` is no longer used (kept so older callers still work)."""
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
    fs = family_scores(role_scores) if role_scores is not None and len(role_scores) else None
    mins = [player_minutes(m, l) for m, l in zip(a.get("mpg_now", np.nan),
                                                  a.get("mpg_last", np.nan))]
    fits = [coverage_fit(fs.loc[pid] if fs is not None and pid in fs.index else None, m, needs)
            for pid, m in zip(a["nba_player_id"], mins)]
    a["likely_mpg"] = mins
    a["need_fit"] = [f for f, _, _, _ in fits]
    a["lasting_need_fit"] = [l for _, l, _, _ in fits]
    a["fills"] = ["; ".join(w) for _, _, w, _ in fits]
    a["also_helps"] = [", ".join(x) for _, _, _, x in fits]
    a["weaker_fit"] = [weaker_fit(fs.loc[pid] if fs is not None and pid in fs.index else None,
                                  m, needs) for pid, m in zip(a["nba_player_id"], mins)]
    filled = [{k for k, v in FAMILY_LABEL.items() if any(p.startswith(v) for p in w)}
              for _, _, w, _ in fits]

    pool = league_last[league_last["minutes"] >= 500]["pie"].dropna().sort_values().to_numpy()
    a["pie_pct"] = a["pie_last"].map(
        lambda v: np.nan if pd.isna(v) else float(np.searchsorted(pool, v, side="right")
                                                   / len(pool)))
    sk = (skills.drop_duplicates("player_id").set_index("player_id")
          if skills is not None and len(skills) else None)
    rs = [role_skill(sk.loc[pid] if sk is not None and pid in sk.index else None,
                     matched_slots(p, fam))
          for pid, (_, p), fam in zip(a["nba_player_id"], a.iterrows(), filled)]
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
    a["need_score"] = need_scores(a["need_fit"], a["lasting_need_fit"], a["weaker_fit"])
    a = score_targets(a)
    a["role"] = a["off_primary"].where(a["off_secondary"].isin(NOT_A_ROLE | {""}),
                                       a["off_primary"] + " / " + a["off_secondary"])
    cols = ["player_name", "nba_player_id", "team_slug", "team_record", "age", "position", "role",
            "def_primary", "cap_hit", "price_tier", "move_likelihood", "route", "send_out",
            "uses_keep", "available_from", "n_packages", "other_packages", "now_option",
            "injury",
            "tax_change",
            "need_fit", "lasting_need_fit", "fills", "also_helps", "likely_mpg", "quality_pct", "skill_pct", "skill_text",
            "pie_pct", "pie_last", "mpg_now", "mpg_last", "need_score", "price_score",
            "tax_score", "move_score", "cost_score", "score", "tier_reasons", "roster_note"]
    cols += [c for c in PACKAGE_COLUMNS if c in a]
    cols += [c for c in ("loses", "leaves_thin", "coverage_change", "waive", "waive_note",
                         "other_waive", "other_note", "minutes_change", "seller_change",
                         "seller_minutes", "returns", "expanded_note", "expand_fail")
             if c in a]                                                    # h7e, h7e2, h7h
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
    rs_path = PROCESSED_DIR / f"role_scores_{args.season}.csv"
    rs = pd.read_csv(rs_path) if rs_path.exists() else None
    if rs is None:
        print("NOTE: no role scores; need fit is 0 (run python -m src.role_scores)")
    out = rank(rd(f"availability_{args.prefix}_{args.season}.csv"), roles,
               rd(f"needs_{args.prefix}_{args.season}.csv"), t, last, skills, rs)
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
