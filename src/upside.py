"""Upside bets: young, cheap, team-controlled players a team could get (build step 6b).

A separate list from the "help now" ranking (``src/targets.py``), by Owen's choice
(2026-12-06): established players are judged on role fit and production; upside bets on
youth, pedigree, cheap control and signs of talent, which is how a move like OKC's
Nique Clifford trade (former #24 pick, team options through 2028-29, buried on a seller)
gets surfaced.

Pool: players the availability step marks ``realistic`` (budget-legal route, tradable now,
priced at most a protected first), aged ``MAX_AGE`` or younger. Left out: this season's
rookies (just drafted, no NBA sample) and top-10 picks from the last two drafts (their price
is far above the availability step's tiers). Both counts are printed.

Components, each 0-1, every one written out in the output:

* **youth**: age 22 or younger -> 1.0, down to 0.0 at 26 (linear).
* **pedigree**: draft position. #1 -> 1.0 down to ~0.3 at #30, second round 0.15,
  undrafted 0. Teams paid real value for these players once.
* **control**: cheap seasons left after this one (salary or team option), 3+ = 1.0.
* **talent signs**: last season's PIE as a percentile among players aged 25 or younger
  with 300+ minutes. Unknown (rookies, no minutes) = 0.3, not zero.
**Who is in the pool at all (a filter, not a score)**, per Owen (2026-12-06): players *not
getting minutes on bad teams*. The team must be a seller (win % at or below .400) and the
player must be out of its rotation (under 15 mpg, minutes down 35%+ vs last season, or no
minutes). A contender keeps its young players even if they sit (Carter Bryant on the
Spurs), and a rebuilding team won't sell a young player it's already playing (Derik Queen
on the Pelicans).

``upside_score`` = 30% youth + 30% pedigree + 20% control + 20% talent,
plus a small tiebreak (+0.05) when his size matches the team's biggest vacated minutes.
Hand-set weights, a starting point to review.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_ingestion import PROCESSED_DIR, PROJECT_ROOT

MAX_AGE = 25
CURRENT_DRAFT_YEAR = 2026      # this season's rookies: left out (teams rarely move them
                               # weeks after drafting them, and there's no NBA sample)
LOTTERY_TOP = 10               # top-10 picks from the last two drafts cost far more than
                               # a protected first: left out as unrealistic
WEIGHTS = {"youth": 0.30, "pedigree": 0.30, "control": 0.20, "talent": 0.20}
POSITION_TIEBREAK = 0.05
UNKNOWN_TALENT = 0.3
FRINGE_MPG = 15.0
MINUTES_DROP = 0.35


def youth(age) -> float:
    return float(np.clip((26 - age) / 4.0, 0, 1)) if pd.notna(age) else 0.0


def pedigree(draft_round, draft_number) -> float:
    if pd.isna(draft_round):
        return 0.0
    if draft_round == 2:
        return 0.15
    n = draft_number if pd.notna(draft_number) else 30
    return float(np.clip(1.0 - 0.7 * (n - 1) / 29.0, 0.3, 1.0))


def control(future_years) -> float:
    return float(min((future_years or 0) / 3.0, 1.0))


def out_of_rotation(mpg_now, mpg_last, games_now) -> tuple[bool, str]:
    """Not getting minutes: under 15 mpg, minutes down 35%+, or no NBA minutes this season."""
    if pd.isna(games_now) or games_now == 0 or pd.isna(mpg_now):
        return True, "no minutes this season"
    if pd.notna(mpg_last) and mpg_last > 0 and (mpg_last - mpg_now) / mpg_last >= MINUTES_DROP:
        return True, f"minutes down ({mpg_last:.0f} -> {mpg_now:.0f} mpg)"
    if mpg_now < FRINGE_MPG:
        return True, f"out of the rotation ({mpg_now:.0f} mpg)"
    return False, f"playing {mpg_now:.0f} mpg"


def talent_pool(league_last: pd.DataFrame) -> np.ndarray:
    young = league_last[(league_last["age"] <= MAX_AGE) & (league_last["minutes"] >= 300)]
    return young["pie"].dropna().sort_values().to_numpy()


def talent(pie, pool: np.ndarray) -> float:
    if pd.isna(pie) or not len(pool):
        return UNKNOWN_TALENT
    return float(np.searchsorted(pool, pie, side="right") / len(pool))


def rank(availability: pd.DataFrame, draft: pd.DataFrame, league_last: pd.DataFrame,
         roles: pd.DataFrame | None = None, big_need_minutes: float = 0.0,
         perimeter_need_minutes: float = 0.0) -> pd.DataFrame:
    a = availability[availability["realistic"] & (availability["age"] <= MAX_AGE)].copy()
    d = draft.drop_duplicates("player_id").set_index("player_id")
    a["draft_year"] = a["nba_player_id"].map(d["draft_year"])
    a["draft_round"] = a["nba_player_id"].map(d["draft_round"])
    a["draft_number"] = a["nba_player_id"].map(d["draft_number"])
    rookie = a["draft_year"] == CURRENT_DRAFT_YEAR
    recent_lottery = ((a["draft_year"] >= CURRENT_DRAFT_YEAR - 1)
                      & (a["draft_number"] <= LOTTERY_TOP))
    a.attrs["left_out"] = {"current_rookies": int(rookie.sum()),
                           "recent_top10_picks": int((recent_lottery & ~rookie).sum())}
    a = a[~rookie & ~recent_lottery].copy()
    pool = talent_pool(league_last)
    a["youth"] = a["age"].map(youth)
    a["pedigree"] = [pedigree(r, n) for r, n in zip(a["draft_round"], a["draft_number"])]
    a["control"] = a["future_years_with_salary"].map(control)
    a["talent"] = a["pie_last"].map(lambda v: talent(v, pool))
    rot = [out_of_rotation(r["mpg_now"], r["mpg_last"], r["games_now"])
           for _, r in a.iterrows()]
    a["out_of_rotation"] = [o for o, _ in rot]
    a["minutes_note"] = [w for _, w in rot]
    keep = (a["posture"] == "seller") & a["out_of_rotation"]
    a.attrs["left_out"]["not_seller_or_playing"] = int((~keep).sum())
    a = a[keep].copy()
    a["upside_score"] = sum(WEIGHTS[k] * a[k] for k in WEIGHTS)

    big = None
    if roles is not None:
        big = a["nba_player_id"].map(roles.drop_duplicates("player_id")
                                     .set_index("player_id")["f_is_big"])
    if big is not None and (big_need_minutes or perimeter_need_minutes):
        want_big = big_need_minutes > perimeter_need_minutes
        a["upside_score"] += POSITION_TIEBREAK * (big == (1 if want_big else 0)).astype(float)

    def reasons(r):
        out = [f"age {int(r['age'])}"]
        if pd.notna(r["draft_number"]):
            out.append(f"#{int(r['draft_number'])} pick ({int(r['draft_year'])})")
        else:
            out.append("undrafted")
        out.append(f"{int(r['future_years_with_salary'])} cheap year(s) after this one")
        out.append("no NBA sample yet" if pd.isna(r["pie_last"])
                   else f"PIE {r['pie_last']:.1f} last season ({r['talent']:.0%} of young players)")
        return "; ".join(out + [r["minutes_note"], f"team is {r['team_record']}"])
    a["why"] = [reasons(r) for _, r in a.iterrows()]
    cols = ["player_name", "team_slug", "team_record", "age", "position", "cap_hit",
            "draft_year", "draft_number", "future_years_with_salary", "next_season_status",
            "mpg_now", "mpg_last", "pie_last", "youth", "pedigree", "control", "talent",
            "upside_score", "price_tier", "route", "send_out", "tax_change",
            "why"]
    # step g2: headshot id and the package pieces for cards, when the earlier steps made them
    cols += [c for c in ("nba_player_id", "uses_keep", "sweetener", "send_picks", "picks_note",
                         "deal_shape", "precedents", "plausibility", "injury") if c in a]
    out = a.sort_values("upside_score", ascending=False)[cols].reset_index(drop=True)
    out.attrs["left_out"] = a.attrs.get("left_out", {})
    return out


def output_path(prefix: str, season: str) -> Path:
    return PROCESSED_DIR / f"upside_{prefix}_{season}.csv"


def vacated_minutes(team: str, season: str, last: str) -> tuple[float, float]:
    """(big, perimeter) minutes of the team's players out right now (ESPN), for the size
    tiebreak. h7b: from the team table, since the needs file no longer lists them."""
    from src.league_targets import vacated_split
    from src.needs import alias_map, injury_availability, team_table, apply_availability
    rd = lambda n: pd.read_csv(PROCESSED_DIR / n)  # noqa: E731
    inj = PROCESSED_DIR / f"injuries_{season}.csv"
    roles = rd(f"roles_{season}.csv")
    t = team_table(team, rd(f"salaries_{season}.csv"), roles,
                   rd(f"players_{season}_to_date.csv"), rd(f"league_players_{last}.csv"),
                   season)
    avail = (injury_availability(pd.read_csv(inj), team, t, alias_map())
             if inj.exists() else None)
    return vacated_split(apply_availability(t, avail), roles)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--prefix", default="okc")
    ap.add_argument("--team", default="oklahoma-city-thunder")
    ap.add_argument("--season", default="2026-27")
    ap.add_argument("--last-season", default="2025-26")
    ap.add_argument("--top", type=int, default=15)
    args = ap.parse_args(argv)
    rd = lambda n: pd.read_csv(PROCESSED_DIR / n)  # noqa: E731
    big_min, per_min = vacated_minutes(args.team, args.season, args.last_season)
    out = rank(rd(f"availability_{args.prefix}_{args.season}.csv"),
               rd(f"player_index_{args.season}.csv"),
               rd(f"league_players_{args.last_season}.csv"),
               rd(f"roles_{args.season}.csv"), big_min, per_min)
    out.to_csv(output_path(args.prefix, args.season), index=False)
    lo = out.attrs.get("left_out", {})
    print(f"Ranked {len(out)} young players out of the rotation on sellers (left out: "
          f"{lo.get('current_rookies', 0)} current rookies, "
          f"{lo.get('recent_top10_picks', 0)} recent top-10 picks, "
          f"{lo.get('not_seller_or_playing', 0)} playing or not on a seller)")
    for i, r in out.head(args.top).iterrows():
        print(f"{i + 1:>2}. {r['player_name']} ({r['team_slug']} {r['team_record']}, "
              f"${r['cap_hit'] / 1e6:.1f}M, {r['price_tier']}): {r['why']}")
    print(f"\nWrote {output_path(args.prefix, args.season).relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
