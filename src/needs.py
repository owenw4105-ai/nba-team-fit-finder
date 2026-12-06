"""What a team (OKC first) is missing, in two horizons (build step 4). Rules, not a model.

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
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.data_ingestion import PROCESSED_DIR, PROJECT_ROOT

MANUAL_DIR = PROJECT_ROOT / "data" / "manual"
ROTATION_SIZE = 9
MAX_MINUTES = 34.0          # cap one player's expected minutes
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
    """Minutes per game in his role on this team: this season's if he has played enough
    games here, else last season's (injured players), else whatever this season shows."""
    now_ok = team_players["games_now"].fillna(0) >= MIN_GAMES_NOW
    last_ok = team_players["games_last"].fillna(0) >= MIN_GAMES_LAST
    mpg = team_players["mpg_now"].where(now_ok)
    mpg = mpg.fillna(team_players["mpg_last"].where(last_ok))
    return mpg.fillna(team_players["mpg_now"]).fillna(0).clip(upper=MAX_MINUTES)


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


def output_path(prefix: str, season: str) -> Path:
    return PROCESSED_DIR / f"needs_{prefix}_{season}.csv"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--team", default="oklahoma-city-thunder")
    ap.add_argument("--prefix", default="okc")
    ap.add_argument("--season", default="2026-27")
    ap.add_argument("--last-season", default="2025-26")
    args = ap.parse_args(argv)
    rd = lambda n: pd.read_csv(PROCESSED_DIR / n)  # noqa: E731
    ap_path = MANUAL_DIR / f"{args.prefix}_availability.csv"
    avail = pd.read_csv(ap_path) if ap_path.exists() else None
    needs, t = build(args.team, args.season, rd(f"salaries_{args.season}.csv"),
                     rd(f"roles_{args.season}.csv"),
                     rd(f"players_{args.season}_to_date.csv"),
                     rd(f"league_players_{args.last_season}.csv"), avail)
    needs.to_csv(output_path(args.prefix, args.season), index=False)
    for h in ("now", "full_health"):
        rot = rotation(t, h)
        print(f"\n{h.replace('_', ' ').upper()} - top {ROTATION_SIZE}: "
              + ", ".join(f"{n} ({m:.0f})" for n, m in zip(rot["player_name"],
                                                            rot["expected_mpg"])))
        if not (needs["horizon"] == h).any():
            print("  - no gaps")
        for _, r in needs[needs["horizon"] == h].iterrows():
            tag = " [until return]" if r["short_term_only"] else ""
            print(f"  - {r['need']}{tag}: {r['reason']}")
    print(f"\nWrote {output_path(args.prefix, args.season).relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
