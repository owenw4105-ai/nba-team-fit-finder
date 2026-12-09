"""h7c: would the Fit Finder have pointed at last season's deadline buyers? (2025-26)

Runs the h7b model **as frozen on 2026-12-07** on what was known the day before the
2025-26 trade deadline (Feb 4, 2026), then compares it with the 38 real acquisitions
(15+ mpg, kept; ``src.deadline_moves``). Offline; needs ``python -m src.backtest_ingestion``
once (4 approved NBA.com requests) for the date-limited tracking files.

Rules, fixed before the first run (Owen + ChatGPT review, 2026-12-07)
--------------------------------------------------------------------
Inputs, nothing after Feb 4, 2026:
* 2025-26 box and advanced stats through Feb 4 (``src.deadline_snapshot``; from its raw
  download when present, which has AST%, TOV%, rebounding, blocks and steals; otherwise
  the processed file, which only has usage).
* 2025-26 catch-and-shoot, drives, hustle and rim defense through Feb 4
  (``src.backtest_ingestion``).
* 2024-25 full season as the prior season (play types, tracking, rim defense, rates).
  2025-26 play types can't be cut at a date, so play-type shares come from 2024-25 only.
* Positions: NBA.com position groups (2025-26 / 2024-25 files), Spotrac as fallback.
* Rosters: each player's team on the morning of Feb 4 (``deadline_team``: before any
  trade in the deadline file), minutes per game through Feb 4 (capped at 34).
* Not used: matchup data (no date-limited version, and none for 2024-25), so
  **point-of-attack D is left out** of the test; perimeter D and mobile bigs lose their
  "pts allowed vs expected" piece. No injury list from then: **every team is assessed at
  full health**. No hand overrides (those are 2026 judgments).

Model: the h7b code unchanged (role scores, seven families minus POA, adequacy levels,
tiers, need fit). Tiers are re-ranked among the 30 teams of 2025-26.

Test 1, needs: for each acquisition, does the player fill (family score 65+) a family that
was a **need** for the buyer? Also reported: need or weaker. Baseline: shuffle which buyer
got which of the 38 players, 1,000 times (seed fixed); p = share of shuffles with as many
hits or more.

Test 2, targets: each buyer's eligible pool is every player with 10+ games and 10+ mpg
through Feb 4 on another team. Ranked by need fit (h7b gain over the buyer's need gaps),
ties by PIE; compared with a PIE-only ranking and with chance (a random player from the
pool). Reported: where the acquired player ranked (percentile, top 10, top 25).

Test 3, creation: misses in both directions, and an exploration (not part of the frozen
model) of whether counting transition plays as creation would change them.

What this can't show: 38 acquisitions is a small sample; a match is not proof the trade
was right, and a buyer without a flagged need counts as a miss even if it was right to buy.
"""
from __future__ import annotations

import argparse
import contextlib
from pathlib import Path

import numpy as np
import pandas as pd

from src import coverage as cv
from src import role_scores as rsm
from src import targets as tg
from src.data_ingestion import PROCESSED_DIR, PROJECT_ROOT, RAW_DIR, to_percent_points
from src.deadline_snapshot import AS_OF

SEASON, PRIOR = "2025-26", "2024-25"
OUT_DIR = PROCESSED_DIR / "backtest_2025-26"
EXCLUDED_FAMILIES = {"point_of_attack"}
POOL_MIN_GAMES, POOL_MIN_MPG = 10, 10.0
MAX_MPG = 34.0
STRONG = 65.0
N_SHUFFLES, SEED = 1000, 20260204


# --- inputs -------------------------------------------------------------------------------

def _rd(path: Path) -> pd.DataFrame | None:
    return pd.read_csv(path) if path.exists() else None


def feb4_rates() -> tuple[pd.DataFrame, str]:
    """Per-player rates through Feb 4 in the units of the league files (percent points,
    per-100 blocks / steals via counts), and where they came from."""
    base = RAW_DIR / SEASON / "deadline"
    folders = sorted(p for p in base.glob("*") if (p / "player_advanced.csv").exists()) \
        if base.exists() else []
    if folders:
        f = folders[-1]
        tot, adv = pd.read_csv(f / "player_totals.csv"), pd.read_csv(f / "player_advanced.csv")
        a = adv.set_index("PLAYER_ID")
        t = tot.drop_duplicates("PLAYER_ID").set_index("PLAYER_ID")
        out = pd.DataFrame({
            "player_id": t.index.astype("int64"), "player_name": t["PLAYER_NAME"].values,
            "minutes": t["MIN"].values, "blk": t["BLK"].values, "stl": t["STL"].values})
        for col, src in (("usg_pct", "USG_PCT"), ("ast_pct", "AST_PCT"),
                         ("tov_pct", "TM_TOV_PCT"), ("orb_pct", "OREB_PCT"),
                         ("drb_pct", "DREB_PCT")):
            if src in a:
                out[col] = to_percent_points(a[src]).reindex(t.index).values
        return out, f"raw download {f.relative_to(PROJECT_ROOT)}"
    p = pd.read_csv(PROCESSED_DIR / f"deadline_players_{SEASON}.csv")
    out = pd.DataFrame({"player_id": p["player_id"], "player_name": p["player_name"],
                        "minutes": p["minutes"], "usg_pct": to_percent_points(p["usg_pct"])})
    return out, "processed snapshot (usage only: no raw download found)"


def load_seasons() -> tuple[list[dict], str]:
    rates, src = feb4_rates()
    bt = lambda n: _rd(OUT_DIR / f"{n}.csv")  # noqa: E731
    cur = {"pt": None, "rates": rates, "cs": bt("tracking_catch_shoot"),
           "dr": bt("tracking_drives"), "hu": bt("tracking_hustle"),
           "rim": bt("skill_rim_defense"), "mu": None}
    missing = [k for k in ("cs", "dr", "hu", "rim") if cur[k] is None]
    if missing:
        raise SystemExit("Missing the Feb 4 tracking files: run "
                         "python -m src.backtest_ingestion first")
    prior = rsm.load_season(PRIOR, current=False)
    prior["mu"] = None
    return [cur, prior, {}], src


def role_scores_feb4() -> tuple[pd.DataFrame, str]:
    seasons, src = load_seasons()
    groups = rsm.position_groups([_rd(PROCESSED_DIR / f"league_players_{s}.csv")
                                  for s in (SEASON, PRIOR)],
                                 _rd(PROCESSED_DIR / f"salaries_{SEASON}.csv"))
    frames = [f for d in seasons for f in d.values() if f is not None]
    nm = pd.concat([f[["player_id", "player_name"]] for f in frames
                    if {"player_id", "player_name"} <= set(f.columns)], ignore_index=True)
    names = nm.drop_duplicates("player_id").set_index("player_id")["player_name"]
    names.index = names.index.astype("int64")
    return rsm.build(seasons, groups, names), src


def rosters() -> pd.DataFrame:
    """Team tables as ``src.coverage`` expects them, everyone healthy."""
    m = pd.read_csv(PROCESSED_DIR / f"deadline_moves_{SEASON}.csv")
    return pd.DataFrame({"team_slug": m["deadline_team"], "nba_player_id": m["player_id"],
                         "player_name": m["player_name"], "games": m["games"],
                         "mpg": m["mpg"], "pie": m["pie"],
                         "expected_mpg": m["mpg"].clip(upper=MAX_MPG),
                         "status": "available"})


def needs_feb4(tables: pd.DataFrame, rs: pd.DataFrame) -> pd.DataFrame:
    # h7k: the app moved to src.rotation's baseline; the backtest keeps the trim it was
    # run with, so its published result reruns exactly
    cov = cv.league_coverage(tables, rs, minutes_fn=cv.team_minutes_h7c)
    cov = cov[~cov["family"].isin(EXCLUDED_FAMILIES)]
    return cov[cov["horizon"] == "now"].reset_index(drop=True)


def acquisitions() -> pd.DataFrame:
    a = pd.read_csv(PROCESSED_DIR / f"deadline_acquisitions_{SEASON}.csv")
    a = a[a["real_acquisition"].astype(str).str.lower() == "true"].copy()
    ids = pd.read_csv(PROCESSED_DIR / f"deadline_moves_{SEASON}.csv")[
        ["player_id", "player_name"]].drop_duplicates("player_name")
    return a.merge(ids, on="player_name", how="left").rename(
        columns={"acquiring_team": "buyer"}).reset_index(drop=True)


# --- test 1: needs ------------------------------------------------------------------------

def strong_families(fs: pd.DataFrame, pid) -> set[str]:
    if pd.isna(pid) or int(pid) not in fs.index:
        return set()
    row = fs.loc[int(pid)]
    return {f for f in cv.FAMILIES if f not in EXCLUDED_FAMILIES
            and pd.notna(row.get(f)) and row[f] >= STRONG}


def team_families(cov: pd.DataFrame, tiers=("need",)) -> dict[str, set[str]]:
    c = cov[cov["tier"].isin(tiers)]
    return c.groupby("team_slug")["family"].apply(set).to_dict()


def hits(buyers: list, players: list[set], wanted: dict[str, set]) -> int:
    return sum(bool(p & wanted.get(b, set())) for b, p in zip(buyers, players))


def shuffle_test(buyers, players, wanted, n=N_SHUFFLES, seed=SEED) -> tuple[int, np.ndarray, float]:
    """(observed hits, hits in each shuffle, p-value): players reassigned among buyers."""
    obs = hits(buyers, players, wanted)
    rng = np.random.default_rng(seed)
    sims = np.array([hits(buyers, list(rng.permutation(np.array(players, dtype=object))),
                          wanted) for _ in range(n)])
    return obs, sims, float((1 + (sims >= obs).sum()) / (1 + n))


# --- test 2: targets ----------------------------------------------------------------------

def pool_for(tables: pd.DataFrame, buyer: str) -> pd.DataFrame:
    t = tables
    return t[(t["team_slug"] != buyer) & (t["games"] >= POOL_MIN_GAMES)
             & (t["mpg"] >= POOL_MIN_MPG)].drop_duplicates("nba_player_id")


def rank_pool(pool: pd.DataFrame, fs: pd.DataFrame, gaps: dict[str, float]) -> pd.DataFrame:
    fit = []
    for pid, mpg in zip(pool["nba_player_id"], pool["mpg"]):
        row = fs.loc[int(pid)] if int(pid) in fs.index else None
        g = tg.coverage_gain(row, tg.player_minutes(mpg, np.nan), gaps)
        g.pop("connecting", None)
        fit.append(tg.combine(g))
    p = pool.assign(fit=fit)
    order = p.sort_values(["fit", "pie"], ascending=False, kind="mergesort").index
    p.loc[order, "rank_need"] = np.arange(1, len(p) + 1)
    order = p.sort_values("pie", ascending=False, kind="mergesort").index
    p.loc[order, "rank_pie"] = np.arange(1, len(p) + 1)
    return p


def target_test(acq: pd.DataFrame, tables: pd.DataFrame, cov: pd.DataFrame,
                fs: pd.DataFrame) -> pd.DataFrame:
    gaps_by = {s: dict(zip(g["family"], g["gap_mpg"]))
               for s, g in cov[cov["tier"] == "need"].groupby("team_slug")}
    rows = []
    for _, a in acq.iterrows():
        pool = pool_for(tables, a["buyer"])
        if pd.isna(a["player_id"]) or int(a["player_id"]) not in set(pool["nba_player_id"]):
            rows.append({"buyer": a["buyer"], "player_name": a["player_name"],
                         "in_pool": False})
            continue
        r = rank_pool(pool, fs, gaps_by.get(a["buyer"], {}))
        me = r[r["nba_player_id"] == int(a["player_id"])].iloc[0]
        rows.append({"buyer": a["buyer"], "player_name": a["player_name"], "in_pool": True,
                     "pool": len(r), "buyer_has_need": bool(gaps_by.get(a["buyer"])),
                     "fit": me["fit"], "rank_need": int(me["rank_need"]),
                     "rank_pie": int(me["rank_pie"])})
    return pd.DataFrame(rows)


def summarize_ranks(t: pd.DataFrame) -> dict:
    t = t[t["in_pool"]]
    n = len(t)
    out = {"n": n, "out_of_pool": None}
    for k in ("need", "pie"):
        pct = t[f"rank_{k}"] / t["pool"]
        out[k] = {"median_pct": float(pct.median()), "top10": int((t[f"rank_{k}"] <= 10).sum()),
                  "top25": int((t[f"rank_{k}"] <= 25).sum())}
    out["chance"] = {"median_pct": 0.5, "top10": float((10 / t["pool"]).sum()),
                     "top25": float((25 / t["pool"]).sum())}
    rng = np.random.default_rng(SEED)
    sims = np.array([(rng.integers(1, t["pool"] + 1) <= 10).sum() for _ in range(N_SHUFFLES)])
    out["p_top10_vs_chance"] = float((1 + (sims >= out["need"]["top10"]).sum())
                                     / (1 + N_SHUFFLES))
    out["need_beats_pie"] = int((t["rank_need"] < t["rank_pie"]).sum())
    out["pie_beats_need"] = int((t["rank_pie"] < t["rank_need"]).sum())
    return out


# --- test 3: creation ---------------------------------------------------------------------

@contextlib.contextmanager
def creation_with_transition(weight: float = 0.10):
    """Exploration only: creation's "does" part with transition share added."""
    old = rsm.ROLES["creation"]
    does = {k: v * (1 - weight) for k, v in old[3].items()}
    does["transition_share"] = weight
    rsm.ROLES["creation"] = (old[0], old[1], old[2], does, old[4])
    try:
        yield
    finally:
        rsm.ROLES["creation"] = old


def creation_audit(acq, cov, fs) -> pd.DataFrame:
    """Buyers flagged for creation vs buyers that bought a creator (creation 65+)."""
    tiers = cov[cov["family"] == "creation"].set_index("team_slug")
    bought = {}
    for _, a in acq.iterrows():
        if "creation" in strong_families(fs, a["player_id"]):
            bought.setdefault(a["buyer"], []).append(a["player_name"])
    teams = sorted(set(tiers.index[tiers["tier"] == "need"]) | set(bought))
    return pd.DataFrame([{"team": t, "creation_tier": tiers.loc[t, "tier"],
                          "creation_rank": int(tiers.loc[t, "league_rank"]),
                          "coverage": tiers.loc[t, "coverage"],
                          "bought_creator": ", ".join(bought.get(t, [])),
                          "verdict": ("hit" if t in bought and tiers.loc[t, "tier"] == "need"
                                      else "flagged, didn't buy one" if t not in bought
                                      else "bought one, not flagged")} for t in teams])


# --- report -------------------------------------------------------------------------------

def run() -> dict:
    rs, rate_src = role_scores_feb4()
    fs = cv.family_scores(rs)
    tables = rosters()
    cov = needs_feb4(tables, rs)
    acq = acquisitions()
    players = [strong_families(fs, p) for p in acq["player_id"]]
    buyers = list(acq["buyer"])
    t1 = {}
    for name, tiers in (("need", ("need",)), ("need or weaker", ("need", "moderate"))):
        obs, sims, p = shuffle_test(buyers, players, team_families(cov, tiers))
        t1[name] = {"hits": obs, "shuffle_mean": float(sims.mean()),
                    "shuffle_p95": float(np.percentile(sims, 95)), "p": p}
    detail = acq[["trade_id", "buyer", "player_name", "mpg"]].copy()
    detail["fills"] = [", ".join(cv.FAMILY_LABEL[f] for f in sorted(p)) for p in players]
    needs_of = team_families(cov)
    detail["buyer_needs"] = [", ".join(cv.FAMILY_LABEL[f] for f in sorted(needs_of.get(b, ())))
                             for b in buyers]
    detail["need_hit"] = [bool(p & needs_of.get(b, set())) for b, p in zip(buyers, players)]
    tt = target_test(acq, tables, cov, fs)
    audit = creation_audit(acq, cov, fs)
    with creation_with_transition():
        rs_t, _ = role_scores_feb4()
    cov_t = needs_feb4(tables, rs_t)
    audit_t = creation_audit(acq, cov_t, cv.family_scores(rs_t))
    return {"rates_from": rate_src, "coverage": cov, "detail": detail, "test1": t1,
            "targets": tt, "ranks": summarize_ranks(tt), "creation": audit,
            "creation_transition": audit_t, "n_acq": len(acq),
            "counts": cv.tier_counts(cov.assign(horizon="now")).drop(
                index=list(EXCLUDED_FAMILIES), errors="ignore")}


def report(r: dict) -> str:
    L = [f"h7c backtest: the h7b model on {AS_OF} (day before the 2025-26 deadline)",
         f"2025-26 rates from: {r['rates_from']}",
         "Every team assessed at full health; point-of-attack D left out (no date-limited "
         "matchup data).", "", "Teams per tier (Feb 4):", r["counts"].to_string(), ""]
    L.append(f"TEST 1, needs ({r['n_acq']} acquisitions; player fills a family = score 65+)")
    for k, v in r["test1"].items():
        L.append(f"  buyer had it as a {k}: {v['hits']} of {r['n_acq']}  |  random shuffles: "
                 f"mean {v['shuffle_mean']:.1f}, 95th pct {v['shuffle_p95']:.0f}  |  "
                 f"p = {v['p']:.3f}")
    L += ["", "  Acquisition by acquisition:",
          r["detail"].to_string(index=False, max_colwidth=40), ""]
    s = r["ranks"]
    L.append(f"TEST 2, targets ({s['n']} acquired players in the buyer's eligible pool)")
    for k, lab in (("need", "need-fit ranking"), ("pie", "PIE only")):
        L.append(f"  {lab:<17} median percentile {s[k]['median_pct']:.0%}, top 10: "
                 f"{s[k]['top10']}, top 25: {s[k]['top25']}")
    L.append(f"  {'chance':<17} median percentile 50%, top 10: {s['chance']['top10']:.1f}, "
             f"top 25: {s['chance']['top25']:.1f}  (p for need-fit top 10 vs chance = "
             f"{s['p_top10_vs_chance']:.3f})")
    L.append(f"  need-fit ranked the player higher than PIE did: {s['need_beats_pie']}; "
             f"lower: {s['pie_beats_need']}")
    miss = r["targets"][~r["targets"]["in_pool"]]
    if len(miss):
        L.append("  not in the eligible pool (under 10 games or 10 mpg): "
                 + ", ".join(miss["player_name"]))
    L += ["", "TEST 3, creation (frozen model):", r["creation"].to_string(index=False), "",
          "  Exploration, NOT the frozen model: transition share added to creation (10%):",
          r["creation_transition"].to_string(index=False), "",
          "LIMITS: 38 acquisitions is a small sample. A match is not proof the trade was "
          "right; a buyer without a flagged need counts as a miss even if buying was right. "
          "Findings here can change the current model, but a changed model is not then "
          "validated by this same test."]
    return "\n".join(L)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.parse_args(argv)
    r = run()
    text = report(r)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "report.txt").write_text(text + "\n", encoding="utf-8")
    r["coverage"].to_csv(OUT_DIR / "coverage_feb4.csv", index=False)
    r["detail"].to_csv(OUT_DIR / "acquisitions_eval.csv", index=False)
    r["targets"].to_csv(OUT_DIR / "target_ranks.csv", index=False)
    print(text)
    print(f"\nWrote {(OUT_DIR / 'report.txt').relative_to(PROJECT_ROOT)} and three CSVs")


if __name__ == "__main__":
    main()
