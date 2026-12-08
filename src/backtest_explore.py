"""h7c exploratory cuts: EXPLORATORY, not validation (2026-12-07).

Reads only the saved first-run output of ``src.backtest`` (``acquisitions_eval.csv``,
``coverage_feb4.csv``, ``target_ranks.csv``); the model is not rerun or changed, and
``report.txt`` is not touched. Two cuts suggested in review (ChatGPT, 2026-12-07), chosen
after seeing the first-run result, so a better number in a subgroup is a lead to
investigate, not evidence the model works:

1. **Paid with picks:** acquisitions where the buyer sent at least one draft pick (first or
   second) in that trade, a rough filter for basketball-driven deals over salary or asset
   moves.
2. **Buyer posture** on Feb 4 (contender / middle / seller, from ``src.deadline_moves``).

For each subgroup: need hits and need-or-weaker hits against 1,000 shuffles of the same
players among the same subgroup buyers (same p formula and seed as the backtest), and how
the acquired players ranked in the buyer's eligible pool.

Usage:  python -m src.backtest_explore    writes data/processed/backtest_2025-26/explore.txt
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.backtest import N_SHUFFLES, OUT_DIR, SEASON, SEED, shuffle_test
from src.coverage import FAMILY_LABEL
from src.data_ingestion import PROCESSED_DIR, PROJECT_ROOT

LABEL_FAMILY = {v: k for k, v in FAMILY_LABEL.items()}


def _families(text) -> set[str]:
    if not isinstance(text, str) or not text.strip():
        return set()
    return {LABEL_FAMILY[t.strip()] for t in text.split(",") if t.strip() in LABEL_FAMILY}


def load() -> pd.DataFrame:
    """One row per evaluated acquisition with the player's families, the buyer's needs and
    weaker families, what the buyer sent, its posture, and the target ranks."""
    ev = pd.read_csv(OUT_DIR / "acquisitions_eval.csv")
    cov = pd.read_csv(OUT_DIR / "coverage_feb4.csv")
    tr = pd.read_csv(OUT_DIR / "target_ranks.csv")
    acq = pd.read_csv(PROCESSED_DIR / f"deadline_acquisitions_{SEASON}.csv")
    acq = acq[acq["real_acquisition"].astype(str).str.lower() == "true"]
    moves = pd.read_csv(PROCESSED_DIR / f"deadline_moves_{SEASON}.csv")
    posture = moves.groupby("deadline_team")["team_posture"].first()
    weak = cov[cov["tier"].isin(["need", "moderate"])].groupby("team_slug")["family"] \
        .apply(set).to_dict()
    picks = acq.assign(picks=acq["firsts_sent"].fillna(0) + acq["seconds_sent"].fillna(0)) \
        .set_index(["trade_id", "acquiring_team", "player_name"])["picks"]
    d = ev.copy()
    d["player_fams"] = d["fills"].map(_families)
    d["need_fams"] = d["buyer_needs"].map(_families)
    d["weak_fams"] = d["buyer"].map(lambda b: weak.get(b, set()))
    d["picks_sent"] = [picks.get((t, b, p), 0) for t, b, p in
                       zip(d["trade_id"], d["buyer"], d["player_name"])]
    d["posture"] = d["buyer"].map(posture)
    ranks = tr.drop_duplicates(["buyer", "player_name"]).set_index(["buyer", "player_name"])
    for c in ("pool", "rank_need", "rank_pie"):
        d[c] = [ranks[c].get((b, p), np.nan) for b, p in zip(d["buyer"], d["player_name"])]
    return d


def cut(d: pd.DataFrame, label: str) -> list[str]:
    if not len(d):
        return [f"  {label}: no acquisitions"]
    buyers, players = list(d["buyer"]), list(d["player_fams"])
    out = [f"  {label} ({len(d)} acquisitions, {d['buyer'].nunique()} buyers)"]
    for name, col in (("need", "need_fams"), ("need or weaker", "weak_fams")):
        wanted = {b: s for b, s in zip(d["buyer"], d[col])}
        obs, sims, p = shuffle_test(buyers, players, wanted)
        out.append(f"    {name:<15} observed {obs} | random mean {sims.mean():.1f}, 95th pct "
                   f"{np.percentile(sims, 95):.0f} | p = {p:.3f}")
    r = d.dropna(subset=["rank_need"])
    if len(r):
        pct_n = (r["rank_need"] / r["pool"]).median()
        pct_p = (r["rank_pie"] / r["pool"]).median()
        out.append(f"    target rank: median percentile need-fit {pct_n:.0%}, PIE {pct_p:.0%}; "
                   f"top 25 need-fit {int((r['rank_need'] <= 25).sum())}, "
                   f"PIE {int((r['rank_pie'] <= 25).sum())}, chance "
                   f"{(25 / r['pool']).sum():.1f}")
    return out


def report(d: pd.DataFrame) -> str:
    L = ["h7c EXPLORATORY cuts (chosen after seeing the first-run result: leads, not "
         "validation)", f"{N_SHUFFLES} shuffles within each subgroup, seed {SEED}; "
         "p = (1 + shuffles >= observed) / (shuffles + 1).", ""]
    L += cut(d, "All acquisitions (should match report.txt)")
    L += [""] + cut(d[d["picks_sent"] > 0], "Buyer sent at least one pick")
    L += cut(d[d["picks_sent"] == 0], "Buyer sent no pick")
    L.append("")
    for p in ("contender", "middle", "seller"):
        L += cut(d[d["posture"] == p], f"Buyer posture: {p}")
    L += ["", "Small subgroups: a p-value under 0.05 in one of these cuts would still need "
          "a fresh season to confirm."]
    return "\n".join(L)


def main() -> None:
    text = report(load())
    (OUT_DIR / "explore.txt").write_text(text + "\n", encoding="utf-8")
    print(text)
    print(f"\nWrote {(OUT_DIR / 'explore.txt').relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
