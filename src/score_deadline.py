"""Score the frozen January 2027 predictions after the deadline (freeze spec v2).

Reads only the frozen prediction files and the hand-checked trades file; it never runs the
model, so the scoring can't depend on anything decided after the freeze. Offline.

    python -m src.score_deadline                      # frozen January files (after Feb 25)
    python -m src.score_deadline --dry-run-2025-26    # plumbing check on last season

Frozen folder (``data/processed/freeze_2027-01/``; written at the freeze, never edited)
--------------------------------------------------------------------------------------
* ``freeze_meta.json``: ``published_at`` (UTC ISO time the predictions went public),
  ``window_start``, ``window_end`` (official trade dates, inclusive), ``scoring_date``.
* ``snapshot_players.csv``: player_id, player_name, team, games, mpg: every player with
  1+ game at the freeze (the same NBA.com endpoint as the historical population).
* ``needs.csv`` and ``needs_sensitivity.csv``: team, family, tier.
* ``family_scores.csv``: player_id plus one column per scored family (0-100).
* ``pools.csv``: buyer, player_id, rank_need, rank_pie: each buyer's eligible pool
  (10+ games, 10+ mpg, another team), rank 1 = best. N = rows for that buyer.
* ``move.csv``: player_id, team, move_likelihood, keep_tier, contract_rule (bool).
* ``lists.csv``: buyer, player_id, list_rank, verified (bool): realistic target lists.
* ``stars.csv``: player_id, team, label.  ``postures.csv``: team, posture (all 30 teams).
Missing optional files (lists, stars, keep_tier) are reported as "not available".

Trades file: ``data/manual/deadline_trades_<season>.csv`` (the 2025-26 format) plus an
optional ``announced_at`` column (UTC ISO time a trade was first publicly reported).

Rules (frozen with the spec; implementation safeguards from the 2026-12-08 review)
---------------------------------------------------------------------------------
* Monte Carlo p-values are (b + 1) / (B + 1), b = draws at least as extreme as observed.
* Main tests: P1 shuffle, P2 chance, P3 AUC; Holm adjustment across the ones defined.
* Buyer x trade sensitivity: the same aggregation (any hit / best percentile) is applied to
  the observed result and to every random draw, so group sizes are preserved.
* Publication sensitivity: trades in the window announced before ``published_at`` are
  dropped (their acquisitions from P1/P2, their players from P3) and the tests rerun.
* Undefined statistics (empty pools, pools of one, no traded players, zero benchmark) are
  returned as None with a reason, never as 0.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src import deadline_moves as dm
from src.data_ingestion import PROCESSED_DIR, PROJECT_ROOT

SEED = 20270211
H7C_SEED = 20260204                         # the backtest's seed (dry run reproduction only)
N_SHUFFLES, N_SIMS, N_BOOT = 1000, 10000, 2000
STRONG = 65.0
REAL_MPG = dm.REAL_ACQUISITION_MPG          # 15, the h7c rule
SCORED_MIN_GAMES = 10                       # P1/P2: fewer games -> listed, not scored
ALPHA = 0.05
FROZEN_DIR = PROCESSED_DIR / "freeze_2027-01"
MANUAL = PROJECT_ROOT / "data" / "manual"

# h7o: the frozen files and their required columns (src.freeze_export writes and checks them)
SCHEMA = {
    "snapshot_players": ["player_id", "player_name", "team", "games", "mpg"],
    "needs": ["team", "family", "tier"],
    "needs_sensitivity": ["team", "family", "tier"],
    "family_scores": ["player_id"],
    "pools": ["buyer", "player_id", "rank_need", "rank_pie"],
    "move": ["player_id", "team", "move_likelihood", "keep_tier", "contract_rule"],
    "lists": ["buyer", "player_id", "list_rank", "verified"],
    "stars": ["player_id", "team", "label"],
    "postures": ["team", "posture"],
}
REQUIRED = ("snapshot_players", "needs", "family_scores", "pools", "move", "postures")
META_KEYS = ("season", "window_start", "window_end", "scoring_date")
SCORING_CONFIG = {"seed": SEED, "n_shuffles": N_SHUFFLES, "n_sims": N_SIMS, "n_boot": N_BOOT,
                  "strong_score": STRONG, "real_mpg": REAL_MPG,
                  "scored_min_games": SCORED_MIN_GAMES, "alpha": ALPHA,
                  "p_value": "(b + 1) / (B + 1)", "adjustment": "Holm, 3 main tests"}


def receipt_path(folder: Path) -> Path:
    """h7o: the publication receipt sits next to the frozen folder, never inside it."""
    return folder.parent / f"{folder.name}.receipt.json"


def sha256(path: Path) -> str:
    import hashlib
    return hashlib.sha256(path.read_bytes()).hexdigest()


def frozen_hashes(folder: Path) -> dict:
    return {p.name: sha256(p) for p in sorted(folder.iterdir()) if p.is_file()}


def read_receipt(folder: Path) -> dict | None:
    """The receipt, after checking every frozen file still has the hash it was published
    with. Any mismatch stops the scoring."""
    p = receipt_path(folder)
    if not p.exists():
        return None
    r = json.loads(p.read_text())
    now = frozen_hashes(folder)
    bad = sorted(k for k, v in r["prediction_hashes"].items() if now.get(k) != v)
    extra = sorted(set(now) - set(r["prediction_hashes"]))
    if bad or extra:
        raise SystemExit(f"Frozen files don't match the publication receipt: changed {bad}, "
                         f"not in the receipt {extra}. Scoring stopped.")
    return r


# --- statistics (pure) ----------------------------------------------------------------------

def mc_p(sims, obs, upper: bool = True) -> float | None:
    """(b + 1) / (B + 1). upper: draws >= obs; otherwise draws <= obs."""
    sims = np.asarray(sims, dtype=float)
    if obs is None or not len(sims):
        return None
    b = int((sims >= obs).sum() if upper else (sims <= obs).sum())
    return (b + 1) / (len(sims) + 1)


def holm(pvals: dict) -> dict:
    """Holm step-down over the defined p-values; None stays None."""
    have = sorted(((p, k) for k, p in pvals.items() if p is not None))
    m, out, run = len(have), {k: None for k in pvals}, 0.0
    for i, (p, k) in enumerate(have):
        run = max(run, min(1.0, (m - i) * p))
        out[k] = run
    return out


def verdict(effect, p_holm, p_low) -> str:
    """The spec's interpretation table. 'Below' needs the lower-tail p under 0.05."""
    if effect is None or p_holm is None:
        return "Not defined"
    if p_low is not None and p_low < ALPHA:
        return "Underperformed the benchmark"
    if effect > 0 and p_holm < ALPHA:
        return "Evidence of predictive skill"
    if effect > 0:
        return "Inconclusive"
    return "No demonstrated advantage"


def percentile(rank, n):
    """100 x (N - rank) / (N - 1): rank 1 = 100, rank N = 0. Undefined for N < 2."""
    rank, n = np.asarray(rank, dtype=float), np.asarray(n, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(n >= 2, 100 * (n - rank) / (n - 1), np.nan)


def auc(score, y) -> float | None:
    """Mann-Whitney AUC, ties counted as half. None without both outcomes."""
    s, y = np.asarray(score, dtype=float), np.asarray(y, dtype=bool)
    n1, n0 = int(y.sum()), int((~y).sum())
    if not n1 or not n0:
        return None
    r = pd.Series(s).rank(method="average").to_numpy()
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def group_index(keys: list) -> list[list[int]]:
    seen: dict = {}
    for i, k in enumerate(keys):
        seen.setdefault(k, []).append(i)
    return list(seen.values())


# --- acquisitions and movers ----------------------------------------------------------------

def window(trades: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    d = trades["trade_date"].astype(str).str[:10]
    return trades[(d >= start) & (d <= end)].copy()


def announced_early(trades: pd.DataFrame, published_at: str | None) -> set[str]:
    """Trade ids in the window publicly reported before the predictions were published."""
    if not published_at or "announced_at" not in trades:
        return set()
    t = trades.dropna(subset=["announced_at"])
    when = pd.to_datetime(t["announced_at"], utc=True)
    return set(t.loc[when < pd.Timestamp(published_at), "trade_id"].astype(str))


def keyed(snapshot: pd.DataFrame, alias: dict) -> pd.DataFrame:
    s = snapshot.copy()
    s["_k"] = dm._key(s["player_name"], alias)
    return s.drop_duplicates("_k")


def acquisitions(trades: pd.DataFrame, snapshot: pd.DataFrame, alias: dict | None = None,
                 exact_names: bool = False) -> pd.DataFrame:
    """Every player a team received in the (already windowed) trades, with the h7c rule:
    real = in the snapshot, not waived after the trade, 15+ mpg through the snapshot.
    scored = real and 10+ games (P1/P2).

    Names are matched on the accent-free key plus the alias file. ``exact_names``
    reproduces ``src.deadline_moves`` as it ran for h7c, which matched trade names to NBA.com
    names exactly, so accented names (Krejci, Schroder, Vucevic, Porzingis) were missed;
    used only by the dry run to show the 38 can be reproduced."""
    alias = alias or {}
    s = keyed(snapshot, alias)
    t = trades[trades["asset_type"] == "player"].copy()
    t["_k"] = dm._key(t["player_name"], alias)
    if exact_names:
        s["_k"] = s["player_name"]
        t["_k"] = t["player_name"]
    s = s.drop_duplicates("_k").set_index("_k")
    rows = []
    for (tid, team), got in t.groupby(["trade_id", "to_team"], sort=True):
        for _, r in got.iterrows():
            me = s.loc[r["_k"]] if r["_k"] in s.index else None
            mpg = None if me is None else me["mpg"]
            real = (me is not None and str(r.get("waived_after_trade")).lower() != "yes"
                    and pd.notna(mpg) and mpg >= REAL_MPG)
            rows.append({"trade_id": str(tid), "trade_date": r["trade_date"], "buyer": team,
                         "from_team": r["from_team"], "player_name": r["player_name"],
                         "player_id": None if me is None else int(me["player_id"]),
                         "games": None if me is None else me["games"], "mpg": mpg,
                         "in_snapshot": me is not None, "real": bool(real),
                         "scored": bool(real and me["games"] >= SCORED_MIN_GAMES)})
    cols = ["trade_id", "trade_date", "buyer", "from_team", "player_name", "player_id",
            "games", "mpg", "in_snapshot", "real", "scored"]
    return pd.DataFrame(rows, columns=cols)


def movers(trades: pd.DataFrame, alias: dict | None = None) -> dict:
    """match key -> first trade id in the window (players traded twice count once)."""
    first = dm.first_moves(trades)
    return dict(zip(dm._key(first["player_name"], alias or {}), first["trade_id"].astype(str)))


# --- P1: needs ------------------------------------------------------------------------------

def strong_sets(fam: pd.DataFrame, pids) -> list[set]:
    f = fam.set_index("player_id")
    cols = [c for c in f.columns]
    out = []
    for p in pids:
        if p is None or pd.isna(p) or int(p) not in f.index:
            out.append(set())                     # no role scores: a miss (spec §3)
            continue
        row = f.loc[int(p)]
        out.append({c for c in cols if pd.notna(row[c]) and row[c] >= STRONG})
    return out


def flagged(needs: pd.DataFrame, tiers) -> dict[str, set]:
    n = needs[needs["tier"].isin(tiers)]
    return n.groupby("team")["family"].apply(set).to_dict()


def p1(acq: pd.DataFrame, needs: pd.DataFrame, fam: pd.DataFrame, tiers=("need",),
       seed: int = SEED, n: int = N_SHUFFLES) -> dict:
    a = acq[acq["scored"]].reset_index(drop=True)
    if not len(a):
        return {"n": 0, "defined": False, "reason": "no scored acquisitions"}
    want = flagged(needs, tiers)
    buyers = list(a["buyer"])
    players = strong_sets(fam, a["player_id"])
    groups = group_index(list(zip(a["buyer"], a["trade_id"])))

    def per(ps):
        return np.array([bool(p & want.get(b, set())) for b, p in zip(buyers, ps)])

    def grouped(h):
        return int(sum(h[g].any() for g in groups))

    obs_h = per(players)
    rng = np.random.default_rng(seed)
    sims, gsims = np.empty(n), np.empty(n)
    arr = np.array(players, dtype=object)
    for i in range(n):
        h = per(list(rng.permutation(arr)))
        sims[i], gsims[i] = h.sum(), grouped(h)
    obs, gobs = int(obs_h.sum()), grouped(obs_h)
    mean = float(sims.mean())
    return {"n": len(a), "defined": True, "hits": obs, "shuffle_mean": mean,
            "shuffle_p95": float(np.percentile(sims, 95)),
            "p": mc_p(sims, obs), "p_low": mc_p(sims, obs, upper=False),
            "effect": obs - mean, "ratio": obs / mean if mean > 0 else None,
            "ratio_note": "" if mean > 0 else "shuffle mean is 0: ratio undefined",
            "grouped": {"n_groups": len(groups), "hits": gobs,
                        "shuffle_mean": float(gsims.mean()), "p": mc_p(gsims, gobs),
                        "effect": gobs - float(gsims.mean())},
            "detail": a.assign(fills=[", ".join(sorted(p)) for p in players],
                               buyer_flags=[", ".join(sorted(want.get(b, ()))) for b in buyers],
                               hit=obs_h)}


def cell_rate(needs: pd.DataFrame) -> float | None:
    """Context only (not a benchmark): share of team x family cells flagged as a need."""
    return float((needs["tier"] == "need").mean()) if len(needs) else None


# --- P2: target rankings --------------------------------------------------------------------

def pool_ranks(acq: pd.DataFrame, pools: pd.DataFrame) -> pd.DataFrame:
    """One row per scored acquisition: pool size, ranks, percentiles; in_pool False when the
    player isn't in the buyer's pool; scorable needs N >= 2."""
    size = pools.groupby("buyer").size()
    p = pools.set_index(["buyer", "player_id"])
    rows = []
    for _, a in acq[acq["scored"]].iterrows():
        k = (a["buyer"], a["player_id"])
        n = int(size.get(a["buyer"], 0))
        if a["player_id"] is None or pd.isna(a["player_id"]) or k not in p.index:
            rows.append({**a[["trade_id", "buyer", "player_name", "player_id"]].to_dict(),
                         "pool": n, "in_pool": False, "scorable": False})
            continue
        r = p.loc[k]
        rows.append({**a[["trade_id", "buyer", "player_name", "player_id"]].to_dict(),
                     "pool": n, "in_pool": True, "scorable": n >= 2,
                     "rank_need": int(r["rank_need"]), "rank_pie": int(r["rank_pie"])})
    t = pd.DataFrame(rows)
    if len(t) and "rank_need" in t:
        t["pct_need"] = percentile(t["rank_need"], t["pool"])
        t["pct_pie"] = percentile(t["rank_pie"], t["pool"])
    return t


def p2(ranks: pd.DataFrame, seed: int = SEED, n: int = N_SIMS) -> dict:
    t = ranks[ranks["scorable"]].reset_index(drop=True) if len(ranks) else ranks
    out = {"n": len(t), "not_in_pool": ranks.loc[~ranks["in_pool"], "player_name"].tolist()
           if len(ranks) else [],
           "pool_of_one": ranks.loc[ranks["in_pool"] & ~ranks["scorable"],
                                    "player_name"].tolist() if len(ranks) else []}
    if not len(t):
        return {**out, "defined": False, "reason": "no acquisitions in a pool of 2+"}
    N = t["pool"].to_numpy()
    rng = np.random.default_rng(seed)
    draws = rng.integers(1, N + 1, size=(n, len(N)))
    sim_pct = percentile(draws, N)
    sims = sim_pct.mean(axis=1)
    groups = group_index(list(zip(t["buyer"], t["trade_id"])))
    gsims = np.column_stack([sim_pct[:, g].max(axis=1) for g in groups]).mean(axis=1)
    for k in ("need", "pie"):
        obs = float(t[f"pct_{k}"].mean())
        gobs = float(np.mean([t[f"pct_{k}"].to_numpy()[g].max() for g in groups]))
        out[k] = {"mean_pct": obs, "median_pct": float(t[f"pct_{k}"].median()),
                  "effect": obs - 50.0, "p": mc_p(sims, obs),
                  "p_low": mc_p(sims, obs, upper=False),
                  "top10": int((t[f"rank_{k}"] <= 10).sum()),
                  "top25": int((t[f"rank_{k}"] <= 25).sum()),
                  "grouped": {"n_groups": len(groups), "mean_best_pct": gobs,
                              "chance_mean": float(gsims.mean()), "p": mc_p(gsims, gobs),
                              "effect": gobs - float(gsims.mean())}}
    out["chance"] = {"mean_pct": 50.0, "top10": float((np.minimum(10, N) / N).sum()),
                     "top25": float((np.minimum(25, N) / N).sum())}
    out["need_beats_pie"] = int((t["rank_need"] < t["rank_pie"]).sum())
    out["pie_beats_need"] = int((t["rank_pie"] < t["rank_need"]).sum())
    out["defined"] = True
    out["detail"] = t
    return out


# --- P3: move likelihood --------------------------------------------------------------------

def population(snapshot: pd.DataFrame, move: pd.DataFrame, moved: dict, alias: dict | None,
               drop_trades: set | None = None) -> pd.DataFrame:
    """Snapshot players (1+ game) with their frozen likelihood and outcome. drop_trades:
    players whose first move was one of these trades leave the population."""
    s = keyed(snapshot, alias or {})
    s = s[pd.to_numeric(s["games"], errors="coerce").fillna(0) >= 1]
    s = s.merge(move.drop(columns=["team"], errors="ignore"), on="player_id", how="left")
    s["trade_id"] = s["_k"].map(moved)
    s["traded"] = s["trade_id"].notna()
    if drop_trades:
        s = s[~s["trade_id"].isin(drop_trades)]
    return s.reset_index(drop=True)


def p3(pop: pd.DataFrame, seed: int = SEED, n_perm: int = N_SHUFFLES,
       n_boot: int = N_BOOT) -> dict:
    d = pop.dropna(subset=["move_likelihood"])
    y = d["traded"].to_numpy(bool)
    out = {"n": len(d), "traded": int(y.sum()), "no_likelihood": int(len(pop) - len(d))}
    a = auc(d["move_likelihood"], y)
    if a is None:
        return {**out, "defined": False,
                "reason": "no traded players" if not y.sum() else "everyone was traded"}
    rng = np.random.default_rng(seed)
    r = pd.Series(d["move_likelihood"].to_numpy(float)).rank(method="average").to_numpy()
    n1, n0 = int(y.sum()), int((~y).sum())
    perm = np.array([(r[rng.permutation(y)].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
                     for _ in range(n_perm)])
    teams = d["team"].to_numpy()
    uniq = np.unique(teams)
    by_team = {t: np.flatnonzero(teams == t) for t in uniq}
    boots, skipped = [], 0
    for _ in range(n_boot):
        idx = np.concatenate([by_team[t] for t in rng.choice(uniq, len(uniq))])
        b = auc(d["move_likelihood"].to_numpy()[idx], y[idx])
        if b is None:
            skipped += 1
        else:
            boots.append(b)
    base = float(y.mean())
    lk = d["move_likelihood"].to_numpy(float)
    brier = float(np.mean((lk - y) ** 2))
    ref = base * (1 - base)
    calib = (d.groupby("move_likelihood")["traded"].agg(players="size", traded="sum")
             .reset_index())
    calib["rate"] = calib["traded"] / calib["players"]
    out.update({
        "defined": True, "auc": a, "effect": a - 0.5,
        "p": mc_p(perm, a), "p_low": mc_p(perm, a, upper=False),
        "ci95": (float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)))
        if boots else None, "boot_skipped": skipped,
        "base_rate": base, "brier": brier,
        "brier_skill": 1 - brier / ref if ref > 0 else None,
        "calibration": calib})
    if "keep_tier" in d and d["keep_tier"].notna().any():
        k = d.groupby("keep_tier")["traded"].agg(players="size", traded="sum").reset_index()
        k["rate"] = k["traded"] / k["players"]
        out["keep_tiers"] = k
    if "contract_rule" in d:
        c = d["contract_rule"].astype(str).str.lower().eq("true")
        cr = d.assign(rule=c).groupby("rule")["traded"].agg(players="size", traded="sum")
        out["contract_rule"] = {"auc": auc(c.astype(float), y),
                                "rates": (cr["traded"] / cr["players"]).to_dict()}
    return out


# --- P4, P5, P6 -----------------------------------------------------------------------------

def p4(ranks: pd.DataFrame, pools: pd.DataFrame, lists: pd.DataFrame | None) -> dict:
    """Same denominator as P2 (acquisitions in the buyer's pool); benchmarks count only
    listed players who are in that buyer's eligible pool."""
    if lists is None:
        return {"defined": False, "reason": "no lists file"}
    t = ranks[ranks["in_pool"]] if len(ranks) else ranks
    if not len(t):
        return {"defined": False, "reason": "no acquisitions in a pool"}
    lists = lists.assign(verified=lists["verified"].astype(str).str.lower().eq("true"))
    inpool = lists.merge(pools[["buyer", "player_id"]], on=["buyer", "player_id"])
    size = pools.groupby("buyer").size()
    rows = []
    for _, a in t.iterrows():
        mine = inpool[inpool["buyer"] == a["buyer"]]
        me = mine[mine["player_id"] == a["player_id"]]
        group = ("verified" if len(me) and me["verified"].any() else
                 "flagged only" if len(me) else "not on list")
        n = size.get(a["buyer"], 0)
        rows.append({"buyer": a["buyer"], "player_name": a["player_name"], "group": group,
                     "list_rank": int(me["list_rank"].min()) if len(me) else None,
                     "exp_all": len(mine) / n if n else None,
                     "exp_verified": int(mine["verified"].sum()) / n if n else None})
    d = pd.DataFrame(rows)
    counts = d["group"].value_counts().to_dict()
    on_all = counts.get("verified", 0) + counts.get("flagged only", 0)
    return {"defined": True, "n": len(d), "groups": counts,
            "all_rows": {"observed": on_all, "expected": float(d["exp_all"].sum())},
            "verified_only": {"observed": counts.get("verified", 0),
                              "expected": float(d["exp_verified"].sum())},
            "median_list_rank": float(d["list_rank"].dropna().median())
            if d["list_rank"].notna().any() else None, "detail": d}


def p5(stars: pd.DataFrame | None, moved_ids: set) -> dict:
    if stars is None or not len(stars):
        return {"defined": False, "reason": "no stars file"}
    s = stars.assign(moved=stars["player_id"].isin(moved_ids))
    g = s.groupby("label")["moved"].agg(stars="size", moved="sum").reset_index()
    g["rate"] = g["moved"] / g["stars"]
    return {"defined": True, "table": g}


def p6(trades: pd.DataFrame, snapshot: pd.DataFrame, postures: pd.DataFrame | None,
       alias: dict | None = None) -> dict:
    if postures is None or not len(postures):
        return {"defined": False, "reason": "no postures file"}
    mpg = keyed(snapshot, alias or {}).set_index("_k")["mpg"]
    t = trades[trades["asset_type"] == "player"].copy()
    t["mpg"] = dm._key(t["player_name"], alias or {}).map(mpg).fillna(0.0)
    out_ = t.groupby("from_team")["mpg"].sum()
    in_ = t.groupby("to_team")["mpg"].sum()
    d = postures[["team", "posture"]].copy()
    d["mpg_out"] = d["team"].map(out_).fillna(0.0)
    d["mpg_in"] = d["team"].map(in_).fillna(0.0)
    d["net_out"] = d["mpg_out"] - d["mpg_in"]
    by = d.groupby("posture")["net_out"].agg(teams="size", total="sum", mean="mean")
    return {"defined": True, "teams": d, "by_posture": by.reset_index()}


# --- run ------------------------------------------------------------------------------------

def _rd(folder: Path, name: str) -> pd.DataFrame | None:
    p = folder / name
    return pd.read_csv(p) if p.exists() else None


def load_frozen(folder: Path = FROZEN_DIR) -> dict:
    meta = json.loads((folder / "freeze_meta.json").read_text())
    receipt = read_receipt(folder)
    if receipt:                                 # h7o: published_at lives in the receipt
        meta = {**meta, "published_at": receipt["published_at"]}
    f = {k: _rd(folder, f"{k}.csv") for k in SCHEMA}
    return {"meta": meta, "receipt": receipt, **f}


def score(f: dict, trades_all: pd.DataFrame, alias: dict | None = None, seed: int = SEED,
          drop_trades: set | None = None, exact_names: bool = False) -> dict:
    meta = f["meta"]
    in_window = window(trades_all, meta["window_start"], meta["window_end"])
    trades = in_window
    if drop_trades:
        trades = in_window[~in_window["trade_id"].astype(str).isin(drop_trades)]
    acq = acquisitions(trades, f["snapshot_players"], alias, exact_names)
    r = {"acq": acq, "n_trades": trades["trade_id"].nunique()}
    r["p1"] = p1(acq, f["needs"], f["family_scores"], seed=seed)
    r["p1_need_or_moderate"] = p1(acq, f["needs"], f["family_scores"],
                                  tiers=("need", "moderate"), seed=seed)
    if f.get("needs_sensitivity") is not None:
        r["p1_sensitivity"] = p1(acq, f["needs_sensitivity"], f["family_scores"], seed=seed)
    r["need_cell_rate"] = cell_rate(f["needs"])
    ranks = pool_ranks(acq, f["pools"])
    r["p2"] = p2(ranks, seed=seed)
    moved = movers(in_window, alias)      # players in an excluded trade leave P3's population
    pop = population(f["snapshot_players"], f["move"], moved, alias, drop_trades)
    r["p3"] = p3(pop, seed=seed)
    r["p3"]["traded_not_in_population"] = sorted(
        set(dm.first_moves(trades)["player_name"])
        - set(trades.loc[dm._key(trades["player_name"], alias or {}).isin(
            pop["_k"]), "player_name"]))
    ids = set(pop.loc[pop["traded"], "player_id"])
    r["p4"] = p4(ranks, f["pools"], f.get("lists"))
    r["p5"] = p5(f.get("stars"), ids)
    r["p6"] = p6(trades, f["snapshot_players"], f.get("postures"), alias)
    main = {"P1": r["p1"], "P2": r["p2"].get("need", {}) if r["p2"].get("defined") else {},
            "P3": r["p3"]}
    adj = holm({k: v.get("p") for k, v in main.items()})
    r["main"] = {k: {"effect": v.get("effect"), "p": v.get("p"), "p_holm": adj[k],
                     "p_low": v.get("p_low"),
                     "verdict": verdict(v.get("effect"), adj[k], v.get("p_low"))}
                 for k, v in main.items()}
    return r


def run(folder: Path = FROZEN_DIR, trades_path: Path | None = None, seed: int = SEED,
        exact_names: bool = False) -> dict:
    f = load_frozen(folder)
    season = f["meta"].get("season", "2026-27")
    trades = pd.read_csv(trades_path or MANUAL / f"deadline_trades_{season}.csv", dtype=str)
    alias = dm._alias_map()
    out = {"meta": f["meta"], "primary": score(f, trades, alias, seed=seed,
                                               exact_names=exact_names)}
    early = announced_early(window(trades, f["meta"]["window_start"],
                                   f["meta"]["window_end"]), f["meta"].get("published_at"))
    out["early_trades"] = sorted(early)
    if early:
        out["publication_sensitivity"] = score(f, trades, alias, seed=seed, drop_trades=early,
                                               exact_names=exact_names)
    return out


# --- report ---------------------------------------------------------------------------------

def _f(x, fmt="{:.3f}") -> str:
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else fmt.format(x)


def report_score(r: dict) -> list[str]:
    L = []
    a = r["acq"]
    L.append(f"Trades in window: {r['n_trades']}  |  players received: {len(a)}  |  real "
             f"acquisitions (15+ mpg, kept): {int(a['real'].sum())}  |  scored (10+ games): "
             f"{int(a['scored'].sum())}")
    miss = a.loc[~a["in_snapshot"], "player_name"].tolist()
    if miss:
        L.append("  not in the snapshot (excluded): " + ", ".join(miss))
    L.append("")
    L.append("MAIN TESTS (raw p, Holm-adjusted p, verdict)")
    for k, v in r["main"].items():
        L.append(f"  {k}: effect {_f(v['effect'])}  p {_f(v['p'])}  Holm {_f(v['p_holm'])}  "
                 f"-> {v['verdict']}")
    p = r["p1"]
    L.append("")
    if p["defined"]:
        L.append(f"P1 needs: {p['hits']} of {p['n']} hit a flagged need | shuffle mean "
                 f"{p['shuffle_mean']:.2f}, 95th pct {p['shuffle_p95']:.0f} | p {_f(p['p'])} | "
                 f"ratio {_f(p['ratio'], '{:.2f}')} {p['ratio_note']}")
        g = p["grouped"]
        L.append(f"  buyer x trade: {g['hits']} of {g['n_groups']} | shuffle mean "
                 f"{g['shuffle_mean']:.2f} | p {_f(g['p'])}")
        q = r["p1_need_or_moderate"]
        L.append(f"  need or moderate: {q['hits']} of {q['n']} | shuffle mean "
                 f"{q['shuffle_mean']:.2f} | p {_f(q['p'])}")
        if "p1_sensitivity" in r and r["p1_sensitivity"]["defined"]:
            s = r["p1_sensitivity"]
            L.append(f"  sensitivity (full health, no POA): {s['hits']} of {s['n']} | p "
                     f"{_f(s['p'])}")
        L.append(f"  context only: {_f(r['need_cell_rate'], '{:.1%}')} of team x family cells "
                 "are needs")
    else:
        L.append(f"P1 needs: not defined ({p['reason']})")
    p = r["p2"]
    if p["defined"]:
        for k, lab in (("need", "need fit"), ("pie", "PIE only")):
            v = p[k]
            L.append(f"P2 {lab:<9}: mean pct {v['mean_pct']:.1f} (median {v['median_pct']:.1f})"
                     f" | p {_f(v['p'])} | top 10: {v['top10']} (chance "
                     f"{p['chance']['top10']:.2f}), top 25: {v['top25']} (chance "
                     f"{p['chance']['top25']:.2f})")
        g = p["need"]["grouped"]
        L.append(f"  buyer x trade (best pct): {g['mean_best_pct']:.1f} vs chance "
                 f"{g['chance_mean']:.1f} | p {_f(g['p'])}")
        L.append(f"  need fit above PIE: {p['need_beats_pie']}, below: {p['pie_beats_need']}")
    else:
        L.append(f"P2: not defined ({p['reason']})")
    if p.get("not_in_pool"):
        L.append("  not in the pool: " + ", ".join(p["not_in_pool"]))
    p = r["p3"]
    if p["defined"]:
        ci = p["ci95"]
        L.append(f"P3 move likelihood: {p['traded']} of {p['n']} traded | AUC {p['auc']:.3f} "
                 f"(95% team-clustered {_f(ci[0] if ci else None)}-{_f(ci[1] if ci else None)})"
                 f" | p {_f(p['p'])} | Brier {p['brier']:.4f}, skill "
                 f"{_f(p['brier_skill'])}")
        if "contract_rule" in p:
            L.append(f"  contract rule AUC {_f(p['contract_rule']['auc'])}, move rates "
                     f"{ {k: round(v, 3) for k, v in p['contract_rule']['rates'].items()} }")
        L.append("  calibration:\n" + p["calibration"].to_string(index=False))
        if "keep_tiers" in p:
            L.append("  by keep tier:\n" + p["keep_tiers"].to_string(index=False))
    else:
        L.append(f"P3: not defined ({p['reason']})")
    if p.get("traded_not_in_population"):
        L.append("  traded but no games at the snapshot (outside the P3 population): "
                 + ", ".join(p["traded_not_in_population"]))
    for k in ("p4", "p5", "p6"):
        v = r[k]
        if not v["defined"]:
            L.append(f"{k.upper()}: not available ({v['reason']})")
        elif k == "p4":
            L.append(f"P4 lists: {v['groups']} | all rows {v['all_rows']['observed']} vs "
                     f"{v['all_rows']['expected']:.2f} expected | verified only "
                     f"{v['verified_only']['observed']} vs "
                     f"{v['verified_only']['expected']:.2f}")
        elif k == "p5":
            L.append("P5 stars:\n" + v["table"].to_string(index=False))
        else:
            L.append("P6 net rotation minutes out, by posture:\n"
                     + v["by_posture"].to_string(index=False))
    return L


def report(out: dict) -> str:
    L = [f"Deadline scoring ({out['meta'].get('season')}), window {out['meta']['window_start']}"
         f" to {out['meta']['window_end']}, published {out['meta'].get('published_at')}", ""]
    L += report_score(out["primary"])
    if out.get("early_trades"):
        L += ["", "PUBLICATION SENSITIVITY: without trades announced before publication ("
              + ", ".join(out["early_trades"]) + ")"]
        L += report_score(out["publication_sensitivity"])
    else:
        L += ["", "Publication sensitivity: no trade in the window was announced before "
              "publication."]
    return "\n".join(L)


# --- 2025-26 dry run (plumbing check; h7c untouched) -----------------------------------------

def dry_run_files(folder: Path) -> Path:
    """Write last season's Feb 4 predictions in the frozen-file format, using the h7c code
    read-only (src.backtest), and in-sample move likelihoods. Not a test of anything."""
    from src import availability as av
    from src import backtest as bt
    from src import coverage as cv
    folder.mkdir(parents=True, exist_ok=True)
    m = pd.read_csv(PROCESSED_DIR / "deadline_moves_2025-26.csv")
    snap = m.rename(columns={"deadline_team": "team"})[
        ["player_id", "player_name", "team", "games", "mpg"]]
    snap.to_csv(folder / "snapshot_players.csv", index=False)
    rs, _ = bt.role_scores_feb4()
    fs = cv.family_scores(rs)
    fam = fs[[c for c in cv.FAMILIES if c in fs.columns and c not in bt.EXCLUDED_FAMILIES]]
    fam.rename_axis("player_id").reset_index().to_csv(folder / "family_scores.csv",
                                                       index=False)
    tables = bt.rosters()
    cov = bt.needs_feb4(tables, rs)
    cov.rename(columns={"team_slug": "team"})[["team", "family", "tier"]].to_csv(
        folder / "needs.csv", index=False)
    gaps_by = {s: dict(zip(g["family"], g["gap_mpg"]))
               for s, g in cov[cov["tier"] == "need"].groupby("team_slug")}
    pools = []
    for buyer in sorted(tables["team_slug"].unique()):
        r = bt.rank_pool(bt.pool_for(tables, buyer), fs, gaps_by.get(buyer, {}))
        pools.append(pd.DataFrame({"buyer": buyer, "player_id": r["nba_player_id"],
                                   "rank_need": r["rank_need"].astype(int),
                                   "rank_pie": r["rank_pie"].astype(int)}))
    pd.concat(pools).to_csv(folder / "pools.csv", index=False)
    rates = av.move_rates(m, av.RULES["likelihood_prior"])
    move = pd.DataFrame({"player_id": m["player_id"], "team": m["deadline_team"],
                         "move_likelihood": [rates.get((p, b), rates["overall"]) for p, b in
                                             zip(m["team_posture"], m["age_band"])],
                         "contract_rule": (~m["on_books_2026_27"].astype(bool))
                         & (m["team_win_pct"] < 0.5)})
    move.to_csv(folder / "move.csv", index=False)
    m.groupby("deadline_team")["team_posture"].first().rename_axis("team").reset_index() \
        .rename(columns={"team_posture": "posture"}).to_csv(folder / "postures.csv",
                                                            index=False)
    t = pd.read_csv(MANUAL / "deadline_trades_2025-26.csv", dtype=str)
    (folder / "freeze_meta.json").write_text(json.dumps({
        "season": "2025-26", "published_at": None, "window_start": t["trade_date"].min(),
        "window_end": t["trade_date"].max(), "scoring_date": None}))
    return folder


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dry-run-2025-26", action="store_true",
                    help="score last season's Feb 4 predictions (plumbing check only)")
    ap.add_argument("--frozen", type=Path, default=FROZEN_DIR)
    args = ap.parse_args(argv)
    if args.dry_run_2025_26:
        folder = dry_run_files(PROCESSED_DIR / "dryrun_2025-26")
        old = run(folder, seed=H7C_SEED, exact_names=True)
        new = run(folder)
        a = old["primary"]["acq"]
        text = "\n".join([
            "DRY RUN on 2025-26: the h7c model read-only, in-sample move likelihoods. A "
            "plumbing check, not evidence.", "",
            "A. Reproduction: h7c's name matching and seed "
            f"({int(a['real'].sum())} real acquisitions; h7c had 38)", "",
            report(old), "", "-" * 80, "",
            "B. The scoring script as frozen (accent-free name matching, seed "
            f"{SEED})", "", report(new)])
        (folder / "report.txt").write_text(text + "\n", encoding="utf-8")
    else:
        out = run(args.frozen)
        text = report(out)
        (args.frozen / "score_report.txt").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
