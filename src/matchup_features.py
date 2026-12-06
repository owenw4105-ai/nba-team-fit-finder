"""Per-defender CONTEXT summaries from the local matchup-pair file (Step 3, Patch 3.3).

NOT USED BY THE MODEL OR THE APP. These are context measures only; none of them feeds a
score. Nothing in the v1 pipeline or the app imports this module.

Input: ``data/processed/matchups_<season>.csv`` (local only, one row per defender +
offensive player, validated by ``src.matchup_ingestion``). Output: a compact, committed,
one-row-per-defender file ``data/processed/matchup_defenders_<season>.csv``.

Points vs expected (exact definition)
-------------------------------------
For a pairing of defender d and offensive player o, with partial possessions n(d,o) and
points p(d,o):

1. Opponent totals over ALL defenders: P(o) = sum of p, N(o) = sum of n.
2. Leave-one-out scoring rate that EXCLUDES defender d:
       r(o, -d) = (P(o) - p(d,o)) / (N(o) - n(d,o))
   Pairs are unique, so this removes exactly defender d's possessions. When
   N(o) - n(d,o) <= 0 (nobody else guarded o) the rate is unavailable, never 0.
3. A pairing is ELIGIBLE when r(o, -d) is available and n(d,o) > 0.
4. Over eligible pairings only:
       eligible_poss        = sum of n(d,o)
       pts_allowed_eligible = sum of p(d,o)
       expected_pts         = sum of n(d,o) * r(o, -d)
       pts_vs_exp_per100    = (pts_allowed_eligible - expected_pts) / eligible_poss * 100
   The denominator is ELIGIBLE possessions, not total partial possessions; ineligible
   pairings are excluded from both points and expectation, not counted as zero.
5. expected_coverage = eligible_poss / partial_poss shows how much of his matchup time
   has an expectation.

Assignment difficulty: possession-weighted mean usage % (``opp_usg_pct``) and PIE
(``opp_pie``) of the players guarded, from the league file, over possessions whose
opponent has that value (``opp_rating_coverage``). Kept as two separate measures: they
overlap (PIE correlates 0.67 with usage) and are not combined into one score.

Versatility: share of possessions against guards / wings / bigs (league ``role_group``,
over possessions with a known group, ``group_coverage``), and their spread, the
normalized entropy: 0 = one group only, 1 = an even three-way split.

Rules: volume and coverage columns are kept for every defender; context measures are
blank below MIN_POSSESSIONS (500 total partial possessions, decision D5). No shrinkage.
Traded defenders appear once with all teams combined, as NBA.com returns them. Output is
sorted and formatted deterministically, with provenance and the pair file's SHA-256.

Build (offline):  python -m src.matchup_features --season 2025-26
Check only:       python -m src.matchup_features --season 2025-26 --check
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

MIN_POSSESSIONS = 500.0
GROUPS = ("guard", "wing", "big")
FLOAT_FORMAT = "%.10g"
REQUIRED = ["def_player_id", "def_player_name", "off_player_id", "partial_poss",
            "player_pts", "matchup_time_sec"]
VOLUME_COLUMNS = ["partial_poss", "matchup_minutes", "opponents", "meets_minimum",
                  "eligible_poss", "expected_coverage", "opp_rating_coverage",
                  "group_coverage"]
CONTEXT_COLUMNS = ["pts_allowed_eligible", "expected_pts", "pts_vs_exp_per100",
                   "opp_usg_pct", "opp_pie", "share_vs_guard", "share_vs_wing",
                   "share_vs_big", "versatility"]
OUTPUT_COLUMNS = (["def_player_id", "def_player_name"] + VOLUME_COLUMNS + CONTEXT_COLUMNS
                  + ["season", "source", "retrieved_date", "data_status", "pairs_sha256"])

DOCS = {
    "pts_vs_exp_per100": "Points allowed minus leave-one-out expected points, per 100 "
                         "ELIGIBLE partial possessions. Context only; reliable (0.78-0.86) "
                         "and not team-driven, but not validated as shot defense.",
    "opp_usg_pct": "Possession-weighted usage % of players guarded (assignment). Context "
                   "only; overlaps opp_pie.",
    "opp_pie": "Possession-weighted PIE of players guarded (assignment). Context only; "
               "overlaps opp_usg_pct.",
    "versatility": "Spread of possessions across guards/wings/bigs, 0-1. Context only.",
}


class MatchupFeatureError(ValueError):
    """The pair file failed validation; nothing was written."""


def _num(s) -> pd.Series:
    return pd.to_numeric(s, errors="coerce").astype(float)


def validate_pairs(pairs: pd.DataFrame) -> None:
    missing = [c for c in REQUIRED if c not in pairs.columns]
    if missing:
        raise MatchupFeatureError(f"Pair file is missing columns {missing}.")
    problems = []
    for c in ("def_player_id", "off_player_id"):
        x = pd.to_numeric(pairs[c], errors="coerce")
        bad = x.isna() | (x <= 0) | (x != np.floor(x))
        if bad.any():
            problems.append(f"{c}: {int(bad.sum())} invalid ID(s)")
    ids = pairs[["def_player_id", "off_player_id"]].apply(pd.to_numeric, errors="coerce")
    if (ids.def_player_id == ids.off_player_id).any():
        problems.append("self-matchups present")
    if ids.duplicated().any():
        problems.append(f"{int(ids.duplicated().sum())} repeated defender + offensive pair(s)")
    for c in ("partial_poss", "player_pts", "matchup_time_sec"):
        v = _num(pairs[c])
        if v.isna().any() or (v < 0).any():
            problems.append(f"{c}: missing or negative values")
    if problems:
        raise MatchupFeatureError("Pair file failed validation: " + "; ".join(problems))


def build_defender_summary(pairs: pd.DataFrame, league: pd.DataFrame,
                           pairs_sha256: str = "unknown",
                           min_possessions: float = MIN_POSSESSIONS) -> pd.DataFrame:
    """One row per defender. See the module docstring for exact definitions."""
    validate_pairs(pairs)
    m = pairs.copy()
    m["def_player_id"] = pd.to_numeric(m["def_player_id"]).astype("int64")
    m["off_player_id"] = pd.to_numeric(m["off_player_id"]).astype("int64")
    n, p = _num(m["partial_poss"]), _num(m["player_pts"])

    # leave-one-out opponent scoring rate, excluding this pairing's defender
    off_n = n.groupby(m["off_player_id"]).transform("sum")
    off_p = p.groupby(m["off_player_id"]).transform("sum")
    other_n = off_n - n
    rate = ((off_p - p) / other_n).where(other_n > 0)
    eligible = rate.notna() & (n > 0)

    lg = league.copy()
    lg["player_id"] = pd.to_numeric(lg["player_id"], errors="coerce").astype("Int64")
    lg = lg.dropna(subset=["player_id"]).drop_duplicates("player_id").set_index("player_id")
    usg = m["off_player_id"].map(_num(lg["usg_pct"]))
    pie = m["off_player_id"].map(_num(lg["pie"]))
    grp = m["off_player_id"].map(lg["role_group"])

    d = m["def_player_id"]
    frame = pd.DataFrame({
        "d": d, "n": n, "secs": _num(m["matchup_time_sec"]),
        "n_elig": n.where(eligible, 0.0), "p_elig": p.where(eligible, 0.0),
        "exp": (n * rate).where(eligible, 0.0),
        "n_usg": n.where(usg.notna(), 0.0), "usg_w": (usg * n).fillna(0.0),
        "n_pie": n.where(pie.notna(), 0.0), "pie_w": (pie * n).fillna(0.0),
        "n_grp": n.where(grp.isin(GROUPS), 0.0),
        **{f"n_{g}": n.where(grp == g, 0.0) for g in GROUPS},
    })
    g = frame.groupby("d", sort=True)
    s = g.sum(numeric_only=True)
    out = pd.DataFrame(index=s.index)
    out.index.name = "def_player_id"
    names = m.groupby("def_player_id")["def_player_name"].first()
    out["def_player_name"] = names.reindex(out.index)
    out["partial_poss"] = s["n"]
    out["matchup_minutes"] = s["secs"] / 60
    out["opponents"] = g.size()
    out["meets_minimum"] = s["n"] >= min_possessions
    out["eligible_poss"] = s["n_elig"]
    out["expected_coverage"] = (s["n_elig"] / s["n"]).where(s["n"] > 0)
    out["opp_rating_coverage"] = (np.minimum(s["n_usg"], s["n_pie"]) / s["n"]).where(s["n"] > 0)
    out["group_coverage"] = (s["n_grp"] / s["n"]).where(s["n"] > 0)

    out["pts_allowed_eligible"] = s["p_elig"].where(s["n_elig"] > 0)
    out["expected_pts"] = s["exp"].where(s["n_elig"] > 0)
    out["pts_vs_exp_per100"] = ((s["p_elig"] - s["exp"]) / s["n_elig"] * 100
                                ).where(s["n_elig"] > 0)
    out["opp_usg_pct"] = (s["usg_w"] / s["n_usg"]).where(s["n_usg"] > 0)
    out["opp_pie"] = (s["pie_w"] / s["n_pie"]).where(s["n_pie"] > 0)
    shares = pd.DataFrame({f"share_vs_{x}": (s[f"n_{x}"] / s["n_grp"]).where(s["n_grp"] > 0)
                           for x in GROUPS})
    out = out.join(shares)
    sh = shares.to_numpy(dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        ent = -np.nansum(np.where(sh > 0, sh * np.log(sh), 0.0), axis=1) / np.log(len(GROUPS))
    out["versatility"] = pd.Series(ent, index=out.index).where(s["n_grp"] > 0).clip(0, 1)

    out.loc[~out["meets_minimum"], CONTEXT_COLUMNS] = np.nan     # blank, never 0

    season = pairs["season"].iloc[0] if "season" in pairs else "unknown"
    retrieved = (pairs["retrieved_date"].dropna().unique() if "retrieved_date" in pairs
                 else [])
    out["season"] = season
    out["source"] = "NBA.com season matchups via nba_api (per-defender context summary)"
    out["retrieved_date"] = retrieved[0] if len(retrieved) == 1 else "unknown"
    out["data_status"] = "DERIVED"
    out["pairs_sha256"] = pairs_sha256
    return out.reset_index()[OUTPUT_COLUMNS]


def summary_path(season: str, processed_dir: Path | None = None) -> Path:
    if processed_dir is None:
        from src.data_ingestion import PROCESSED_DIR
        processed_dir = PROCESSED_DIR
    return Path(processed_dir) / f"matchup_defenders_{season}.csv"


def pairs_path(season: str, processed_dir: Path | None = None) -> Path:
    if processed_dir is None:
        from src.data_ingestion import PROCESSED_DIR
        processed_dir = PROCESSED_DIR
    return Path(processed_dir) / f"matchups_{season}.csv"


def to_csv_text(summary: pd.DataFrame) -> str:
    """Deterministic CSV text (sorted rows, fixed float format)."""
    return summary.sort_values("def_player_id").to_csv(index=False, float_format=FLOAT_FORMAT)


def build_from_files(season: str, processed_dir: Path | None = None) -> pd.DataFrame:
    pp = pairs_path(season, processed_dir)
    if not pp.exists():
        raise FileNotFoundError(f"{pp} not found. The pair file is local only; build it "
                                "with `python -m src.matchup_ingestion` on this machine.")
    lg_path = Path(pp).parent / f"league_players_{season}.csv"
    if not lg_path.exists():
        raise FileNotFoundError(f"{lg_path} not found.")
    raw = pp.read_bytes()
    pairs = pd.read_csv(pp)
    return build_defender_summary(pairs, pd.read_csv(lg_path),
                                  pairs_sha256=hashlib.sha256(raw).hexdigest())


def coverage_counts(summary: pd.DataFrame, league: pd.DataFrame) -> dict:
    """Counts only (no values of the context measures, no rankings)."""
    pool = set(pd.to_numeric(league.loc[league["minutes"] >= 500, "player_id"]).astype(int))
    s = summary.set_index("def_player_id")
    in_pool = s.index.isin(list(pool))
    return {"defenders": int(len(s)), "meets_minimum": int(s["meets_minimum"].sum()),
            "pool_defenders": int(in_pool.sum()),
            "pool_meeting_minimum": int(s.loc[in_pool, "meets_minimum"].sum()),
            "min_expected_coverage_in_pool": round(float(s.loc[in_pool,
                                                               "expected_coverage"].min()), 4),
            "min_opp_rating_coverage_in_pool": round(float(s.loc[in_pool,
                                                                 "opp_rating_coverage"].min()), 4),
            "context_blank_below_minimum": int(s.loc[~s["meets_minimum"],
                                                     "pts_vs_exp_per100"].isna().sum()),
            "retrieved_date": str(s["retrieved_date"].iloc[0]),
            "pairs_sha256": str(s["pairs_sha256"].iloc[0])[:16] + "…"}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Build the per-defender matchup context file "
                                             "(offline; context only, not used by the model).")
    ap.add_argument("--season", default="2025-26")
    ap.add_argument("--check", action="store_true",
                    help="Rebuild in memory and compare with the committed file; write nothing.")
    args = ap.parse_args(argv)
    try:
        summary = build_from_files(args.season)
    except (FileNotFoundError, MatchupFeatureError) as err:
        raise SystemExit(f"Nothing written: {err}")
    text = to_csv_text(summary)
    out = summary_path(args.season)
    league = pd.read_csv(out.parent / f"league_players_{args.season}.csv")
    if args.check:
        if not out.exists():
            raise SystemExit(f"{out} does not exist yet; run without --check to build it.")
        same = out.read_text(encoding="utf-8") == text
        print(f"Rebuild matches committed file byte-for-byte: {same}")
        if not same:
            raise SystemExit(1)
        return
    out.write_text(text, encoding="utf-8")
    print(f"Wrote {len(summary)} defenders to {out.name}")
    for k, v in coverage_counts(summary, league).items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
