"""Reproducible snapshot of the v1 model's outputs (the golden baseline for Step 3).

``build_baseline()`` runs the unchanged v1 code on the committed data files, exactly as
the app calls it, and returns tables of every model output:

* ``league_pool``:   all 378 reference players (≥500 min), default weights, position
                     groups on: every metric's adjusted value, percentile and comparison
                     group, every component score and coverage, contributions, fit score
                     and rank.
* ``candidates``:    the 19 candidates through ``run_pipeline`` for every scenario
                     weighting, with position groups on and off: component scores, fit
                     score, rank, coverage and acquisition category.
* ``roster``:        OKC's roster through ``score_roster`` (default weights).
* ``relationships``: ``suggest_relationship`` for every candidate against that roster.

``tests/test_model_baseline.py`` compares fresh output with the saved fixtures, so any
change to v1 behaviour fails loudly. To regenerate the fixtures ON PURPOSE (for example
after a deliberate data refresh), run from the project folder:

    python -m tests.baseline_v1 --write
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import COMPONENTS, DEFAULT_WEIGHTS, METRICS, MIN_REFERENCE_MINUTES, SCENARIOS
from src.data_validation import load_candidates
from src.feature_engineering import build_features
from src.fit_model import score_candidates
from src.recommendations import run_pipeline
from src.roster import score_roster, suggest_relationship

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = Path(__file__).resolve().parent / "fixtures"
SEASON = "2025-26"
INPUTS = {
    "league": ROOT / "data" / "processed" / f"league_players_{SEASON}.csv",
    "candidates": ROOT / "data" / "processed" / "candidates.csv",
    "roster": ROOT / "data" / "processed" / "okc_roster.csv",
}
TABLES = ["league_pool", "candidates", "roster", "relationships"]
FLOAT_FORMAT = "%.17g"           # round-trips every float exactly

METRIC_COLS = [f"{m.column}{s}" for m in METRICS for s in ("_adj", "_pctl", "_basis")]
COMPONENT_COLS = COMPONENTS + [f"{c}_coverage" for c in COMPONENTS]
FIT_COLS = [f"contrib_{c}" for c in COMPONENTS] + ["fit_score", "fit_coverage", "fit_rank"]


def input_hashes() -> dict[str, str]:
    return {k: hashlib.sha256(p.read_bytes()).hexdigest() for k, p in INPUTS.items()}


def _reference(league: pd.DataFrame) -> pd.DataFrame:
    return league[league["minutes"] >= MIN_REFERENCE_MINUTES]      # as app._load_reference


def build_baseline() -> dict[str, pd.DataFrame]:
    league = pd.read_csv(INPUTS["league"])
    reference = _reference(league)

    pool = score_candidates(build_features(reference, reference=reference, use_groups=True),
                            DEFAULT_WEIGHTS)
    league_pool = pool[["player_id", "usage_fit", "low_sample"] + METRIC_COLS
                       + COMPONENT_COLS + FIT_COLS]

    cands, report = load_candidates(INPUTS["candidates"])          # as the app loads it
    assert report.ok, report.errors
    rows = []
    for name, weights in SCENARIOS.items():
        for groups in (True, False):
            r = run_pipeline(cands, weights, use_groups=groups, reference=reference)
            rows.append(r[["player_id"] + COMPONENT_COLS + FIT_COLS
                          + ["acq_category", "requires_cap_review"]]
                        .assign(scenario=name, use_groups=groups))
    candidates = pd.concat(rows, ignore_index=True)

    roster_raw = pd.read_csv(INPUTS["roster"])
    okc, _ = score_roster(roster_raw, league, DEFAULT_WEIGHTS, use_groups=True,
                          reference=reference)
    roster = okc[["player_key", "player_name", "sample_status", "scored"] + COMPONENTS
                 + ["fit_score", "fit_coverage"]]

    default = run_pipeline(cands, DEFAULT_WEIGHTS, use_groups=True, reference=reference)
    rel_rows = []
    for _, row in default.iterrows():
        rel = suggest_relationship(row, okc)
        rel_rows.append({"player_id": row["player_id"], "kind": rel.kind,
                         "incumbent_key": rel.incumbent_key, "gap": rel.gap,
                         "higher_count": rel.higher_count, "group_size": rel.group_size,
                         "added_skills": "|".join(rel.added_skills)})
    relationships = pd.DataFrame(rel_rows)

    out = {"league_pool": league_pool, "candidates": candidates, "roster": roster,
           "relationships": relationships}
    return {k: _normalize(v) for k, v in out.items()}


KEYS = {"league_pool": ["player_id"], "candidates": ["scenario", "use_groups", "player_id"],
        "roster": ["player_key", "player_name"], "relationships": ["player_id"]}


def _normalize(df: pd.DataFrame) -> pd.DataFrame:
    """Stable form for saving and comparing: string IDs, plain dtypes, sorted rows."""
    d = df.copy().reset_index(drop=True)
    for c in ("player_id", "player_key", "incumbent_key"):
        if c in d:
            d[c] = d[c].map(lambda v: None if pd.isna(v) else str(int(float(v))))
    for c in d.columns:
        if str(d[c].dtype) in ("Int64", "boolean"):
            d[c] = d[c].astype("object")
    return d


def sort_table(name: str, df: pd.DataFrame) -> pd.DataFrame:
    return df.sort_values(KEYS[name], kind="stable").reset_index(drop=True)


ATOL = 1e-9     # float tolerance on 0-100 scores: absorbs last-digit differences only


def load_fixture(name: str) -> pd.DataFrame:
    return pd.read_csv(FIXTURES / f"baseline_v1_{name}.csv",
                       dtype={"player_id": str, "player_key": str, "incumbent_key": str})


def table_differences(name: str, actual: pd.DataFrame, expected: pd.DataFrame) -> list[str]:
    """Every difference between a fresh table and its saved fixture (empty = identical).

    Numeric columns may differ by at most ATOL; everything else must match exactly
    (missing and "" are the same once written to CSV).
    """
    expected, actual = sort_table(name, expected), sort_table(name, actual)
    if len(actual) != len(expected):
        return [f"{name}: {len(actual)} rows vs saved {len(expected)}"]
    if list(actual.columns) != list(expected.columns):
        return [f"{name}: columns differ"]
    problems = []
    for col in expected.columns:
        e, a = expected[col], actual[col]
        if pd.api.types.is_numeric_dtype(e) and not pd.api.types.is_bool_dtype(e):
            e_num, a_num = pd.to_numeric(e, errors="coerce"), pd.to_numeric(a, errors="coerce")
            ok = (e_num.isna() & a_num.isna()) | np.isclose(
                a_num.astype(float), e_num.astype(float), rtol=0, atol=ATOL)
            bad = ~ok
            if bad.any():
                problems.append(f"{name}.{col}: {int(bad.sum())} value(s) changed, e.g. "
                                f"{list(a_num[bad][:3])} vs saved {list(e_num[bad][:3])}")
        else:
            a_s = a.map(lambda v: "" if pd.isna(v) else str(v))
            e_s = e.map(lambda v: "" if pd.isna(v) else str(v))
            bad = a_s != e_s
            if bad.any():
                problems.append(f"{name}.{col}: {int(bad.sum())} value(s) changed, e.g. "
                                f"{list(a_s[bad][:3])} vs saved {list(e_s[bad][:3])}")
    return problems


def write_fixtures() -> None:
    FIXTURES.mkdir(exist_ok=True)
    tables = build_baseline()
    for name, df in tables.items():
        sort_table(name, df).to_csv(FIXTURES / f"baseline_v1_{name}.csv", index=False,
                                    float_format=FLOAT_FORMAT)
    meta = {"description": "Golden outputs of the v1 fit model (Step 3, Patch 3.1).",
            "season": SEASON, "inputs_sha256": input_hashes(),
            "rows": {k: int(len(v)) for k, v in tables.items()},
            "regenerate_with": "python -m tests.baseline_v1 --write"}
    (FIXTURES / "baseline_v1_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Wrote baseline fixtures to {FIXTURES}: {meta['rows']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--write", action="store_true",
                    help="Overwrite the saved v1 fixtures (only after an intended change).")
    if ap.parse_args().write:
        write_fixtures()
    else:
        ap.print_help()
