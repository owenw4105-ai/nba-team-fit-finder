"""Percentile ties must not depend on last-digit floating-point noise.

Background: a candidate is also in the reference pool, so he is ranked against his own
pool copy. On one Mac a 1-ULP difference between the candidate run and the pool run
flipped that self-tie and moved Okongwu's playmaking by 0.18. ``percentile_rank`` now
rounds to ``TIE_DECIMALS`` before ranking. These tests pin that behaviour and check that
the rounding never merges genuinely different values in the real data.
"""
import numpy as np
import pandas as pd
import pytest

import src.feature_engineering as fe
from src.config import METRICS
from src.data_validation import load_candidates
from src.feature_engineering import TIE_DECIMALS, build_features, percentile_rank
from tests.baseline_v1 import (INPUTS, TABLES, build_baseline, load_fixture,
                               table_differences)

RANKED = [m for m in METRICS if not m.pre_scaled]       # pre-scaled metrics aren't ranked


# ------------------------------------------------------------ unit behaviour
@pytest.mark.parametrize("nudge", [np.inf, -np.inf])
def test_one_ulp_does_not_change_a_tie(nudge):
    ref = pd.Series([0.1, 0.2, 9.854142637345445, 15.0])
    exact = percentile_rank(pd.Series([9.854142637345445]), ref).iloc[0]
    nudged = percentile_rank(pd.Series([np.nextafter(9.854142637345445, nudge)]), ref).iloc[0]
    assert exact == nudged == pytest.approx(62.5)            # 2 below + half of 1 tie, of 4


def test_self_tie_counts_half_whatever_the_noise():
    ref = pd.Series(np.linspace(0, 1, 101))
    v = ref.iloc[40]
    for x in (v, np.nextafter(v, 2), np.nextafter(v, -1)):
        assert percentile_rank(pd.Series([x]), ref).iloc[0] == pytest.approx(40.5 / 101 * 100)


def test_values_that_really_differ_still_rank_apart():
    ref = pd.Series([0.3500000, 0.3500010, 0.3500020])      # 1e-6 apart
    out = percentile_rank(pd.Series([0.3500000, 0.3500010, 0.3500020]), ref)
    assert out.tolist() == pytest.approx([100 / 6, 50.0, 500 / 6])
    assert out.is_monotonic_increasing


def test_lower_is_better_and_missing_values_unchanged():
    ref = pd.Series([1.0, 2.0, 3.0])
    out = percentile_rank(pd.Series([1.0, np.nan, np.nextafter(3.0, 4)]), ref,
                          higher_is_better=False)
    assert out.iloc[0] == pytest.approx(500 / 6) and pd.isna(out.iloc[1])
    assert out.iloc[2] == pytest.approx(100 / 6)


# ------------------------------------------------------------ real data
@pytest.fixture(scope="module")
def real():
    league = pd.read_csv(INPUTS["league"])
    ref = league[league["minutes"] >= 500]
    cands, _ = load_candidates(INPUTS["candidates"])
    return ref, build_features(ref, reference=ref), cands, build_features(cands, reference=ref)


def test_rounding_never_merges_distinct_real_values(real):
    """Rounding may only merge values that differ by floating-point noise.

    A candidate and his pool copy can differ in the last digit on some machines (that is
    the bug being fixed), so "distinct" means distinct beyond noise (> 1e-12 apart).
    """
    _, pool, _, cand = real
    for m in RANKED:
        v = np.sort(pd.concat([pool[f"{m.column}_adj"], cand[f"{m.column}_adj"]])
                    .dropna().to_numpy())
        gaps = np.diff(v)
        noise = gaps <= 1e-12
        real_gaps = gaps[(gaps > 0) & ~noise]
        meaningful = 1 + int(((gaps > 0) & ~noise).sum())   # groups of values equal up to noise
        assert len(np.unique(np.round(v, TIE_DECIMALS))) == meaningful, m.column
        # The closest genuinely different values are > 10x the rounding step apart.
        assert real_gaps.min() > 10 * 10.0 ** -TIE_DECIMALS, (m.column, real_gaps.min())


def test_real_values_sit_far_from_rounding_boundaries(real):
    """A 1-ULP nudge can only change a rounded value if it sits on a .5 boundary."""
    _, pool, _, cand = real
    for m in RANKED:
        v = pd.concat([pool[f"{m.column}_adj"], cand[f"{m.column}_adj"]]).dropna().to_numpy()
        scaled = v * 10.0 ** TIE_DECIMALS
        margin = np.abs(scaled - np.floor(scaled) - 0.5).min()
        assert margin > 100 * np.spacing(np.abs(scaled)).max(), (m.column, margin)


def test_candidates_tie_exactly_with_their_own_pool_copy(real):
    ref, pool, cands, cand = real
    pool = pool.assign(player_id=pool["player_id"].astype(str)).set_index("player_id")
    cand = cand.assign(player_id=cand["player_id"].astype(str)).set_index("player_id")
    checked = 0
    for pid in cand.index.intersection(pool.index):
        if cand.loc[pid, "role_group"] != pool.loc[pid, "role_group"]:
            continue            # a role-group override puts him in another comparison group
        for m in RANKED:
            a, p = cand.loc[pid, f"{m.column}_adj"], pool.loc[pid, f"{m.column}_adj"]
            if pd.isna(a) or round(a, TIE_DECIMALS) != round(p, TIE_DECIMALS):
                continue
            assert cand.loc[pid, f"{m.column}_pctl"] == pool.loc[pid, f"{m.column}_pctl"], \
                (pid, m.column)
            checked += 1
    assert checked >= 17 * len(RANKED)


# ------------------------------------------------------------ 1-ULP regression
@pytest.mark.parametrize("direction,which", [(np.inf, "candidates"), (-np.inf, "candidates"),
                                             (np.inf, "all"), (-np.inf, "all")])
def test_one_ulp_perturbation_leaves_every_v1_output_unchanged(monkeypatch, direction, which):
    """Reproduces the Mac failure: nudge adjusted values by one ULP (only in the small
    candidate/roster runs, or everywhere) and require the golden outputs exactly."""
    original = fe.shrink_toward_mean

    def nudged(values, sample, prior_mean, k):
        out = original(values, sample, prior_mean, k)
        if which == "all" or len(out) < 100:
            out = pd.Series(np.nextafter(out.to_numpy(dtype=float), direction), index=out.index)
        return out
    monkeypatch.setattr(fe, "shrink_toward_mean", nudged)
    fresh = build_baseline()
    problems = [p for name in TABLES for p in table_differences(name, fresh[name],
                                                                load_fixture(name))]
    assert not problems, "\n".join(problems)
