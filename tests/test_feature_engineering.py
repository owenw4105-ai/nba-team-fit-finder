import numpy as np
import pandas as pd
import pytest

from src.feature_engineering import (build_features, percentile_rank, shrink_toward_mean,
                                     usage_band_fit)


# ---------------------------------------------------------------- percentiles
def test_percentile_midrank_and_bounds():
    ref = pd.Series([1, 2, 3, 4])
    pct = percentile_rank(pd.Series([1, 4, 2.5, 100, -5]), ref)
    assert pct.tolist() == pytest.approx([12.5, 87.5, 50.0, 100.0, 0.0])


def test_percentile_lower_is_better_inverts():
    ref = pd.Series([5, 10, 15])
    hi = percentile_rank(pd.Series([5.0]), ref, higher_is_better=True).iloc[0]
    lo = percentile_rank(pd.Series([5.0]), ref, higher_is_better=False).iloc[0]
    assert lo > hi


def test_percentile_handles_missing_and_ties():
    ref = pd.Series([1, 1, 1, np.nan])
    pct = percentile_rank(pd.Series([1.0, np.nan]), ref)
    assert pct.iloc[0] == pytest.approx(50.0)
    assert np.isnan(pct.iloc[1])


def test_percentile_empty_reference_is_nan():
    assert percentile_rank(pd.Series([1.0]), pd.Series([], dtype=float)).isna().all()


# ---------------------------------------------------------------- shrinkage
def test_shrinkage_halfway_when_n_equals_k():
    out = shrink_toward_mean(pd.Series([0.50]), pd.Series([300]), prior_mean=0.35, k=300)
    assert out.iloc[0] == pytest.approx(0.425)


def test_shrinkage_large_sample_barely_moves():
    out = shrink_toward_mean(pd.Series([0.40]), pd.Series([100_000]), 0.35, 300)
    assert out.iloc[0] == pytest.approx(0.40, abs=1e-3)


def test_shrinkage_keeps_missing_values_and_unknown_samples():
    out = shrink_toward_mean(pd.Series([np.nan, 0.40]), pd.Series([100, np.nan]), 0.35, 300)
    assert np.isnan(out.iloc[0])
    assert out.iloc[1] == pytest.approx(0.40)


# ---------------------------------------------------------------- usage band
def test_usage_band_fit():
    out = usage_band_fit(pd.Series([18, 16, 25, 40, np.nan]), band=(16, 22), penalty_per_point=10)
    assert out.iloc[:4].tolist() == [100, 100, 70, 0]
    assert np.isnan(out.iloc[4])


# ---------------------------------------------------------------- build_features
def _pool():
    rows = []
    for g, drb in [("wing", 11.0), ("big", 24.0)]:
        for i in range(5):
            rows.append({"player_id": f"{g}{i}", "role_group": g, "minutes": 2000,
                         "usg_pct": 18, "drb_pct": drb + i})
    return pd.DataFrame(rows)


def test_group_percentiles_compare_within_position():
    df = _pool()
    grouped = build_features(df, use_groups=True)
    pooled = build_features(df, use_groups=False)
    best_wing = grouped.loc[df["player_id"] == "wing4", "drb_pct_pctl"].iloc[0]
    assert best_wing == pytest.approx(90.0)              # best of the wings
    assert pooled.loc[df["player_id"] == "wing4", "drb_pct_pctl"].iloc[0] < 50


def test_small_group_falls_back_to_whole_pool():
    df = _pool()
    df.loc[0, "role_group"] = "guard"                    # a group of one
    out = build_features(df, use_groups=True)
    assert out.loc[0, "drb_pct_basis"] == "all"


def test_low_sample_flag():
    df = _pool()
    df.loc[0, "minutes"] = 300
    assert bool(build_features(df)["low_sample"].iloc[0])
