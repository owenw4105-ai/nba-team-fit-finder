"""Turn raw stats into comparable 0-100 metric scores.

Pipeline per metric:
    1. Regress the raw stat toward the reference-pool average in proportion to
       sample size (simple shrinkage) so 400 good minutes don't look like 2,400.
    2. Convert to a percentile against a *reference pool*, optionally within the
       player's position group.

The reference pool defaults to the candidate list itself. That is a known
limitation of milestone 1: "80th percentile among 15 candidates" is not
"80th percentile in the NBA". Passing a league-wide reference dataframe fixes
it without changing any other code.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import (LOW_SAMPLE_MINUTES, METRICS, MIN_GROUP_SIZE, USAGE_BAND,
                        USAGE_PENALTY_PER_POINT, Metric)

# Values are rounded to this many decimals before ranking, so two values that are equal
# in exact arithmetic always tie, on every computer. Without it, a candidate (who is also
# in the reference pool) could rank just above or below his own pool copy depending on
# last-digit floating-point differences between machines. Metric values are at most a few
# hundred in size (rates, percentages, per-100 counts), so 9 decimals is far finer than
# any meaningful difference; tests/test_tie_determinism.py checks that on the real data.
TIE_DECIMALS = 9


def shrink_toward_mean(values: pd.Series, sample: pd.Series,
                       prior_mean: float | pd.Series, k: float) -> pd.Series:
    """Regress values toward ``prior_mean`` based on sample size.

    shrunk = (value * n + prior_mean * k) / (n + k)

    With n == k the result is halfway between the observed value and the prior.
    Missing values stay missing. If the sample size itself is missing we can't
    judge reliability, so the raw value is kept unchanged.
    """
    values = pd.to_numeric(values, errors="coerce").astype(float)
    n = pd.to_numeric(sample, errors="coerce").astype(float).clip(lower=0)
    if k <= 0:
        return values
    prior = (prior_mean.astype(float) if isinstance(prior_mean, pd.Series)
             else pd.Series(float(prior_mean), index=values.index))
    shrunk = (values * n + prior * k) / (n + k)
    return shrunk.where(n.notna() & prior.notna(), values)


def usage_band_fit(usage: pd.Series, band: tuple[float, float] = USAGE_BAND,
                   penalty_per_point: float = USAGE_PENALTY_PER_POINT) -> pd.Series:
    """Score 0-100 for how well a usage rate fits a complementary role.

    100 inside the band; loses ``penalty_per_point`` for each usage point outside it.
    """
    usage = pd.to_numeric(usage, errors="coerce").astype(float)
    low, high = band
    distance = (low - usage).clip(lower=0) + (usage - high).clip(lower=0)
    return (100 - distance * penalty_per_point).clip(lower=0, upper=100)


def percentile_rank(values: pd.Series, reference: pd.Series,
                    higher_is_better: bool = True) -> pd.Series:
    """Percentile (0-100) of each value within a reference distribution.

    Uses the "mid-rank" definition: share of the reference strictly worse,
    plus half of the ties. So the median of a pool scores ~50 and the best
    value in a pool of n scores 100 - 50/n rather than a flat 100.

    Values and reference are rounded to ``TIE_DECIMALS`` first, so ties don't depend
    on last-digit floating-point noise.
    """
    values = pd.to_numeric(values, errors="coerce").astype(float).round(TIE_DECIMALS)
    ref = pd.to_numeric(reference, errors="coerce").dropna().to_numpy(dtype=float)
    ref = np.round(ref, TIE_DECIMALS)
    if ref.size == 0:
        return pd.Series(np.nan, index=values.index)
    if not higher_is_better:
        values, ref = -values, -ref

    ref_sorted = np.sort(ref)

    def _pct(v: float) -> float:
        if np.isnan(v):
            return np.nan
        below = np.searchsorted(ref_sorted, v, side="left")
        at_or_below = np.searchsorted(ref_sorted, v, side="right")
        return 100.0 * (below + 0.5 * (at_or_below - below)) / ref_sorted.size

    return values.map(_pct)


def grouped_percentile(df: pd.DataFrame, reference: pd.DataFrame, column: str,
                       higher_is_better: bool = True, use_groups: bool = True,
                       group_col: str = "role_group",
                       min_group_size: int = MIN_GROUP_SIZE) -> tuple[pd.Series, pd.Series]:
    """Percentiles within the player's position group, with a fallback.

    Returns (percentiles, comparison_group_label). If a group has fewer than
    ``min_group_size`` non-missing reference values, the whole pool is used.
    """
    pct = pd.Series(np.nan, index=df.index)
    basis = pd.Series("all", index=df.index, dtype="object")
    if not use_groups or group_col not in df.columns:
        return percentile_rank(df[column], reference[column], higher_is_better), basis

    for group, rows in df.groupby(group_col, dropna=False):
        ref_group = reference.loc[reference[group_col] == group, column].dropna()
        if len(ref_group) >= min_group_size:
            pct.loc[rows.index] = percentile_rank(rows[column], ref_group, higher_is_better)
            basis.loc[rows.index] = str(group)
        else:
            pct.loc[rows.index] = percentile_rank(rows[column], reference[column],
                                                  higher_is_better)
    return pct, basis


def group_prior(frame: pd.DataFrame, reference: pd.DataFrame, column: str,
                use_groups: bool, group_col: str = "role_group",
                min_group_size: int = MIN_GROUP_SIZE) -> pd.Series:
    """Prior mean for shrinkage, per row.

    When comparing within position groups, a wing should be regressed toward the
    average *wing*, not toward a pool that includes centers — otherwise a
    small-sample wing's rebounding gets dragged up toward big-man levels.
    """
    overall = pd.to_numeric(reference[column], errors="coerce").mean()
    prior = pd.Series(overall, index=frame.index, dtype=float)
    if not use_groups or group_col not in frame.columns:
        return prior
    ref_vals = pd.to_numeric(reference[column], errors="coerce")
    for group, rows in frame.groupby(group_col, dropna=False):
        g = ref_vals[reference[group_col] == group].dropna()
        if len(g) >= min_group_size:
            prior.loc[rows.index] = g.mean()
    return prior


def _adjusted(frame: pd.DataFrame, metric: Metric,
              prior_mean: float | pd.Series) -> pd.Series:
    if metric.shrink_by and metric.shrink_by in frame.columns:
        return shrink_toward_mean(frame[metric.column], frame[metric.shrink_by],
                                  prior_mean, metric.shrink_k)
    return pd.to_numeric(frame[metric.column], errors="coerce").astype(float)


def build_features(df: pd.DataFrame, reference: pd.DataFrame | None = None,
                   use_groups: bool = True, metrics: list[Metric] = METRICS,
                   min_group_size: int = MIN_GROUP_SIZE) -> pd.DataFrame:
    """Add adjusted values and 0-100 percentile scores for every metric.

    New columns, per metric ``m``:
        ``m_adj``  – sample-size-adjusted value (or the raw value if not shrunk)
        ``m_pctl`` – 0-100 score used by the fit model
        ``m_basis`` – which comparison group the percentile came from
    Plus ``usage_fit`` and a boolean ``low_sample`` flag.
    """
    out = df.copy()
    ref = (df if reference is None else reference).copy()

    out["usage_fit"] = usage_band_fit(out["usg_pct"])
    ref["usage_fit"] = usage_band_fit(ref["usg_pct"])
    out["low_sample"] = pd.to_numeric(out["minutes"], errors="coerce") < LOW_SAMPLE_MINUTES

    for m in metrics:
        if m.column not in out.columns:
            out[f"{m.column}_adj"] = np.nan
            out[f"{m.column}_pctl"] = np.nan
            out[f"{m.column}_basis"] = "missing"
            continue
        if m.pre_scaled:
            out[f"{m.column}_adj"] = out[m.column]
            out[f"{m.column}_pctl"] = out[m.column]
            out[f"{m.column}_basis"] = "pre-scaled"
            continue
        out_prior = group_prior(out, ref, m.column, use_groups, min_group_size=min_group_size)
        ref_prior = group_prior(ref, ref, m.column, use_groups, min_group_size=min_group_size)
        out[f"{m.column}_adj"] = _adjusted(out, m, out_prior)
        ref_adj = ref.assign(**{m.column: _adjusted(ref, m, ref_prior)})
        pct, basis = grouped_percentile(
            out.assign(**{m.column: out[f"{m.column}_adj"]}), ref_adj, m.column,
            m.higher_is_better, use_groups, min_group_size=min_group_size)
        out[f"{m.column}_pctl"] = pct
        out[f"{m.column}_basis"] = basis.where(pct.notna(), "missing")
    return out
