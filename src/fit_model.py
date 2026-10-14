"""Transparent weighted fit score.

    metric percentiles  ──(weighted mean within component)──▶  component scores (0-100)
    component scores    ──(team-priority weights)───────────▶  fit score (0-100)

The fit score answers "how well does this player's statistical profile match
the needs we said we care about?" It is NOT an estimate of wins added and it
deliberately ignores player quality, salary and availability, which are
tracked separately.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import COMPONENTS, METRICS, Metric


def normalize_weights(weights: dict[str, float]) -> dict[str, float]:
    """Scale non-negative weights so they sum to 1.

    Weights of (30, 20) and (3, 2) give identical scores — only ratios matter.
    """
    if any(w < 0 for w in weights.values()):
        raise ValueError("Weights must be non-negative.")
    total = float(sum(weights.values()))
    if total <= 0:
        raise ValueError("At least one weight must be positive.")
    return {k: float(v) / total for k, v in weights.items()}


def component_scores(features: pd.DataFrame,
                     metrics: list[Metric] = METRICS) -> pd.DataFrame:
    """Weighted mean of metric percentiles within each component.

    Missing metrics are skipped and the remaining weights re-normalized.
    ``<component>_coverage`` records the share of metric weight that was
    actually available (1.0 = complete data).
    """
    out = pd.DataFrame(index=features.index)
    for comp in COMPONENTS:
        comp_metrics = [m for m in metrics if m.component == comp]
        num = pd.Series(0.0, index=features.index)
        den = pd.Series(0.0, index=features.index)
        total_w = sum(m.weight for m in comp_metrics)
        for m in comp_metrics:
            col = f"{m.column}_pctl"
            if col not in features.columns:
                continue
            vals = features[col].astype(float)
            present = vals.notna()
            num = num + vals.fillna(0) * m.weight
            den = den + present * m.weight
        out[comp] = (num / den).where(den > 0, np.nan)
        out[f"{comp}_coverage"] = den / total_w if total_w else 0.0
    return out


def fit_scores(components: pd.DataFrame, weights: dict[str, float]) -> pd.DataFrame:
    """Combine component scores using normalized team-priority weights.

    Returns ``fit_score``, per-component ``contrib_<component>`` (points each
    component adds; they sum to the fit score) and ``fit_coverage``.

    A missing component is dropped and the other weights re-normalized for that
    player, so he isn't scored as if he were 0 at it. ``fit_coverage`` < 1
    flags that this happened, because it can flatter a player whose missing
    component might have been a weakness.
    """
    w = normalize_weights({c: weights.get(c, 0.0) for c in COMPONENTS})
    out = pd.DataFrame(index=components.index)
    available_w = pd.Series(0.0, index=components.index)
    for c in COMPONENTS:
        available_w = available_w + components[c].notna() * w[c]

    for c in COMPONENTS:
        share = (w[c] / available_w).where(available_w > 0, np.nan)
        out[f"contrib_{c}"] = (components[c] * share).fillna(0.0)
    out["fit_score"] = out[[f"contrib_{c}" for c in COMPONENTS]].sum(axis=1)
    out.loc[available_w == 0, "fit_score"] = np.nan
    # Coverage = share of total (metric-level) input weight that was observed.
    coverage = pd.Series(0.0, index=components.index)
    for c in COMPONENTS:
        cov_col = f"{c}_coverage"
        comp_cov = (components[cov_col] if cov_col in components.columns
                    else components[c].notna().astype(float))
        coverage = coverage + comp_cov * w[c]
    out["fit_coverage"] = coverage
    return out


def score_candidates(features: pd.DataFrame, weights: dict[str, float]) -> pd.DataFrame:
    """Full scoring: features → component scores → fit score and rank."""
    comps = component_scores(features)
    fits = fit_scores(comps, weights)
    result = pd.concat([features, comps, fits], axis=1)
    result["fit_rank"] = result["fit_score"].rank(ascending=False, method="min").astype("Int64")
    return result.sort_values("fit_score", ascending=False)
