"""Glue layer: run the pipeline and turn scores into plain-English explanations.

The UI calls only these functions, so all logic stays testable without Streamlit.
"""
from __future__ import annotations

import pandas as pd

from src.acquisition import assess_all
from src.config import (COMPONENT_LABELS, COMPONENTS, METRICS, STRENGTH_THRESHOLD,
                        WEAKNESS_THRESHOLD)
from src.feature_engineering import build_features
from src.fit_model import normalize_weights, score_candidates


def run_pipeline(df: pd.DataFrame, weights: dict[str, float], use_groups: bool = True,
                 reference: pd.DataFrame | None = None) -> pd.DataFrame:
    """Features → fit scores → acquisition assessment, sorted by fit score."""
    features = build_features(df, reference=reference, use_groups=use_groups)
    scored = score_candidates(features, weights)
    return assess_all(scored)


def rank_changes(current: pd.DataFrame, baseline: pd.DataFrame) -> pd.Series:
    """Positive = player moved UP versus the baseline weighting."""
    base = baseline.set_index("player_id")["fit_rank"]
    cur = current.set_index("player_id")["fit_rank"]
    delta = (base - cur).reindex(current["player_id"])
    delta.index = current.index
    return delta


def strengths_and_weaknesses(row: pd.Series) -> tuple[list[str], list[str]]:
    """Components at/above the strength threshold and at/below the weakness one."""
    strengths = [COMPONENT_LABELS[c] for c in COMPONENTS
                 if pd.notna(row.get(c)) and row[c] >= STRENGTH_THRESHOLD]
    weaknesses = [COMPONENT_LABELS[c] for c in COMPONENTS
                  if pd.notna(row.get(c)) and row[c] <= WEAKNESS_THRESHOLD]
    return strengths, weaknesses


def explain_player(row: pd.Series, weights: dict[str, float]) -> dict:
    """Structured explanation for the player-detail view."""
    w = normalize_weights({c: weights.get(c, 0.0) for c in COMPONENTS})
    strengths, weaknesses = strengths_and_weaknesses(row)

    contribs = sorted(((COMPONENT_LABELS[c], row.get(f"contrib_{c}", 0.0)) for c in COMPONENTS),
                      key=lambda t: t[1], reverse=True)
    top_driver = contribs[0][0]

    # Needs addressed = components the user weights at least moderately (>= 15%)
    # where the player scores well.
    needs = [COMPONENT_LABELS[c] for c in COMPONENTS
             if w[c] >= 0.15 and pd.notna(row.get(c)) and row[c] >= 60]

    summary = (f"Fit score {row['fit_score']:.1f}/100 under the current priorities, "
               f"driven most by {top_driver.lower()}.")

    conditions = []
    for c in COMPONENTS:
        if pd.notna(row.get(c)) and row[c] <= WEAKNESS_THRESHOLD and w[c] >= 0.15:
            conditions.append(f"OKC can cover for his {COMPONENT_LABELS[c].lower()} "
                              f"({row[c]:.0f}th pct.), which you weight at {w[c]:.0%}.")
    if bool(row.get("low_sample")):
        conditions.append("His small-sample production is real — it has been regressed, "
                          "but the uncertainty is still large.")
    if row.get("fit_coverage", 1) < 0.999:
        conditions.append("The missing data doesn't hide a weakness (some components "
                          "were scored without full inputs).")
    if not str(row.get("status_verified")).lower() in {"true", "1", "yes"}:
        conditions.append("His contract and availability are confirmed from a current source.")
    conditions.append("A legal trade or signing structure exists under the current CBA "
                      "(not yet checked by this app).")

    metric_rows = []
    for m in METRICS:
        metric_rows.append({
            "Component": COMPONENT_LABELS[m.component],
            "Metric": m.label,
            "Raw": row.get(m.column),
            "Adjusted": row.get(f"{m.column}_adj"),
            "Score (0-100)": row.get(f"{m.column}_pctl"),
            "Compared against": row.get(f"{m.column}_basis"),
            "Evidence type": m.evidence,
            "Caveat": m.note,
        })

    return {
        "summary": summary,
        "strengths": strengths,
        "weaknesses": weaknesses,
        "needs_addressed": needs,
        "contributions": contribs,
        "conditions": conditions,
        "metrics": pd.DataFrame(metric_rows),
    }
