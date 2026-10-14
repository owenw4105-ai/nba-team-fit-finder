"""Acquisition feasibility — kept completely separate from basketball fit.

Milestone 1 uses transparent, rule-based categories from manually entered
fields (availability confidence, asset-cost category, route). It does NOT yet
check salary matching, apron restrictions, trade eligibility dates or
exceptions, so every assessment carries ``requires_cap_review = True`` until
those rules are implemented against a verified, dated cap snapshot.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

PLAUSIBLE, UNCERTAIN, UNLIKELY = "plausible", "uncertain", "unlikely"

CAP_REVIEW_NOTE = ("Salary-matching, apron and trade-eligibility rules not yet "
                   "checked — legality requires review.")


@dataclass
class AcquisitionAssessment:
    category: str
    reasons: list[str] = field(default_factory=list)
    requires_cap_review: bool = True


def _clean(value) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)) or value is pd.NA:
        return "unknown"
    return str(value).strip().lower() or "unknown"


def classify_acquisition(row: pd.Series | dict) -> AcquisitionAssessment:
    """Classify one candidate as plausible / uncertain / unlikely, with reasons.

    Rules (deliberately simple and readable):
      * no availability evidence ("unknown")      → uncertain
      * low availability confidence               → unlikely
      * high confidence + low/medium asset cost   → plausible
      * high confidence + high/unknown asset cost → uncertain
      * medium confidence + low asset cost        → plausible
      * medium confidence otherwise               → uncertain
    A health note downgrades "plausible" to "uncertain".
    Unverified status never upgrades a category, but is always called out.
    """
    conf = _clean(row.get("availability_confidence"))
    cost = _clean(row.get("asset_cost_category"))
    route = _clean(row.get("acquisition_route"))
    verified = str(row.get("status_verified")).strip().lower() in {"true", "1", "yes"}
    reasons: list[str] = []

    if conf == "unknown":
        category = UNCERTAIN
        reasons.append("No evidence about whether the player is obtainable.")
    elif conf == "low":
        category = UNLIKELY
        reasons.append("Availability evidence points against a deal.")
    elif conf == "high":
        if cost in {"low", "medium"}:
            category = PLAUSIBLE
            reasons.append(f"Strong availability signal and a {cost} estimated asset cost.")
        else:
            category = UNCERTAIN
            reasons.append(f"Available, but the asset cost is {cost}.")
    else:  # medium
        if cost == "low":
            category = PLAUSIBLE
            reasons.append("Moderate availability signal and a low estimated asset cost.")
        else:
            category = UNCERTAIN
            reasons.append(f"Only moderate availability signal; asset cost is {cost}.")

    health = row.get("health_note")
    if isinstance(health, str) and health.strip():
        if category == PLAUSIBLE:
            category = UNCERTAIN
        reasons.append(f"Health: {health.strip()} — an availability signal doesn't make him "
                       "useful this season.")

    if route == "free_agent":
        reasons.append("Free-agent route: depends on OKC's cap room/exceptions, not trade assets.")
    elif route == "trade":
        reasons.append("Trade route: needs outgoing salary and assets that work for both teams.")

    if not verified:
        reasons.append("Status NOT verified against a current, dated source.")
    reasons.append(CAP_REVIEW_NOTE)
    return AcquisitionAssessment(category=category, reasons=reasons, requires_cap_review=True)


def assess_all(df: pd.DataFrame) -> pd.DataFrame:
    """Add ``acq_category``, ``acq_reasons`` and ``requires_cap_review`` columns."""
    assessments = [classify_acquisition(row) for _, row in df.iterrows()]
    out = df.copy()
    out["acq_category"] = [a.category for a in assessments]
    out["acq_reasons"] = [a.reasons for a in assessments]
    out["requires_cap_review"] = [a.requires_cap_review for a in assessments]
    return out
