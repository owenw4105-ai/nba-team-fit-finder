import pandas as pd
import pytest

from src.acquisition import (PLAUSIBLE, UNCERTAIN, UNLIKELY, assess_all,
                             classify_acquisition)


@pytest.mark.parametrize("conf,cost,expected", [
    ("unknown", "low", UNCERTAIN),
    ("low", "low", UNLIKELY),
    ("high", "low", PLAUSIBLE),
    ("high", "medium", PLAUSIBLE),
    ("high", "high", UNCERTAIN),
    ("high", "unknown", UNCERTAIN),
    ("medium", "low", PLAUSIBLE),
    ("medium", "medium", UNCERTAIN),
])
def test_classification_rules(conf, cost, expected):
    a = classify_acquisition({"availability_confidence": conf, "asset_cost_category": cost})
    assert a.category == expected
    assert a.reasons  # every classification is explained


def test_missing_fields_default_to_uncertain():
    a = classify_acquisition({"availability_confidence": None, "asset_cost_category": float("nan")})
    assert a.category == UNCERTAIN


def test_cap_review_always_required_in_milestone_1():
    a = classify_acquisition({"availability_confidence": "high", "asset_cost_category": "low",
                              "status_verified": True})
    assert a.requires_cap_review
    assert any("requires review" in r for r in a.reasons)


def test_unverified_status_is_called_out():
    a = classify_acquisition({"availability_confidence": "high", "asset_cost_category": "low",
                              "status_verified": False})
    assert any("NOT verified" in r for r in a.reasons)


def test_assess_all_adds_columns():
    df = pd.DataFrame([{"availability_confidence": "low", "asset_cost_category": "low"}])
    out = assess_all(df)
    assert out.loc[0, "acq_category"] == UNLIKELY
    assert out.loc[0, "requires_cap_review"]


def test_health_note_downgrades_plausible():
    a = classify_acquisition({"availability_confidence": "high", "asset_cost_category": "low",
                              "health_note": "Torn Achilles, likely out most of the season"})
    assert a.category == UNCERTAIN
    assert any("Health" in r for r in a.reasons)


def test_blank_health_note_changes_nothing():
    a = classify_acquisition({"availability_confidence": "high", "asset_cost_category": "low",
                              "health_note": "  "})
    assert a.category == PLAUSIBLE
