import numpy as np
import pandas as pd
import pytest

from src.config import COMPONENTS, METRICS, Metric
from src.fit_model import component_scores, fit_scores, normalize_weights


# ---------------------------------------------------------------- weights
def test_normalize_weights_sums_to_one():
    w = normalize_weights({"a": 30, "b": 20, "c": 50})
    assert sum(w.values()) == pytest.approx(1.0)
    assert w["a"] == pytest.approx(0.3)


def test_weight_scale_does_not_change_scores():
    comps = pd.DataFrame({c: [80.0, 40.0] for c in COMPONENTS})
    comps["shooting"] = [90.0, 10.0]
    small = {c: 1 for c in COMPONENTS}
    big = {c: 100 for c in COMPONENTS}
    assert np.allclose(fit_scores(comps, small)["fit_score"],
                       fit_scores(comps, big)["fit_score"])


@pytest.mark.parametrize("bad", [{"a": 0, "b": 0}, {"a": -1, "b": 2}])
def test_invalid_weights_raise(bad):
    with pytest.raises(ValueError):
        normalize_weights(bad)


# ---------------------------------------------------------------- fit score
def test_contributions_sum_to_fit_score():
    comps = pd.DataFrame({c: [10.0 * (i + 1)] for i, c in enumerate(COMPONENTS)})
    out = fit_scores(comps, {c: i + 1 for i, c in enumerate(COMPONENTS)})
    contrib = out[[f"contrib_{c}" for c in COMPONENTS]].sum(axis=1)
    assert contrib.iloc[0] == pytest.approx(out["fit_score"].iloc[0])


def test_single_weight_returns_that_component():
    comps = pd.DataFrame({c: [50.0] for c in COMPONENTS})
    comps["defense"] = [88.0]
    weights = {c: 0 for c in COMPONENTS} | {"defense": 1}
    assert fit_scores(comps, weights)["fit_score"].iloc[0] == pytest.approx(88.0)


def test_changing_weights_reorders_players():
    comps = pd.DataFrame({c: [50.0, 50.0] for c in COMPONENTS})
    comps["shooting"] = [95.0, 20.0]   # player 0 = shooter
    comps["defense"] = [20.0, 95.0]    # player 1 = defender
    shoot = fit_scores(comps, {c: 1 for c in COMPONENTS} | {"shooting": 10})
    defend = fit_scores(comps, {c: 1 for c in COMPONENTS} | {"defense": 10})
    assert shoot["fit_score"][0] > shoot["fit_score"][1]
    assert defend["fit_score"][1] > defend["fit_score"][0]


def test_missing_component_is_renormalized_not_zeroed():
    comps = pd.DataFrame({c: [60.0] for c in COMPONENTS})
    comps["rebounding"] = [np.nan]
    out = fit_scores(comps, {c: 1 for c in COMPONENTS})
    assert out["fit_score"].iloc[0] == pytest.approx(60.0)
    assert out["fit_coverage"].iloc[0] == pytest.approx(0.8)


def test_all_missing_gives_nan():
    comps = pd.DataFrame({c: [np.nan] for c in COMPONENTS})
    assert np.isnan(fit_scores(comps, {c: 1 for c in COMPONENTS})["fit_score"].iloc[0])


# ---------------------------------------------------------------- components
def test_component_score_weighted_mean_and_missing_metric():
    metrics = [Metric("a", "shooting", "A", weight=3.0),
               Metric("b", "shooting", "B", weight=1.0)]
    feats = pd.DataFrame({"a_pctl": [100.0, 100.0], "b_pctl": [0.0, np.nan]})
    out = component_scores(feats, metrics)
    assert out["shooting"].iloc[0] == pytest.approx(75.0)
    assert out["shooting"].iloc[1] == pytest.approx(100.0)   # b skipped
    assert out["shooting_coverage"].iloc[1] == pytest.approx(0.75)


def test_every_metric_targets_a_known_component():
    assert {m.component for m in METRICS} <= set(COMPONENTS)
    assert all(m.evidence in {"skill", "proxy"} for m in METRICS)
