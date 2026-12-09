"""h7k acceptance checks on the committed league data (ChatGPT review, 2026-12-08). Offline;
skipped when the league files haven't been built."""
import inspect

import numpy as np
import pandas as pd
import pytest

from src import backtest, coverage as cv, package_fit as pf, rotation as rot
from src.data_ingestion import PROCESSED_DIR
from src.trade_finder import outgoing_names

SEASON = "2026-27"
NEEDED = [f"coverage_{SEASON}.csv", f"league_targets_{SEASON}.csv",
          f"role_scores_{SEASON}.csv", f"salaries_{SEASON}.csv"]
ready = all((PROCESSED_DIR / n).exists() for n in NEEDED)
pytestmark = pytest.mark.skipif(not ready, reason="league files not built")


@pytest.fixture(scope="module")
def league():
    from src import league_targets as lt
    d = lt.load_inputs(SEASON, "2025-26")
    tables = lt.team_tables(d, SEASON)
    return d, lt.team_views(d, tables)


def test_every_baseline_is_240(league):
    _, views = league
    assert len(views) == 30
    for slug, v in views.items():
        total = v.base.sum()
        at_cap = np.all(v.base[v.base > 0] >= rot.caps(v.raw)[v.base > 0] - 1e-9)
        assert abs(total - 240) < 1e-6 or (total < 240 and at_cap), slug
        assert (v.base >= -1e-9).all()


def test_dashboard_coverage_matches_the_cards_before(league):
    """The Team page's thin spots and a card's 'before' are the same numbers."""
    d, views = league
    cov = d["coverage"]
    now = cov[cov["horizon"] == "now"].set_index(["team_slug", "family"])["coverage"]
    for slug, v in views.items():
        for f, x in zip(pf.FAMILY_ORDER, v.before):
            assert abs(now[(slug, f)] - x) < 0.051, (slug, f)    # file rounds to 0.1


def test_post_trade_rotations_on_real_packages(league):
    d, views = league
    t = pd.read_csv(PROCESSED_DIR / f"league_targets_{SEASON}.csv")
    sample = t.sort_values("score", ascending=False).groupby("buyer").head(5)
    for _, r in sample.iterrows():
        buyer, seller = views[r["buyer"]], views.get(r["team_slug"])
        sent = outgoing_names(r.get("send_out")) + outgoing_names(r.get("waive"))
        arr = pf.target_arrival(buyer, r, seller)
        m, m_in, _ = pf.scenario(buyer, sent, [arr])
        gone = [buyer.index[n] for n in sent if n in buyer.index]
        assert (m >= -1e-9).all() and (m_in >= -1e-9).all()
        assert np.allclose(m[gone], 0)                            # departed players: 0
        assert (m_in <= rot.caps(np.array([arr[2]])) + 1e-9).all()  # arrival limits
        assert m.sum() + m_in.sum() <= min(240, buyer.base.sum()) + 1e-6
        if seller is not None:
            leaving = [r["player_name"]] + outgoing_names(r.get("other_waive"))
            ms, ms_in, _ = pf.scenario(seller, leaving, pf.departures(buyer, sent))
            assert ms.sum() + ms_in.sum() <= min(240, seller.base.sum()) + 1e-6


def test_backtest_keeps_the_trim_it_was_run_with():
    src = inspect.getsource(backtest.needs_feb4)
    assert "team_minutes_h7c" in src
