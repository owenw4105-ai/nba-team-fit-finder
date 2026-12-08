"""h7c backtest helpers (src/backtest.py, src/backtest_ingestion.py). Offline, synthetic."""
import json

import numpy as np
import pandas as pd
import pytest

from src import backtest as bt
from src import backtest_ingestion as bi
from src import role_scores as rsm


def test_every_request_stops_at_feb_4():
    specs = bi.request_specs()
    assert set(specs) == set(bi.TABLES) and len(specs) == 4
    for _, kw in specs.values():
        assert kw["date_to_nullable"] == "02/04/2026" and kw["season"] == "2025-26"


def test_build_refuses_a_download_without_the_cutoff(tmp_path):
    (tmp_path / bi.MANIFEST).write_text(json.dumps({"date_to": None, "retrieved_date": "x"}))
    with pytest.raises(SystemExit):
        bi.build(tmp_path)


def test_hits_and_shuffle():
    buyers = ["A", "B", "C", "D"]
    players = [{"shooting"}, {"rim_protection"}, set(), {"creation"}]
    wanted = {"A": {"shooting"}, "B": {"rim_protection"}, "D": {"shooting"}}
    assert bt.hits(buyers, players, wanted) == 2
    obs, sims, p = bt.shuffle_test(buyers, players, wanted, n=200)
    assert obs == 2 and len(sims) == 200 and 0 < p <= 1
    assert sims.max() <= 3                           # never more than the possible matches
    again = bt.shuffle_test(buyers, players, wanted, n=200)
    assert (again[1] == sims).all()                  # fixed seed


def test_strong_families_skip_excluded_and_weak():
    fs = pd.DataFrame({"shooting": [80.0], "point_of_attack": [90.0], "creation": [50.0],
                       "size": [0.0]}, index=[7])
    assert bt.strong_families(fs, 7) == {"shooting"}
    assert bt.strong_families(fs, 8) == set() and bt.strong_families(fs, np.nan) == set()


def test_pool_and_ranks():
    tables = pd.DataFrame({"team_slug": ["A", "B", "B", "C", "C"],
                           "nba_player_id": [1, 2, 3, 4, 5], "games": [30, 30, 5, 30, 30],
                           "mpg": [30.0, 25.0, 25.0, 9.0, 20.0],
                           "pie": [0.10, 0.12, 0.2, 0.2, 0.08]})
    pool = bt.pool_for(tables, "A")
    assert list(pool["nba_player_id"]) == [2, 5]     # own team, few games, low mpg out
    fs = pd.DataFrame({"shooting": [40.0, 90.0]}, index=[2, 5])
    r = bt.rank_pool(pool, fs, {"shooting": 20.0}).set_index("nba_player_id")
    assert r.loc[5, "rank_need"] == 1 and r.loc[2, "rank_need"] == 2
    assert r.loc[2, "rank_pie"] == 1                 # PIE alone prefers player 2
    r0 = bt.rank_pool(pool, fs, {}).set_index("nba_player_id")
    assert r0.loc[2, "rank_need"] == 1               # no needs: PIE decides


def test_summarize_ranks():
    t = pd.DataFrame({"in_pool": [True, True, False], "pool": [100, 100, np.nan],
                      "rank_need": [5, 60, np.nan], "rank_pie": [20, 30, np.nan]})
    s = bt.summarize_ranks(t)
    assert s["n"] == 2 and s["need"]["top10"] == 1 and s["pie"]["top25"] == 1
    assert s["chance"]["top10"] == pytest.approx(0.2)
    assert s["need_beats_pie"] == 1 and s["pie_beats_need"] == 1


def test_transition_exploration_restores_the_frozen_model():
    before = rsm.ROLES["creation"]
    with bt.creation_with_transition(0.1):
        does = rsm.ROLES["creation"][3]
        assert does["transition_share"] == 0.1 and sum(does.values()) == pytest.approx(1.0)
    assert rsm.ROLES["creation"] is before
    assert "transition_share" not in before[3]       # not part of the frozen model


def test_creation_audit_verdicts():
    cov = pd.DataFrame({"team_slug": ["A", "B", "C"], "family": "creation",
                        "tier": ["need", "need", "ok"], "league_rank": [30, 29, 3],
                        "coverage": [5.0, 6.0, 90.0]})
    fs = pd.DataFrame({"creation": [80.0, 80.0]}, index=[1, 2])
    acq = pd.DataFrame({"buyer": ["A", "C"], "player_id": [1, 2],
                        "player_name": ["X", "Y"]})
    a = bt.creation_audit(acq, cov, fs).set_index("team")
    assert a.loc["A", "verdict"] == "hit"
    assert a.loc["B", "verdict"] == "flagged, didn't buy one"
    assert a.loc["C", "verdict"] == "bought one, not flagged"


def test_rates_without_blocks_still_work():
    obs = rsm.rates_obs(pd.DataFrame({"player_id": [1], "minutes": [500.0],
                                      "usg_pct": [20.0]}))
    feats = set(pd.concat(obs)["feature"]) if obs else set()
    assert "usg_pct" in feats and "blk_36" not in feats


def test_explore_families_and_cut():
    from src import backtest_explore as ex
    assert ex._families("Shooting, Size (bigs)") == {"shooting", "size"}
    assert ex._families(float("nan")) == set() and ex._families("") == set()
    d = pd.DataFrame({"buyer": ["A", "B"], "player_fams": [{"shooting"}, set()],
                      "need_fams": [{"shooting"}, set()], "weak_fams": [{"shooting"}, set()],
                      "pool": [100, 100], "rank_need": [5, 50], "rank_pie": [30, 40]})
    text = "\n".join(ex.cut(d, "test"))
    assert "observed 1" in text and "top 25 need-fit 1, PIE 0" in text
    assert ex.cut(d.iloc[0:0], "empty") == ["  empty: no acquisitions"]


def test_about_page_reports_the_backtest():
    from src.about import about_text
    t = about_text("2026-12-07")
    assert "5 of 38" in t and "p = 0.62" in t and "where a rotation is thin" in t
