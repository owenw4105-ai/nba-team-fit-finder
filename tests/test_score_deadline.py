"""Scoring script for the January 2027 freeze (src.score_deadline): synthetic trades,
plus the 2025-26 reproduction check when last season's files are present."""
import json

import numpy as np
import pandas as pd
import pytest

from src import deadline_moves as dm
from src import score_deadline as sd


# --- statistics -----------------------------------------------------------------------------

def test_corrected_monte_carlo_p():
    assert sd.mc_p([0, 1, 2], 2) == pytest.approx(2 / 4)          # b = 1
    assert sd.mc_p([0, 1, 2], 3) == pytest.approx(1 / 4)          # b = 0: never 0
    assert sd.mc_p([0, 1, 2], 0, upper=False) == pytest.approx(2 / 4)
    assert sd.mc_p([], 1) is None and sd.mc_p([1, 2], None) is None


def test_holm_and_verdicts():
    h = sd.holm({"P1": 0.01, "P2": 0.04, "P3": None})
    assert h == {"P1": pytest.approx(0.02), "P2": pytest.approx(0.04), "P3": None}
    assert sd.holm({"a": 0.03, "b": 0.02})["a"] == pytest.approx(0.04)   # monotone
    assert sd.verdict(2.0, 0.01, 0.99) == "Evidence of predictive skill"
    assert sd.verdict(2.0, 0.20, 0.80) == "Inconclusive"
    assert sd.verdict(0.0, 0.60, 0.50) == "No demonstrated advantage"
    assert sd.verdict(-3.0, 1.0, 0.01) == "Underperformed the benchmark"
    assert sd.verdict(None, None, None) == "Not defined"


def test_percentile_direction_and_small_pools():
    assert sd.percentile(1, 5) == 100 and sd.percentile(5, 5) == 0
    assert sd.percentile(3, 5) == 50
    assert np.isnan(sd.percentile(1, 1)) and np.isnan(sd.percentile(1, 0))


def test_auc_ties_and_undefined():
    assert sd.auc([0.1, 0.2, 0.9], [0, 0, 1]) == 1.0
    assert sd.auc([0.9, 0.2, 0.1], [0, 0, 1]) == 0.0
    assert sd.auc([0.5, 0.5], [0, 1]) == 0.5
    assert sd.auc([0.1, 0.2], [0, 0]) is None and sd.auc([0.1], [1]) is None


# --- synthetic league -----------------------------------------------------------------------

def _trades(rows):
    cols = ["trade_id", "trade_date", "from_team", "to_team", "asset_type", "player_name",
            "waived_after_trade", "announced_at"]
    return pd.DataFrame([dict(zip(cols, r)) for r in rows], columns=cols)


SNAP = pd.DataFrame({
    "player_id": [1, 2, 3, 4, 5, 6, 7, 8],
    "player_name": ["Ann Aa", "Bo Bb", "Cy Cc", "Nikola Vučević", "Ed Ee", "Fy Ff", "Gus Gg",
                    "Hal Hh"],
    "team": ["SEL", "SEL", "MID", "SEL", "BUY", "BUY", "MID", "BUY"],
    "games": [30, 30, 5, 30, 30, 0, 30, 30],
    "mpg": [25.0, 12.0, 20.0, 30.0, 18.0, 0.0, 22.0, 10.0]})

TRADES = _trades([
    ("T1", "2027-01-20", "SEL", "BUY", "player", "Ann Aa", "no", None),
    ("T1", "2027-01-20", "SEL", "BUY", "player", "Nikola Vucevic", "no", None),   # accents
    ("T1", "2027-01-20", "BUY", "SEL", "player", "Ed Ee", "no", None),
    ("T2", "2027-02-11", "SEL", "MID", "player", "Bo Bb", "no", None),            # 12 mpg
    ("T3", "2027-01-15", "MID", "BUY", "player", "Cy Cc", "no",
     "2027-01-15T02:00:00Z"),                                                    # 5 games
    ("T4", "2027-02-01", "MID", "BUY", "player", "Gus Gg", "yes", None),          # waived
    ("T5", "2027-02-05", "BUY", "SEL", "player", "Ann Aa", "no", None),           # 2nd move
    ("T0", "2027-01-14", "MID", "SEL", "player", "Hal Hh", "no", None),           # before
])
META = {"season": "2026-27", "published_at": "2027-01-15T12:00:00Z",
        "window_start": "2027-01-15", "window_end": "2027-02-11", "scoring_date": "2027-02-25"}


def test_acquisition_rules():
    t = sd.window(TRADES, META["window_start"], META["window_end"])
    assert "T0" not in set(t["trade_id"])                         # before the window
    a = sd.acquisitions(t, SNAP).set_index(["trade_id", "buyer", "player_name"])
    assert a.loc[("T1", "BUY", "Ann Aa"), "real"] and a.loc[("T1", "BUY", "Ann Aa"), "scored"]
    assert a.loc[("T1", "BUY", "Nikola Vucevic"), "real"]          # accent-free key
    assert not a.loc[("T2", "MID", "Bo Bb"), "real"]               # under 15 mpg
    assert a.loc[("T3", "BUY", "Cy Cc"), "real"] and not a.loc[("T3", "BUY", "Cy Cc"), "scored"]
    assert not a.loc[("T4", "BUY", "Gus Gg"), "real"]              # waived after the trade
    assert a.loc[("T5", "SEL", "Ann Aa"), "real"]                  # each receiving team
    exact = sd.acquisitions(t, SNAP, exact_names=True).set_index(
        ["trade_id", "buyer", "player_name"])
    assert not exact.loc[("T1", "BUY", "Nikola Vucevic"), "real"]  # h7c's matching


def test_publication_sensitivity_flags_early_trades():
    t = sd.window(TRADES, META["window_start"], META["window_end"])
    assert sd.announced_early(t, META["published_at"]) == {"T3"}
    assert sd.announced_early(t.drop(columns="announced_at"), META["published_at"]) == set()
    assert sd.announced_early(t, None) == set()


def test_p1_grouping_preserves_groups_and_zero_hits():
    acq = pd.DataFrame({"trade_id": ["T1", "T1", "T2"], "buyer": ["BUY", "BUY", "MID"],
                        "player_name": ["a", "b", "c"], "player_id": [1, 2, 3],
                        "scored": [True, True, True]})
    fam = pd.DataFrame({"player_id": [1, 2, 3], "shooting": [80, 80, 10],
                        "size": [10, 10, 90]})
    needs = pd.DataFrame({"team": ["BUY", "MID"], "family": ["shooting", "shooting"],
                          "tier": ["need", "ok"]})
    r = sd.p1(acq, needs, fam, n=200)
    assert r["hits"] == 2 and r["grouped"]["n_groups"] == 2 and r["grouped"]["hits"] == 1
    assert 0 < r["p"] <= 1
    none = sd.p1(acq, needs.assign(tier="ok"), fam, n=50)
    assert none["hits"] == 0 and none["p"] == 1.0                 # (B + 1) / (B + 1)
    assert none["ratio"] is None and "undefined" in none["ratio_note"]
    assert not sd.p1(acq.assign(scored=False), needs, fam)["defined"]
    missing = sd.p1(acq.assign(player_id=[1, 2, 99]), needs, fam, n=20)
    assert missing["n"] == 3                                       # no scores: a miss


def test_p1_is_reproducible():
    acq = pd.DataFrame({"trade_id": list("ABCD"), "buyer": list("WXYZ"),
                        "player_name": list("abcd"), "player_id": [1, 2, 3, 4],
                        "scored": [True] * 4})
    fam = pd.DataFrame({"player_id": [1, 2, 3, 4], "f": [80, 10, 80, 10]})
    needs = pd.DataFrame({"team": list("WXYZ"), "family": ["f"] * 4,
                          "tier": ["need", "ok", "need", "ok"]})
    a, b = sd.p1(acq, needs, fam, n=100), sd.p1(acq, needs, fam, n=100)
    assert a["p"] == b["p"] and a["hits"] == 2


def _pools():
    return pd.DataFrame({"buyer": ["BUY"] * 5 + ["SEL"],
                         "player_id": [1, 2, 3, 7, 4, 5],
                         "rank_need": [1, 2, 3, 4, 5, 1], "rank_pie": [5, 4, 3, 2, 1, 1]})


def test_p2_pools_of_one_missing_players_and_chance():
    acq = pd.DataFrame({"trade_id": ["T1", "T1", "T5", "T9"], "buyer": ["BUY", "BUY", "SEL", "BUY"],
                        "player_name": ["Ann", "Vuc", "Ed", "Zed"], "player_id": [1, 4, 5, 99],
                        "scored": [True, True, True, True]})
    ranks = sd.pool_ranks(acq, _pools())
    assert ranks.set_index("player_name").loc["Ed", "scorable"] == False  # noqa: E712 pool of 1
    r = sd.p2(ranks, n=500)
    assert r["n"] == 2 and r["pool_of_one"] == ["Ed"] and r["not_in_pool"] == ["Zed"]
    assert r["need"]["mean_pct"] == 50.0 and r["pie"]["mean_pct"] == 50.0
    assert r["chance"]["top10"] == 2.0                              # min(10, 5) / 5, twice
    assert r["need"]["grouped"]["n_groups"] == 1
    assert r["need"]["grouped"]["mean_best_pct"] == 100.0           # best of the group
    assert r["need_beats_pie"] == 1 and r["pie_beats_need"] == 1
    empty = sd.p2(sd.pool_ranks(acq.iloc[[2, 3]], _pools()), n=10)
    assert not empty["defined"] and "2+" in empty["reason"]


def test_p2_best_case_p_floor():
    pools = pd.DataFrame({"buyer": ["B"] * 100, "player_id": range(100),
                          "rank_need": range(1, 101), "rank_pie": range(1, 101)})
    acq = pd.DataFrame({"trade_id": ["T"], "buyer": ["B"], "player_name": ["x"],
                        "player_id": [0], "scored": [True]})
    r = sd.p2(sd.pool_ranks(acq, pools), n=999)
    assert r["need"]["mean_pct"] == 100.0 and r["need"]["p"] >= 1 / 1000


def test_p3_population_matches_the_historical_rules():
    move = pd.DataFrame({"player_id": [1, 2, 3, 4, 5, 6, 7, 8],
                         "team": SNAP["team"], "move_likelihood": [.3, .3, .1, .3, .1, .1, .1, .1],
                         "keep_tier": ["can"] * 8,
                         "contract_rule": [True, True, False, True, False, False, False, False]})
    t = sd.window(TRADES, META["window_start"], META["window_end"])
    moved = sd.movers(t)
    pop = sd.population(SNAP, move, moved, None)
    assert 6 not in set(pop["player_id"])                          # 0 games: outside
    assert pop["player_id"].is_unique                               # traded twice: once
    assert pop.set_index("player_id").loc[1, "trade_id"] == "T1"    # first move counts
    assert not pop.set_index("player_id").loc[8, "traded"]          # traded before window
    r = sd.p3(pop, n_perm=200, n_boot=50)
    assert r["defined"] and r["auc"] > 0.5 and 0 < r["p"] <= 1
    assert r["contract_rule"]["auc"] is not None and "calibration" in r
    early = sd.population(SNAP, move, moved, None, drop_trades={"T3"})
    assert 3 not in set(early["player_id"])
    none = sd.p3(pop.assign(traded=False))
    assert not none["defined"] and none["reason"] == "no traded players"


def test_p4_counts_only_listed_players_in_the_pool():
    acq = pd.DataFrame({"trade_id": ["T1", "T1"], "buyer": ["BUY", "BUY"],
                        "player_name": ["Ann", "Vuc"], "player_id": [1, 4],
                        "scored": [True, True]})
    ranks = sd.pool_ranks(acq, _pools())
    lists = pd.DataFrame({"buyer": ["BUY", "BUY", "BUY", "BUY"],
                          "player_id": [1, 4, 2, 999],               # 999 isn't in the pool
                          "list_rank": [3, 1, 2, 4], "verified": [True, False, True, True]})
    r = sd.p4(ranks, _pools(), lists)
    assert r["groups"] == {"verified": 1, "flagged only": 1}
    assert r["all_rows"]["observed"] == 2 and r["verified_only"]["observed"] == 1
    assert r["all_rows"]["expected"] == pytest.approx(2 * 3 / 5)    # 3 listed in the pool
    assert r["verified_only"]["expected"] == pytest.approx(2 * 2 / 5)
    assert not sd.p4(ranks, _pools(), None)["defined"]


def test_p5_rates_and_p6_all_teams():
    stars = pd.DataFrame({"player_id": [1, 3, 7], "team": ["SEL", "MID", "MID"],
                          "label": ["Could be moved", "Could be moved", "Hard to pry loose"]})
    r = sd.p5(stars, {1})
    g = r["table"].set_index("label")
    assert g.loc["Could be moved", "stars"] == 2 and g.loc["Could be moved", "rate"] == 0.5
    assert g.loc["Hard to pry loose", "moved"] == 0
    postures = pd.DataFrame({"team": ["SEL", "MID", "BUY", "QUIET"],
                             "posture": ["seller", "middle", "buyer", "middle"]})
    t = sd.window(TRADES, META["window_start"], META["window_end"])
    d = sd.p6(t, SNAP, postures)["teams"].set_index("team")
    assert len(d) == 4 and d.loc["QUIET", "net_out"] == 0           # no trades, still listed
    assert d.loc["SEL", "mpg_out"] == pytest.approx(25 + 30 + 12)   # Ann, Vucevic, Bo


def test_score_end_to_end(tmp_path):
    (tmp_path / "freeze_meta.json").write_text(json.dumps(META))
    SNAP.to_csv(tmp_path / "snapshot_players.csv", index=False)
    pd.DataFrame({"team": ["BUY", "SEL", "MID"], "family": ["shooting"] * 3,
                  "tier": ["need", "ok", "moderate"]}).to_csv(tmp_path / "needs.csv", index=False)
    pd.DataFrame({"player_id": range(1, 9), "shooting": [80, 10, 70, 90, 10, 10, 10, 10]}
                 ).to_csv(tmp_path / "family_scores.csv", index=False)
    _pools().to_csv(tmp_path / "pools.csv", index=False)
    pd.DataFrame({"player_id": range(1, 9), "team": SNAP["team"],
                  "move_likelihood": [.3, .3, .1, .3, .1, .1, .1, .1]}
                 ).to_csv(tmp_path / "move.csv", index=False)
    pd.DataFrame({"team": ["BUY", "SEL", "MID"], "posture": ["buyer", "seller", "middle"]}
                 ).to_csv(tmp_path / "postures.csv", index=False)
    TRADES.to_csv(tmp_path / "trades.csv", index=False)
    out = sd.run(tmp_path, tmp_path / "trades.csv")
    assert out["early_trades"] == ["T3"] and "publication_sensitivity" in out
    sens = out["publication_sensitivity"]
    assert "Cy Cc" not in set(sens["acq"]["player_name"])
    assert sens["p3"]["n"] == out["primary"]["p3"]["n"] - 1          # Cy leaves, not "not traded"
    main = out["primary"]["main"]
    assert set(main) == {"P1", "P2", "P3"} and all("verdict" in v for v in main.values())
    assert out["primary"]["p4"]["defined"] is False                 # no lists file
    text = sd.report(out)
    assert "PUBLICATION SENSITIVITY" in text and "Holm" in text


def test_dry_run_reproduces_the_38():
    """2025-26: with h7c's own name matching the script finds the same 38 real acquisitions;
    accent-free matching adds 4 that h7c's exact matching missed (documented, h7c unchanged)."""
    moves = sd.PROCESSED_DIR / "deadline_moves_2025-26.csv"
    trades = sd.MANUAL / "deadline_trades_2025-26.csv"
    hist = sd.PROCESSED_DIR / "deadline_acquisitions_2025-26.csv"
    if not (moves.exists() and trades.exists() and hist.exists()):
        pytest.skip("2025-26 deadline files not present")
    m = pd.read_csv(moves).rename(columns={"deadline_team": "team"})
    t = pd.read_csv(trades, dtype=str)
    old = sd.acquisitions(t, m, dm._alias_map(), exact_names=True)
    h = pd.read_csv(hist)
    h = h[h["real_acquisition"]]
    assert int(old["real"].sum()) == 38
    assert set(zip(old.loc[old["real"], "trade_id"], old.loc[old["real"], "buyer"],
                   old.loc[old["real"], "player_name"])) == \
        set(zip(h["trade_id"], h["acquiring_team"], h["player_name"]))
    new = sd.acquisitions(t, m, dm._alias_map())
    extra = set(new.loc[new["real"], "player_name"]) - set(old.loc[old["real"], "player_name"])
    assert extra == {"Vit Krejci", "Dennis Schroder", "Nikola Vucevic", "Kristaps Porzingis"}
