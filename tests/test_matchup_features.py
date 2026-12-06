"""Offline tests for the per-defender matchup context summary (Patch 3.3)."""
import ast
import hashlib
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import requests

import src.matchup_features as mf
from src.matchup_features import (CONTEXT_COLUMNS, MIN_POSSESSIONS, OUTPUT_COLUMNS,
                                  MatchupFeatureError, build_defender_summary, to_csv_text)

ROOT = Path(__file__).resolve().parents[1]


def league():
    return pd.DataFrame({
        "player_id": [1, 2, 3, 10, 11, 12],
        "player_name": ["D1", "D2", "D3", "O10", "O11", "O12"],
        "minutes": [2000, 1500, 300, 2000, 1800, 900],
        "usg_pct": [15.0, 18.0, 12.0, 30.0, 20.0, 10.0],
        "pie": [9.0, 10.0, 7.0, 16.0, 11.0, 6.0],
        "role_group": ["guard", "wing", "big", "guard", "wing", "big"],
    })


def pairs(rows=None):
    rows = rows or [
        # def, off, partial_poss, points, seconds
        (1, 10, 300.0, 330.0, 3600.0),
        (1, 11, 250.0, 250.0, 3000.0),
        (2, 10, 200.0, 240.0, 2400.0),
        (2, 11, 350.0, 315.0, 4200.0),
        (2, 12, 50.0, 40.0, 600.0),       # O12 guarded only by D2 -> no expectation
        (3, 11, 100.0, 120.0, 1200.0),
    ]
    df = pd.DataFrame(rows, columns=["def_player_id", "off_player_id", "partial_poss",
                                     "player_pts", "matchup_time_sec"])
    df["def_player_name"] = "D" + df["def_player_id"].astype(str)
    df["season"] = "2025-26"
    df["retrieved_date"] = "2026-10-15"
    return df


def summary(min_possessions=MIN_POSSESSIONS, p=None, lg=None):
    s = build_defender_summary(pairs() if p is None else p, league() if lg is None else lg,
                               pairs_sha256="abc", min_possessions=min_possessions)
    return s.set_index("def_player_id")


# ------------------------------------------------------------ exact LOO definition
def test_leave_one_out_rate_excludes_the_defender_being_evaluated():
    s = summary(min_possessions=0)
    # O10 overall: 570 pts / 500 poss. Excluding D1 -> D2 only: 240/200 = 1.2 per poss.
    # O11 overall: 685 / 700. Excluding D1 -> (315 + 120) / (350 + 100) = 435/450.
    exp_d1 = 300 * (240 / 200) + 250 * (435 / 450)
    assert s.loc[1, "expected_pts"] == pytest.approx(exp_d1)
    assert s.loc[1, "pts_allowed_eligible"] == pytest.approx(330 + 250)
    assert s.loc[1, "pts_vs_exp_per100"] == pytest.approx((580 - exp_d1) / 550 * 100)


def test_ineligible_pairings_are_excluded_not_counted_as_zero():
    s = summary(min_possessions=0)
    # D2's pairing with O12 has no other defender: excluded from points AND expectation.
    exp_d2 = 200 * (330 / 300) + 350 * ((250 + 120) / (250 + 100))
    assert s.loc[2, "eligible_poss"] == pytest.approx(550)
    assert s.loc[2, "partial_poss"] == pytest.approx(600)
    assert s.loc[2, "expected_coverage"] == pytest.approx(550 / 600)
    assert s.loc[2, "pts_allowed_eligible"] == pytest.approx(240 + 315)       # not + 40
    assert s.loc[2, "expected_pts"] == pytest.approx(exp_d2)
    assert s.loc[2, "pts_vs_exp_per100"] == pytest.approx((555 - exp_d2) / 550 * 100)


def test_denominator_is_eligible_not_total_possessions():
    s = summary(min_possessions=0)
    r = s.loc[2]
    wrong = (r["pts_allowed_eligible"] - r["expected_pts"]) / r["partial_poss"] * 100
    assert r["pts_vs_exp_per100"] != pytest.approx(wrong)


def test_defender_with_no_eligible_pairing_gets_blank_not_zero():
    p = pairs([(1, 10, 100.0, 110.0, 1200.0), (2, 11, 600.0, 600.0, 7200.0)])
    s = summary(min_possessions=0, p=p)                 # each opponent has one defender
    assert (s["eligible_poss"] == 0).all() and (s["expected_coverage"] == 0).all()
    assert s["pts_vs_exp_per100"].isna().all() and s["expected_pts"].isna().all()


def test_zero_possession_pairing_is_not_eligible():
    p = pairs()
    p.loc[0, ["partial_poss", "player_pts"]] = [0.0, 0.0]
    s = summary(min_possessions=0, p=p)
    assert s.loc[1, "eligible_poss"] == pytest.approx(250)


# ------------------------------------------------------------ volume & assignment
def test_volume_columns():
    s = summary(min_possessions=0)
    assert s.loc[1, "partial_poss"] == 550 and s.loc[1, "opponents"] == 2
    assert s.loc[1, "matchup_minutes"] == pytest.approx(6600 / 60)


def test_assignment_difficulty_is_possession_weighted_and_kept_separate():
    s = summary(min_possessions=0)
    assert s.loc[1, "opp_usg_pct"] == pytest.approx((300 * 30 + 250 * 20) / 550)
    assert s.loc[1, "opp_pie"] == pytest.approx((300 * 16 + 250 * 11) / 550)
    assert "difficulty" not in " ".join(OUTPUT_COLUMNS)        # no combined score


def test_opponent_missing_from_league_is_excluded_with_coverage_reported():
    lg = league()
    lg = lg[lg.player_id != 11]                         # O11 not in the league file
    s = summary(min_possessions=0, lg=lg)
    assert s.loc[1, "opp_usg_pct"] == pytest.approx(30.0)          # only O10 counts
    assert s.loc[1, "opp_rating_coverage"] == pytest.approx(300 / 550)
    assert s.loc[1, "group_coverage"] == pytest.approx(300 / 550)
    assert s.loc[3, "opp_rating_coverage"] == 0 and pd.isna(s.loc[3, "opp_usg_pct"])


# ------------------------------------------------------------ versatility
def test_shares_sum_to_one_and_versatility_bounds():
    s = summary(min_possessions=0)
    shares = s[["share_vs_guard", "share_vs_wing", "share_vs_big"]]
    assert np.allclose(shares.sum(axis=1), 1)
    assert s.loc[3, "versatility"] == pytest.approx(0.0)           # wings only
    assert 0 < s.loc[2, "versatility"] < 1


def test_even_three_way_split_is_versatility_one():
    p = pairs([(1, 10, 200.0, 200.0, 2400.0), (1, 11, 200.0, 200.0, 2400.0),
               (1, 12, 200.0, 200.0, 2400.0), (2, 10, 50.0, 50.0, 600.0),
               (2, 11, 50.0, 50.0, 600.0), (2, 12, 50.0, 50.0, 600.0)])
    s = summary(min_possessions=0, p=p)
    assert s.loc[1, "versatility"] == pytest.approx(1.0)


# ------------------------------------------------------------ minimum (D5)
def test_context_blank_below_minimum_volume_kept():
    s = summary()                       # D1 550, D2 600, D3 100 possessions; minimum 500
    assert s.loc[1, "meets_minimum"] and s.loc[2, "meets_minimum"]
    assert not s.loc[3, "meets_minimum"]
    assert s.loc[3, CONTEXT_COLUMNS].isna().all()
    assert s.loc[3, "partial_poss"] == 100 and s.loc[3, "opponents"] == 1
    assert s.loc[3, "expected_coverage"] == pytest.approx(1.0)     # coverage kept


@pytest.mark.parametrize("poss,meets", [(499.0, False), (500.0, True)])
def test_minimum_boundary(poss, meets):
    p = pairs([(1, 10, poss, poss, 6000.0), (2, 10, 100.0, 100.0, 1200.0)])
    s = summary(p=p)
    assert bool(s.loc[1, "meets_minimum"]) is meets
    assert pd.isna(s.loc[1, "pts_vs_exp_per100"]) is (not meets)


# ------------------------------------------------------------ validation
@pytest.mark.parametrize("break_it,match", [
    (lambda p: pd.concat([p, p.iloc[[0]]], ignore_index=True), "repeated"),
    (lambda p: p.assign(off_player_id=[1] + list(p.off_player_id[1:])), "self-matchups"),
    (lambda p: p.assign(def_player_id=[0] + list(p.def_player_id[1:])), "invalid ID"),
    (lambda p: p.drop(columns="player_pts"), "missing columns"),
    (lambda p: p.assign(partial_poss=[-1.0] + list(p.partial_poss[1:])), "negative"),
])
def test_bad_pair_files_stop_the_build(break_it, match):
    with pytest.raises(MatchupFeatureError, match=match):
        build_defender_summary(break_it(pairs()), league())


# ------------------------------------------------------------ output & provenance
def test_output_columns_provenance_and_sorting():
    s = build_defender_summary(pairs().sample(frac=1, random_state=1), league(), "abc")
    assert list(s.columns) == OUTPUT_COLUMNS
    assert s["def_player_id"].is_monotonic_increasing
    assert (s["pairs_sha256"] == "abc").all() and (s["retrieved_date"] == "2026-10-15").all()
    assert (s["data_status"] == "DERIVED").all() and (s["season"] == "2025-26").all()


def test_output_is_deterministic_whatever_the_row_order():
    a = to_csv_text(build_defender_summary(pairs(), league(), "abc"))
    b = to_csv_text(build_defender_summary(pairs().iloc[::-1], league(), "abc"))
    assert a == b


def test_build_from_files_fingerprints_the_pair_file_and_writes_nothing_else(tmp_path):
    pairs().to_csv(tmp_path / "matchups_2025-26.csv", index=False)
    league().to_csv(tmp_path / "league_players_2025-26.csv", index=False)
    before = sorted(p.name for p in tmp_path.iterdir())
    s = mf.build_from_files("2025-26", tmp_path)
    expected = hashlib.sha256((tmp_path / "matchups_2025-26.csv").read_bytes()).hexdigest()
    assert (s["pairs_sha256"] == expected).all()
    assert sorted(p.name for p in tmp_path.iterdir()) == before


def test_missing_pair_file_is_a_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="local only"):
        mf.build_from_files("2025-26", tmp_path)


def test_main_writes_nothing_when_the_pair_file_is_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(mf, "summary_path", lambda s, d=None: tmp_path / "out.csv")
    monkeypatch.setattr(mf, "pairs_path", lambda s, d=None: tmp_path / "missing.csv")
    with pytest.raises(SystemExit, match="Nothing written"):
        mf.main(["--season", "2025-26"])
    assert not (tmp_path / "out.csv").exists()


def test_main_check_mode_compares_without_writing(tmp_path, monkeypatch):
    pairs().to_csv(tmp_path / "matchups_2025-26.csv", index=False)
    league().to_csv(tmp_path / "league_players_2025-26.csv", index=False)
    out = tmp_path / "matchup_defenders_2025-26.csv"
    monkeypatch.setattr(mf, "summary_path", lambda s, d=None: out)
    monkeypatch.setattr(mf, "pairs_path", lambda s, d=None: tmp_path / "matchups_2025-26.csv")
    mf.main(["--season", "2025-26"])
    first = out.read_bytes()
    mf.main(["--season", "2025-26", "--check"])            # identical -> no error
    assert out.read_bytes() == first
    out.write_text(out.read_text().replace("D1", "DX"))
    with pytest.raises(SystemExit):
        mf.main(["--season", "2025-26", "--check"])


def test_context_measures_are_documented():
    for c in ("pts_vs_exp_per100", "opp_usg_pct", "opp_pie", "versatility"):
        assert "Context only" in mf.DOCS[c]
    assert "overlaps" in mf.DOCS["opp_usg_pct"] and "ELIGIBLE" in mf.DOCS["pts_vs_exp_per100"]


# ------------------------------------------------------------ isolation & offline
def test_v1_pipeline_and_app_do_not_import_this_module():
    files = [ROOT / "app.py"] + [p for p in (ROOT / "src").glob("*.py")
                                 if p.name != "matchup_features.py"]
    for p in files:
        tree = ast.parse(p.read_text())
        names = [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
        names += [n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
        assert not any("matchup_features" in n for n in names), p.name


def test_network_is_blocked_during_tests():
    with pytest.raises(Exception, match="must not make network requests"):
        requests.get("https://stats.nba.com")


# ------------------------------------------------------------ real data (Mac only)
PROC = ROOT / "data" / "processed"
COMMITTED = PROC / "matchup_defenders_2025-26.csv"
PAIRS = PROC / "matchups_2025-26.csv"


@pytest.mark.skipif(not COMMITTED.exists(), reason="summary file not built on this machine")
def test_committed_summary_file():
    s = pd.read_csv(COMMITTED)
    lg = pd.read_csv(PROC / "league_players_2025-26.csv")
    assert list(s.columns) == OUTPUT_COLUMNS and len(s) == 582
    assert s["def_player_id"].is_unique and s["def_player_id"].is_monotonic_increasing
    pool = set(lg.loc[lg.minutes >= 500, "player_id"])
    in_pool = s[s.def_player_id.isin(pool)]
    assert len(in_pool) == 378 and in_pool["meets_minimum"].all()
    assert s.loc[~s.meets_minimum, CONTEXT_COLUMNS].isna().all().all()
    w = s.set_index("def_player_id").loc[1641717]                    # Cason Wallace
    assert w["opponents"] == 381 and w["matchup_minutes"] * 60 == pytest.approx(45809)
    assert (s["data_status"] == "DERIVED").all() and s["pairs_sha256"].nunique() == 1


@pytest.mark.skipif(not (COMMITTED.exists() and PAIRS.exists()),
                    reason="needs the local pair file and the built summary")
def test_rebuild_from_local_pairs_is_byte_identical():
    s = mf.build_from_files("2025-26", PROC)
    assert to_csv_text(s) == COMMITTED.read_text(encoding="utf-8")
    assert s["pairs_sha256"].iloc[0] == hashlib.sha256(PAIRS.read_bytes()).hexdigest()
