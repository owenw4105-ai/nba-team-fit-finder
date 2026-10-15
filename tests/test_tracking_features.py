"""Offline tests for the tracking features (Patch 3.2). Fixtures mimic the derived tracking
files written by src.tracking_ingestion (lower-case columns, minutes_tracking)."""
import ast
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import src.tracking_features as tf
from src.tracking_features import (FEATURES, SHRINKAGE, apply_shrinkage,
                                   build_tracking_features, coverage_summary,
                                   load_tracking_features, per36)

ROOT = Path(__file__).resolve().parents[1]


def league(rows=None):
    rows = rows or [
        # id, name, group, minutes, league 3PA
        (1, "Shooter", "guard", 2000, 400),
        (2, "Bench guard", "guard", 300, 40),
        (3, "Non-shooting big", "big", 1800, 0),
        (4, "Stretch big", "big", 1500, 250),
        (5, "Wing", "wing", 1200, 200),
    ]
    return pd.DataFrame(rows, columns=["player_id", "player_name", "role_group", "minutes",
                                       "fg3a"])


def catch_shoot(rows=None):
    rows = rows or [
        # id, minutes, C&S 3PA, C&S 3PM
        (1, 2000, 300, 120),
        (2, 300, 10, 6),
        (3, 1800, np.nan, np.nan),       # NBA.com leaves it blank: league 3PA is 0
        (4, 1500, 200, 74),
        (5, 1200, 150, 54),
    ]
    return pd.DataFrame(rows, columns=["player_id", "minutes_tracking", "catch_shoot_fg3a",
                                       "catch_shoot_fg3m"])


def hustle(rows=None):
    rows = rows or [
        # id, hustle minutes (subset of games), deflections, 3PT contests, 2PT contests
        (1, 1500, 75, 150, 60),
        (2, 300, 9, 20, 10),
        (3, 1800, 30, 40, 400),
        (4, 1400, 28, 90, 300),
        # player 5 is absent from the hustle table
    ]
    return pd.DataFrame(rows, columns=["player_id", "minutes_tracking", "deflections",
                                       "contested_shots_3pt", "contested_shots_2pt"])


def build(lg=None, cs="default", hu="default"):
    return build_tracking_features(league() if lg is None else lg,
                                   catch_shoot() if isinstance(cs, str) else cs,
                                   hustle() if isinstance(hu, str) else hu)


def row(out, pid):
    return out.set_index("player_id").loc[pid]


# ------------------------------------------------------------ basic structure
def test_every_league_player_keeps_one_row():
    out, _ = build()
    assert out["player_id"].tolist() == [1, 2, 3, 4, 5]
    assert list(out.columns) == tf.OUTPUT_COLUMNS


def test_ids_given_as_text_or_float_are_matched():
    cs = catch_shoot().assign(player_id=["1", "2.0", 3, 4.0, "5"])
    out, _ = build(cs=cs)
    assert out["has_catch_shoot"].all() and row(out, 1)["cs_fg3a"] == 300


@pytest.mark.parametrize("which", ["league", "catch_shoot", "hustle"])
def test_duplicate_ids_fail_loudly(which):
    frames = {"league": league(), "catch_shoot": catch_shoot(), "hustle": hustle()}
    frames[which] = pd.concat([frames[which], frames[which].iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate player IDs"):
        build_tracking_features(frames["league"], frames["catch_shoot"], frames["hustle"])


def test_invalid_ids_fail_loudly():
    with pytest.raises(ValueError, match="without a valid player ID"):
        build(cs=catch_shoot().assign(player_id=[1, 2, 3, 4, -5]))


# ------------------------------------------------------------ math and sources
def test_cs_pct_is_recomputed_from_makes_and_attempts():
    out, _ = build()
    assert row(out, 1)["cs_fg3_pct"] == pytest.approx(120 / 300)
    assert row(out, 4)["cs_fg3_pct"] == pytest.approx(74 / 200)


def test_per36_math():
    out, _ = build()
    assert row(out, 1)["cs_fg3a_per36"] == pytest.approx(300 / 2000 * 36)
    assert row(out, 1)["deflections_per36"] == pytest.approx(75 / 1500 * 36)
    assert row(out, 3)["contests_2pt_per36"] == pytest.approx(400 / 1800 * 36)


def test_hustle_rates_use_hustle_minutes_not_league_minutes():
    out, _ = build()
    r = row(out, 1)                       # league 2000 min, hustle 1500 min
    assert r["hustle_minutes"] == 1500
    assert r["deflections_per36"] == pytest.approx(75 / 1500 * 36)
    assert r["deflections_per36"] != pytest.approx(75 / 2000 * 36)


# ------------------------------------------------------------ zero attempts
def test_zero_attempts_give_zero_volume_and_missing_pct():
    cs = catch_shoot()
    cs.loc[cs.player_id == 3, ["catch_shoot_fg3a", "catch_shoot_fg3m"]] = [0, 0]
    out, issues = build(cs=cs)
    r = row(out, 3)
    assert r["cs_fg3a"] == 0 and r["cs_fg3a_per36"] == 0
    assert pd.isna(r["cs_fg3_pct"])                              # not 0%
    assert not issues


def test_blank_cs_3pa_with_league_3pa_zero_is_zero_attempts():
    out, issues = build()                                        # player 3 is blank
    r = row(out, 3)
    assert r["cs_fg3a"] == 0 and r["cs_fg3m"] == 0 and r["cs_fg3a_per36"] == 0
    assert pd.isna(r["cs_fg3_pct"])
    assert not issues


def test_blank_cs_3pa_with_league_3pa_positive_stays_missing_and_is_reported():
    cs = catch_shoot()
    cs.loc[cs.player_id == 4, ["catch_shoot_fg3a", "catch_shoot_fg3m"]] = np.nan
    out, issues = build(cs=cs)                                   # league 3PA is 250
    r = row(out, 4)
    assert pd.isna(r["cs_fg3a"]) and pd.isna(r["cs_fg3a_per36"]) and pd.isna(r["cs_fg3_pct"])
    assert any("Stretch big" in i and "left missing" in i for i in issues)


# ------------------------------------------------------------ missing data
def test_player_absent_from_hustle_keeps_row_with_blank_hustle_features():
    out, _ = build()
    r = row(out, 5)
    assert not r["has_hustle"] and r["has_catch_shoot"]
    assert pd.isna(r["deflections_per36"]) and pd.isna(r["contests_3pt_per36"])
    assert pd.isna(r["hustle_minutes"])


def test_player_absent_from_catch_shoot_is_not_turned_into_zero():
    out, _ = build(cs=catch_shoot()[catch_shoot().player_id != 3])
    r = row(out, 3)                                              # league 3PA is 0, but no row
    assert not r["has_catch_shoot"]
    assert pd.isna(r["cs_fg3a"]) and pd.isna(r["cs_fg3a_per36"])


def test_missing_counts_stay_missing():
    hu = hustle()
    hu.loc[hu.player_id == 1, "deflections"] = np.nan
    out, _ = build(hu=hu)
    assert pd.isna(row(out, 1)["deflections_per36"])
    assert row(out, 1)["contests_3pt_per36"] == pytest.approx(150 / 1500 * 36)


@pytest.mark.parametrize("missing", ["catch_shoot", "hustle", "both"])
def test_missing_file_is_reported_not_fatal(missing):
    cs = None if missing in ("catch_shoot", "both") else catch_shoot()
    hu = None if missing in ("hustle", "both") else hustle()
    out, issues = build(cs=cs, hu=hu)
    assert len(out) == 5
    if cs is None:
        assert not out["has_catch_shoot"].any() and out["cs_fg3a_per36"].isna().all()
        assert any("Catch-and-shoot file missing" in i for i in issues)
    if hu is None:
        assert not out["has_hustle"].any() and out["deflections_per36"].isna().all()
        assert any("Hustle file missing" in i for i in issues)


def test_load_reports_missing_files(tmp_path):
    out, issues = load_tracking_features(league(), processed_dir=tmp_path)
    assert len(out) == 5 and len(issues) == 2


def test_load_reads_derived_files(tmp_path):
    catch_shoot().to_csv(tmp_path / "tracking_catch_shoot_2025-26.csv", index=False)
    hustle().to_csv(tmp_path / "tracking_hustle_2025-26.csv", index=False)
    out, issues = load_tracking_features(league(), processed_dir=tmp_path)
    assert not issues and row(out, 1)["cs_fg3a"] == 300 and row(out, 4)["has_hustle"]


# ------------------------------------------------------------ zero minutes
@pytest.mark.parametrize("minutes", [0, np.nan])
def test_zero_or_missing_minutes_make_rates_missing_not_zero_or_inf(minutes):
    cs = catch_shoot()
    cs.loc[cs.player_id == 1, "minutes_tracking"] = minutes
    hu = hustle()
    hu.loc[hu.player_id == 1, "minutes_tracking"] = minutes
    out, _ = build(cs=cs, hu=hu)
    r = row(out, 1)
    for f in ("cs_fg3a_per36", "deflections_per36", "contests_3pt_per36",
              "contests_2pt_per36"):
        assert pd.isna(r[f]), f
    assert not np.isinf(out[list(FEATURES)].to_numpy(dtype=float)).any()


def test_per36_helper():
    out = per36(pd.Series([10, 10, np.nan, 0]), pd.Series([360, 0, 360, 360]))
    assert out.iloc[0] == pytest.approx(1.0) and pd.isna(out.iloc[1])
    assert pd.isna(out.iloc[2]) and out.iloc[3] == 0


# ------------------------------------------------------------ shrinkage
def big_pool(n=12):
    """A reference-sized pool so position-group priors are used (>= 5 per group)."""
    rng = np.random.default_rng(3)
    rows_l, rows_c, rows_h = [], [], []
    for i in range(n * 3):
        g = ["guard", "wing", "big"][i % 3]
        pid = 100 + i
        mins = 1000 + 50 * i
        att = 100 + 10 * i
        rows_l.append((pid, f"P{pid}", g, mins, att))
        rows_c.append((pid, mins, att, round(att * (0.33 + 0.01 * (i % 7)))))
        rows_h.append((pid, mins, 40 + i, 60 + i, 100 + 3 * i))
    return league(rows_l), catch_shoot(rows_c), hustle(rows_h)


@pytest.fixture
def shrunk():
    lg, cs, hu = big_pool()
    extra_l = pd.DataFrame([(1, "Hot small sample", "guard", 600, 12),
                            (2, "Normal sample", "guard", 2500, 500),
                            (3, "Non-shooter", "big", 2000, 0),
                            (4, "Short hustle", "wing", 600, 50)],
                           columns=lg.columns)
    extra_c = pd.DataFrame([(1, 600, 10, 6), (2, 2500, 400, 160), (3, 2000, np.nan, np.nan),
                            (4, 600, 40, 15)], columns=cs.columns)
    extra_h = pd.DataFrame([(1, 600, 30, 40, 20), (2, 2500, 100, 200, 90),
                            (3, 2000, 40, 30, 500), (4, 150, 10, 12, 4)], columns=hu.columns)
    lg2 = pd.concat([lg, extra_l], ignore_index=True)
    feats, _ = build_tracking_features(lg2, pd.concat([cs, extra_c], ignore_index=True),
                                       pd.concat([hu, extra_h], ignore_index=True))
    reference = feats[feats["minutes"] >= 500]
    return feats, reference, apply_shrinkage(feats, reference)


def prior_of(reference, group, feat):
    return reference.loc[reference["role_group"] == group, feat].mean()


def test_shrinkage_settings_are_the_approved_ones():
    assert SHRINKAGE == {"cs_fg3_pct": ("cs_fg3a", 150.0),
                         "cs_fg3a_per36": ("cs_minutes", 100.0),
                         "deflections_per36": ("hustle_minutes", 100.0),
                         "contests_3pt_per36": ("hustle_minutes", 100.0),
                         "contests_2pt_per36": ("hustle_minutes", 100.0)}


def test_small_sample_pct_is_pulled_most_of_the_way_to_the_group_prior(shrunk):
    feats, ref, out = shrunk
    r = row(out, 1)                                       # 6/10 = 60%, guard
    prior = prior_of(ref, "guard", "cs_fg3_pct")
    expected = (0.6 * 10 + prior * 150) / 160
    assert r["cs_fg3_pct_shrunk"] == pytest.approx(expected)
    assert abs(r["cs_fg3_pct_shrunk"] - prior) < abs(0.6 - prior) * 0.07   # weight 10/160


def test_normal_sample_pct_keeps_most_of_its_own_value(shrunk):
    feats, ref, out = shrunk
    r = row(out, 2)                                       # 160/400 = 40%
    prior = prior_of(ref, "guard", "cs_fg3_pct")
    assert r["cs_fg3_pct_shrunk"] == pytest.approx((0.4 * 400 + prior * 150) / 550)


def test_short_hustle_sample_keeps_60_percent_of_its_own_rate(shrunk):
    feats, ref, out = shrunk
    r = row(out, 4)                                       # 150 hustle minutes, wing
    own = 10 / 150 * 36
    prior = prior_of(ref, "wing", "deflections_per36")
    assert r["deflections_per36_shrunk"] == pytest.approx(0.6 * own + 0.4 * prior)


def test_long_sample_volume_keeps_95_percent_of_its_own_rate(shrunk):
    feats, ref, out = shrunk
    r = row(out, 3)                                       # 2000 hustle minutes, big
    own = 500 / 2000 * 36
    prior = prior_of(ref, "big", "contests_2pt_per36")
    assert r["contests_2pt_per36_shrunk"] == pytest.approx((own * 2000 + prior * 100) / 2100)


def test_verified_zero_volume_stays_zero_after_shrinkage(shrunk):
    feats, ref, out = shrunk
    r = row(out, 3)                                       # blank C&S 3PA, league 3PA 0
    assert r["cs_fg3a"] == 0 and r["cs_fg3a_per36_shrunk"] == 0
    assert pd.isna(r["cs_fg3_pct_shrunk"])                # missing stays missing
    assert prior_of(ref, "big", "cs_fg3a_per36") > 0      # the prior WOULD have added volume


def test_nonzero_volume_is_shrunk_normally(shrunk):
    feats, ref, out = shrunk
    r = row(out, 1)
    own = 10 / 600 * 36
    prior = prior_of(ref, "guard", "cs_fg3a_per36")
    assert r["cs_fg3a_per36_shrunk"] == pytest.approx((own * 600 + prior * 100) / 700)


def test_missing_values_are_never_imputed_by_shrinkage(shrunk):
    feats, ref, out = shrunk
    for f in SHRINKAGE:
        assert (out[f].isna() == out[f"{f}_shrunk"].isna()).all(), f


def test_more_sample_means_less_pull_toward_the_prior():
    lg = league([(i, f"P{i}", "guard", 2000, 100) for i in range(1, 9)])
    cs = catch_shoot([(i, 2000, a, round(a * 0.5)) for i, a in
                      zip(range(1, 9), [10, 20, 50, 100, 200, 400, 800, 1600])])
    feats, _ = build_tracking_features(lg, cs, None)
    ref = feats.assign(cs_fg3_pct=0.35)                   # fixed prior of 35%
    out = apply_shrinkage(feats, ref)
    dist = (out["cs_fg3_pct_shrunk"] - 0.35).abs()
    assert dist.is_monotonic_increasing and out["cs_fg3_pct_shrunk"].lt(0.5).all()


def test_percentage_and_volume_are_shrunk_independently(shrunk):
    feats, ref, out = shrunk
    changed = feats.copy()
    changed.loc[changed.player_id == 2, "cs_fg3_pct"] = 0.30        # change pct only
    out2 = apply_shrinkage(changed, ref)
    assert row(out2, 2)["cs_fg3a_per36_shrunk"] == row(out, 2)["cs_fg3a_per36_shrunk"]
    assert row(out2, 2)["cs_fg3_pct_shrunk"] != row(out, 2)["cs_fg3_pct_shrunk"]


def test_prior_comes_from_the_players_own_group(shrunk):
    feats, ref, out = shrunk
    g, w = prior_of(ref, "guard", "deflections_per36"), prior_of(ref, "wing",
                                                                  "deflections_per36")
    assert g != pytest.approx(w)
    r = row(out, 4)                                       # wing
    own = 10 / 150 * 36
    assert r["deflections_per36_shrunk"] == pytest.approx(0.6 * own + 0.4 * w)


# ------------------------------------------------------------ documentation
def test_every_feature_is_documented_and_activity_is_labelled_as_activity():
    assert set(FEATURES) == set(SHRINKAGE)
    for f, doc in FEATURES.items():
        assert {"label", "kind", "meaning", "caveat"} <= set(doc), f
    for f in ("deflections_per36", "contests_3pt_per36", "contests_2pt_per36"):
        assert FEATURES[f]["kind"] == "defensive activity"
        assert "not effectiveness" in FEATURES[f]["caveat"]


def test_coverage_summary_has_counts_only():
    out, _ = build()
    s = coverage_summary(out, min_minutes=500)
    assert s["players"] == 5 and s["pool_players"] == 4 and s["pool_zero_cs_3pa"] == 1
    assert not s["any_infinite"]
    assert not any("score" in k or "rank" in k for k in s)


# ------------------------------------------------------------ v1 isolation
def test_v1_pipeline_and_app_do_not_import_this_module():
    files = [ROOT / "app.py"] + [p for p in (ROOT / "src").glob("*.py")
                                 if p.name != "tracking_features.py"]
    for p in files:
        tree = ast.parse(p.read_text())
        names = [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
        names += [n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
        assert not any("tracking_features" in n for n in names), p.name


# ------------------------------------------------------------ real data (Mac only)
REAL = all((ROOT / "data" / "processed" / f"tracking_{t}_2025-26.csv").exists()
           for t in ("catch_shoot", "hustle"))


@pytest.mark.skipif(not REAL, reason="committed tracking files not present on this machine")
def test_real_2025_26_files():
    lg = pd.read_csv(ROOT / "data" / "processed" / "league_players_2025-26.csv")
    out, issues = load_tracking_features(lg)
    s = coverage_summary(out)
    assert s["players"] == 582 and s["pool_players"] == 378
    assert s["pool_with_catch_shoot"] == 378 and s["pool_with_hustle"] == 378
    assert not s["any_infinite"] and not issues
    zero = out[(out["minutes"] >= 500) & (out["cs_fg3a"] == 0)]
    assert len(zero) == 10 and set(zero["role_group"]) == {"big"}       # Patch 3.0b
    assert (zero["cs_fg3a_per36"] == 0).all() and zero["cs_fg3_pct"].isna().all()
    ref = out[out["minutes"] >= 500]
    shr = apply_shrinkage(out, ref)
    assert (shr.loc[zero.index, "cs_fg3a_per36_shrunk"] == 0).all()
    for f in SHRINKAGE:
        assert (shr[f].isna() == shr[f"{f}_shrunk"].isna()).all()
