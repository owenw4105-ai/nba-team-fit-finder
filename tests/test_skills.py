"""Role skill scores (src/skills.py): small made-up data, no network."""
import numpy as np
import pandas as pd
import pytest

from src import skills as sk


def test_shrunk_rate_pulls_small_samples_to_league():
    made = pd.Series([9, 160], index=[1, 2])
    att = pd.Series([15, 400], index=[1, 2])
    r = sk.shrunk_rate(made, att, k=150)
    league = 169 / 415
    assert r[1] == pytest.approx((9 + 150 * league) / 165)
    assert abs(r[1] - league) < abs(9 / 15 - league)          # pulled toward average
    assert r[2] == pytest.approx((160 + 150 * league) / 550)


def test_shrunk_rate_missing_without_attempts():
    r = sk.shrunk_rate(pd.Series([0, 5]), pd.Series([0, 10]), k=10)
    assert pd.isna(r[0]) and pd.notna(r[1])


def test_blend_weights_current_season():
    last = pd.DataFrame({"player_id": [1, 2], "x": [10, 4]})
    cur = pd.DataFrame({"player_id": [1, 3], "x": [5, 1]})
    b = sk.blend(last, cur, ["x"])
    assert b.loc[1, "x"] == 10 + sk.W * 5
    assert b.loc[2, "x"] == 4 and b.loc[3, "x"] == sk.W * 1


def test_weighted_rate_by_minutes():
    last = pd.Series([0.50], index=[1])
    cur = pd.Series([0.60], index=[1])
    r = sk.weighted_rate(last, pd.Series([1000], index=[1]), cur, pd.Series([500], index=[1]))
    assert r[1] == pytest.approx((0.5 * 1000 + 0.6 * 1000) / 2000)
    only_last = sk.weighted_rate(last, pd.Series([1000], index=[1]),
                                 pd.Series(dtype=float), pd.Series(dtype=float))
    assert only_last[1] == pytest.approx(0.5)


def test_percentile_lower_is_better():
    v = pd.Series([1.0, 2.0, 3.0])
    assert list(sk.percentile_within(v, True)) == pytest.approx([1 / 3, 2 / 3, 1])
    assert list(sk.percentile_within(v, False)) == pytest.approx([1, 2 / 3, 1 / 3])


def test_every_role_has_metrics_and_known_labels():
    for role, cols in sk.ROLE_METRICS.items():
        assert role in sk.LABEL_TO_KEY.values()
        assert cols and set(cols) <= set(sk.METRICS)


def metrics_frame():
    return pd.DataFrame({
        "spot_ppp": [1.2, 1.0, 0.9, np.nan], "cs3_pct": [0.40, 0.36, 0.33, np.nan],
        "cs_3pa_36": [7, 5, 4, 6], "ft_pct": [0.85, 0.8, 0.7, np.nan]},
        index=pd.Index([1, 2, 3, 4], name="player_id"))


def test_score_role_orders_and_requires_enough_metrics():
    s = sk.score_role(metrics_frame(), [1, 2, 3, 4], "spot_up_spacer")
    assert s.loc[1, "skill_pctile"] > s.loc[2, "skill_pctile"] > s.loc[3, "skill_pctile"]
    assert pd.isna(s.loc[4, "skill_pctile"])        # 1 of 4 metrics: not enough
    assert s["group_size"].iloc[0] == 3


def test_role_members_uses_primary_and_secondary():
    roles = pd.DataFrame({
        "player_id": [1, 2, 3],
        "off_primary": ["Spot-up spacer", "Connector", "Not enough data"],
        "off_secondary": ["", "Spot-up spacer", ""]})
    m = sk.role_members(roles, "off")
    assert sorted(m["spot_up_spacer"]) == [1, 2] and m["connector"] == [2]


def test_evidence_formats_available_metrics():
    row = pd.Series({"spot_ppp": 1.234, "cs3_pct": 0.401, "cs_3pa_36": np.nan, "ft_pct": 0.8})
    assert sk.evidence(row, "spot_up_spacer") == \
        "spot-up pts/poss 1.23, C&S 3P% 40.1%, FT% 80%"


def _inputs():
    ids = [1, 2, 3]
    pt = pd.DataFrame({"player_id": ids * 2,
                       "play_type": ["spot_up"] * 3 + ["isolation"] * 3,
                       "pts": [120, 100, 80, 10, 50, 5], "poss": [100] * 3 + [10, 50, 10]})
    trk = lambda **c: pd.DataFrame({"player_id": ids, **c})  # noqa: E731
    league = pd.DataFrame({
        "player_id": ids, "minutes": [1500, 1500, 1500], "fta": [100, 100, 100],
        "ft_pct": [0.9, 0.8, 0.7], "ts_pct": [0.62, 0.57, 0.52], "ast_pct": [10, 25, 12],
        "tov_pct": [8, 10, 12], "orb_pct": [2, 3, 4], "blk_per100": [0.5, 0.5, 0.5],
        "stl_per100": [1, 1, 1], "drb_pct": [10, 10, 10]})
    box = pd.DataFrame({"player_id": ids, "minutes": [300] * 3, "ftm": [20, 18, 10],
                        "fta": [22, 22, 22], "ts_pct": [0.6, 0.58, 0.5], "ast_pct": [11, 24, 12],
                        "tov_pct": [8, 9, 13], "orb_pct": [2, 3, 4]})
    roles = pd.DataFrame({
        "player_id": ids, "player_name": ["A", "B", "C"],
        "off_primary": ["Spot-up spacer"] * 3, "off_secondary": ["", "", ""],
        "def_primary": ["No standout activity"] * 3, "def_secondary": ["", "", ""],
        "f_opp_usg_pctile": [np.nan] * 3, "f_deflections_36": [1, 2, 3],
        "f_contests_2pt_36": [1, 1, 1], "f_contests_3pt_36": [1, 1, 1]})
    return {
        "roles": roles, "pt_last": pt, "pt_cur": None,
        "cs_last": trk(catch_shoot_fg3m=[160, 120, 90], catch_shoot_fg3a=[400] * 3,
                       minutes_tracking=[1500] * 3),
        "cs_cur": None,
        "dr_last": trk(drive_pts=[50, 60, 70], drives=[100] * 3), "dr_cur": None,
        "pu_last": trk(pullup_fgm=[10] * 3, pullup_fg3m=[2] * 3, pullup_fga=[30] * 3),
        "pu_cur": None,
        "rim_last": trk(rim_dfgm=[30] * 3, rim_dfga=[50] * 3, rim_normal_pct=[0.62] * 3),
        "rim_cur": None, "league_last": league, "box_cur": box, "matchups": None}


def test_build_end_to_end():
    out = sk.build(_inputs()).set_index("player_name")
    assert out.loc["A", "off_primary_skill"] > out.loc["B", "off_primary_skill"] \
        > out.loc["C", "off_primary_skill"]
    assert "C&S 3P%" in out.loc["A", "off_primary_evidence"]
    assert pd.isna(out.loc["A", "def_primary_skill"])        # no standout role, no score
    assert out.loc["A", "m_rel_ts"] > 0 > out.loc["C", "m_rel_ts"]


def test_attempts_behind_each_number():
    """h7a: raw (unweighted) attempts so the app can grey out tiny samples."""
    out = sk.build(_inputs()).set_index("player_name")
    assert out.loc["A", "a_cs3_pct"] == 400 and out.loc["A", "a_drive_pts"] == 100
    assert out.loc["A", "a_pullup_efg"] == 30 and out.loc["A", "a_rim_diff"] == 50
    assert out.loc["A", "a_ft_pct"] > 22                      # last season + this season
    assert set(sk.ATTEMPTS) <= set(sk.METRICS)
