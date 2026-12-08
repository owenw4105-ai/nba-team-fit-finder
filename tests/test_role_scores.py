"""Role scores (src/role_scores.py, h7a) on synthetic players. Offline, no real files."""
import numpy as np
import pandas as pd
import pytest

from src import role_scores as rs


def obs(rows):
    return pd.DataFrame(rows, columns=["player_id", "feature", "value", "n"])


# --- seasons, labels, bands -------------------------------------------------------------

def test_seasons_for_counts_back():
    assert rs.seasons_for("2026-27") == ["2026-27", "2025-26", "2024-25"]


@pytest.mark.parametrize("n,prior,label", [
    (0, 0, "Insufficient"), (149, 0, "Insufficient"), (150, 0, "Provisional"),
    (449, 0, "Provisional"), (450, 0, "Established"), (2000, 0.7, "Provisional"),
    (2000, 0.5, "Established"), (np.nan, 0, "Insufficient")])
def test_evidence_label(n, prior, label):
    assert rs.evidence_label(n, prior, k=150) == label


def test_bands():
    assert [rs.band(x) for x in (95, 80, 79, 65, 50, 10)] == [
        "Strong", "Strong", "Clear", "Clear", "Supporting", "Limited"]
    assert rs.band(np.nan) == ""


# --- blending and shrinkage ---------------------------------------------------------------

def test_blend_weights_by_season_and_sample():
    cur = obs([(1, "usg_pct", 30.0, 100)])
    last = obs([(1, "usg_pct", 20.0, 200)])
    old = obs([(1, "usg_pct", 10.0, 400)])
    b = rs.blend([cur, last, old]).set_index("feature").loc["usg_pct"]
    # weights 2 / 1 / 0.5 -> 200, 200, 200 effective
    assert b["n"] == pytest.approx(600)
    assert b["value"] == pytest.approx(20.0)
    assert b["prior"] == pytest.approx(1 / 3)


def test_blend_with_no_old_season_still_works():
    b = rs.blend([obs([(1, "usg_pct", 30.0, 100)]), None, None])
    assert b.iloc[0]["n"] == 200 and b.iloc[0]["prior"] == 0


def test_thin_recent_sample_leans_on_old_season():
    """Haliburton's case: barely played last season, a few games this one."""
    cur = obs([(1, "creation_share", 0.55, 60)])
    old = obs([(1, "creation_share", 0.50, 1800)])
    b = rs.blend([cur, None, old]).iloc[0]
    assert b["prior"] > 0.8 and b["value"] == pytest.approx((120 * .55 + 900 * .5) / 1020)


def test_shrink_pulls_small_samples_to_position_average():
    b = pd.DataFrame({"player_id": [1, 2, 3], "feature": "cs3_pct",
                      "value": [0.60, 0.36, 0.30], "n": [10.0, 1000.0, 1000.0],
                      "prior": 0.0})
    g = pd.Series({1: "guard", 2: "guard", 3: "big"})
    s = rs.shrink(b, g).set_index("player_id")["shrunk"]
    guard_avg = (0.6 * 10 + 0.36 * 1000) / 1010
    assert s[1] == pytest.approx((10 * 0.6 + 150 * guard_avg) / 160)
    assert s[1] < 0.40                        # 6-for-10 doesn't make him a great shooter
    assert s[2] == pytest.approx(0.36, abs=0.01)


def test_pct_rank_and_load_index():
    pool = pd.Series([1.0, 2.0, 3.0, 4.0])
    r = rs.pct_rank(pd.Series([0.0, 2.0, 5.0, np.nan]), pool)
    assert list(r[:3]) == [0, 37.5, 100] and np.isnan(r.iloc[3])
    assert rs.pct_rank(pd.Series([0.0]), pool, higher_is_better=False).iloc[0] == 100
    li = rs.load_index(pd.Series([0.0, 5.0, 50.0]), pd.Series(np.arange(1, 11, dtype=float)))
    assert li.iloc[0] == 0 and li.iloc[2] == 100 and 0 < li.iloc[1] < 100


# --- scores -------------------------------------------------------------------------------

def _league(n_per_group=12, seed=0):
    """Synthetic league: guards, wings, bigs with plausible spreads, plus named cases."""
    rng = np.random.default_rng(seed)
    rows, groups = [], {}
    pid = 100
    for g in rs.GROUPS:
        for _ in range(n_per_group):
            pid += 1
            groups[pid] = g
            big = g == "big"
            vals = {
                "creation_share": rng.uniform(0.0, 0.15) if big else rng.uniform(0.05, 0.5),
                "usg_pct": rng.uniform(12, 28), "ast_pct": rng.uniform(5, 30),
                "creation_ppp": rng.uniform(0.8, 1.0), "tov_pct": rng.uniform(8, 15),
                "contests_2pt_36": rng.uniform(5, 10) if big else rng.uniform(1, 4),
                "blk_36": rng.uniform(0.8, 2.5) if big else rng.uniform(0.1, 0.6),
                "rim_diff": rng.uniform(-0.1, 0.05), "drb_pct": rng.uniform(15, 25),
                "creation_share_n": 0}
            for f, v in vals.items():
                if f.endswith("_n"):
                    continue
                n = 800.0 if f in ("creation_share", "creation_ppp") else 1500.0
                rows.append((pid, f, v, n))
            rows.append((pid, "def_minutes", 1500.0, 1500.0))
    return rows, groups


def _scores(rows, groups):
    blended = rs.blend([obs(rows)])
    g = pd.Series(groups)
    return rs.score_roles(rs.shrink(blended, g), g, rs.side_samples(blended))


def test_big_only_role_is_blank_for_guards_and_compared_among_bigs():
    rows, groups = _league()
    s = _scores(rows, groups)
    guards = [p for p, g in groups.items() if g == "guard"]
    bigs = [p for p, g in groups.items() if g == "big"]
    assert s.loc[guards, "rim_protection"].isna().all()
    assert s.loc[bigs, "rim_protection"].notna().all()
    assert s.loc[bigs, "rim_protection"].between(0, 100).all()


def test_near_cutoff_big_gets_a_real_score():
    """Zubac's case: plenty of contests, few blocks, good rim FG% allowed -> a middling
    or better score, not a flat no."""
    rows, groups = _league()
    groups[1] = "big"
    rows += [(1, "contests_2pt_36", 8.0, 2000.0), (1, "blk_36", 1.0, 2000.0),
             (1, "rim_diff", -0.09, 600.0), (1, "drb_pct", 23.0, 2000.0),
             (1, "def_minutes", 2000.0, 2000.0)]
    s = _scores(rows, groups)
    assert 40 <= s.loc[1, "rim_protection"] <= 90


def test_more_of_the_job_scores_higher():
    rows, groups = _league()
    groups.update({1: "guard", 2: "guard"})
    for pid, share in ((1, 0.6), (2, 0.0)):
        rows += [(pid, "creation_share", share, 1000.0), (pid, "usg_pct", 27.0, 1500.0),
                 (pid, "ast_pct", 29.0, 1500.0), (pid, "creation_ppp", 0.9, 400.0),
                 (pid, "tov_pct", 11.0, 1500.0), (pid, "def_minutes", 1500.0, 1500.0)]
    s = _scores(rows, groups)
    assert s.loc[1, "creation"] > s.loc[2, "creation"]
    assert s.loc[1, "creation"] >= 65


def test_missing_most_components_means_no_score():
    rows, groups = _league()
    groups[1] = "big"
    rows += [(1, "drb_pct", 20.0, 1500.0), (1, "def_minutes", 1500.0, 1500.0)]
    s = _scores(rows, groups)
    assert np.isnan(s.loc[1, "rim_protection"])       # no contests or blocks at all


def test_build_end_to_end_from_season_files():
    pt = pd.DataFrame({"player_id": [1, 1, 2], "player_name": ["A", "A", "B"],
                       "play_type": ["pnr_ball_handler", "spot_up", "spot_up"],
                       "poss": [400, 100, 300], "pts": [380, 110, 330]})
    box = pd.DataFrame({"player_id": [1, 2], "player_name": ["A", "B"],
                        "minutes": [800, 700], "usg_pct": [28, 15], "ast_pct": [30, 8],
                        "tov_pct": [12, 9], "orb_pct": [2, 3], "blk": [5, 10],
                        "stl": [30, 15]})
    league_old = pd.DataFrame({"player_id": [1, 2], "player_name": ["A", "B"],
                               "minutes": [2000, 1500], "usg_pct": [27, 14],
                               "ast_pct": [35, 9], "tov_pct": [12, 9], "orb_pct": [2, 3],
                               "drb_pct": [11, 12], "blk_per100": [0.5, 0.8],
                               "stl_per100": [1.5, 1.0], "role_group": ["guard", "wing"]})
    seasons = [{"pt": pt, "rates": box}, {}, {"rates": league_old}]
    groups = rs.position_groups([league_old], None)
    names = pd.Series({1: "A", 2: "B"})
    out = rs.build(seasons, groups, names).set_index("player_id")
    assert out.loc[1, "creation"] > out.loc[2, "creation"]
    assert out.loc[1, "pos_group"] == "guard"
    assert out.loc[1, "off_evidence"] == "Established"
    assert np.isnan(out.loc[1, "rim_protection"])       # guards don't get a big's role
    assert {"x_usg_pct", "off_sample", "def_evidence"} <= set(out.columns)


def test_position_groups_fall_back_to_spotrac():
    lf = pd.DataFrame({"player_id": [1], "role_group": ["wing"]})
    sal = pd.DataFrame({"nba_player_id": [1.0, 2.0, 3.0], "position": ["PG", "C", "SG"]})
    g = rs.position_groups([lf], sal)
    assert g[1] == "wing" and g[2] == "big" and g[3] == "guard"


# --- display helpers ----------------------------------------------------------------------

def test_top_roles_and_rows():
    r = pd.Series({k: np.nan for k in rs.ROLES} | {"creation": 85.0, "connecting": 70.0,
                                                     "spot_up": 40.0, "active_hands": 66.0})
    assert rs.top_roles(r) == [("Creation", 85), ("Connecting", 70)]
    assert rs.top_roles(pd.Series({"rebounding": 99.0, "spot_up": 50.0})) == [
        ("Spot-up shooting", 50)]
    # h7e: offensive rebounding shows on the player view, never as a headline role
    assert rs.top_roles(pd.Series({"off_rebounding": 100.0, "spot_up": 50.0})) == [
        ("Spot-up shooting", 50)]
    orb = rs.role_rows(pd.Series({"off_rebounding": 100.0}))
    assert orb == [{"group": "Offense roles", "metric": "off_rebounding",
                    "label": "Offensive rebounding", "value": "Strong", "pct": 100, "n": None,
                    "ref": "all players"}]
    assert rs.top_roles(pd.Series({"spot_up": 30.0})) == [("Spot-up shooting", 30)]
    rows = rs.role_rows(r)
    assert [x["metric"] for x in rows if x["group"] == "Offense roles"] == [
        "creation", "connecting", "spot_up"]
    assert rows[0]["value"] == "Strong" and rows[0]["ref"] == "all players"
    assert [x["ref"] for x in rows if x["metric"] == "active_hands"] == ["all players"]


def test_every_role_feature_is_defined():
    for key, (_, side, ref, does, well) in rs.ROLES.items():
        assert side in ("off", "def") and set(ref) <= set(rs.GROUPS)
        assert does and set(does) | set(well) <= set(rs.FEATURES), key
    assert rs.LOAD <= set(rs.FEATURES)


# --- hand overrides (h7b) --------------------------------------------------------------------

def _ov_scores():
    return pd.DataFrame({"player_id": [1, 2], "player_name": ["A", "B"],
                         "rim_protection": [60.0, 30.0], "creation": [50.0, np.nan]})


def _ov(**kw):
    base = {"player_id": 1, "player_name": "A", "role": "rim_protection",
            "override_type": "set", "value": 75, "reason": "film", "source": "Owen",
            "effective_date": "", "expiration_date": "", "reviewed": "yes"}
    base.update(kw)
    return pd.DataFrame([base])


def test_override_set_keeps_the_calculated_score_and_reason():
    out = rs.apply_overrides(_ov_scores(), _ov(), "2026-12-07").set_index("player_id")
    assert out.loc[1, "rim_protection"] == 75 and out.loc[1, "rim_protection_calc"] == 60
    assert out.loc[1, "overrides"] == "Rim protection set 75 (film)"
    assert out.loc[2, "overrides"] == "" and out.loc[2, "rim_protection"] == 30


def test_override_min_max_and_dates():
    out = rs.apply_overrides(_ov_scores(), _ov(override_type="min", value=50), "2026-12-07")
    assert out.loc[0, "rim_protection"] == 60                 # already above the floor
    out = rs.apply_overrides(_ov_scores(), _ov(override_type="max", value=50), "2026-12-07")
    assert out.loc[0, "rim_protection"] == 50
    out = rs.apply_overrides(_ov_scores(), _ov(expiration_date="2026-12-01"), "2026-12-07")
    assert out.loc[0, "rim_protection"] == 60 and out.loc[0, "overrides"] == ""
    out = rs.apply_overrides(_ov_scores(), _ov(effective_date="2027-01-01"), "2026-12-07")
    assert out.loc[0, "rim_protection"] == 60


def test_override_rejects_unknown_role_or_type():
    with pytest.raises(ValueError):
        rs.apply_overrides(_ov_scores(), _ov(role="vibes"), "2026-12-07")
    with pytest.raises(ValueError):
        rs.apply_overrides(_ov_scores(), _ov(override_type="add"), "2026-12-07")


def test_override_file_has_the_agreed_columns(tmp_path):
    from src.data_ingestion import PROJECT_ROOT
    real = rs.read_overrides(PROJECT_ROOT / "data" / "manual" / "role_overrides.csv")
    assert list(real.columns) == rs.OVERRIDE_COLUMNS
    assert len(rs.read_overrides(tmp_path / "none.csv")) == 0
    (tmp_path / "bad.csv").write_text("player_id,role\n1,creation\n")
    with pytest.raises(ValueError):
        rs.read_overrides(tmp_path / "bad.csv")


def test_functional_bigs_are_wings_who_defend_like_bigs():
    out = pd.DataFrame({
        "pos_group": ["big"] * 4 + ["wing", "wing", "wing", "guard"],
        "def_evidence": ["Established"] * 6 + ["Insufficient", "Established"],
        "x_contests_2pt_36": [6.0, 7.0, 8.0, 9.0, 7.0, 7.0, 9.0, 9.0],
        "x_drb_pct": [18.0, 20.0, 22.0, 24.0, 20.0, 10.0, 25.0, 25.0]})
    assert list(rs.functional_bigs(out)) == [False] * 4 + [True, False, False, False]
