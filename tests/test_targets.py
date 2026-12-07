"""Target ranking (src/targets.py) on synthetic inputs. No network."""
import pandas as pd
import pytest

from src import targets as T

# h7b: coverage-based needs (src.coverage.needs_rows), one buyer
NEEDS = pd.DataFrame([
    {"horizon": "now", "family": "point_of_attack", "tier": "need", "minutes": 20.0},
    {"horizon": "now", "family": "rim_protection", "tier": "need", "minutes": 15.0},
    {"horizon": "now", "family": "shooting", "tier": "moderate", "minutes": float("nan")},
    {"horizon": "full_health", "family": "point_of_attack", "tier": "need", "minutes": 20.0},
])


def rs_row(**kw):
    """One player's role scores, as src.role_scores writes them."""
    base = {"player_id": 1, "pos_group": "wing", "off_evidence": "Established",
            "def_evidence": "Established"}
    from src.role_scores import ROLES
    base.update({k: float("nan") for k in ROLES})
    base.update(kw)
    return base


def fs_of(*rows):
    return T.family_scores(pd.DataFrame(list(rows)))


def test_player_minutes_clipped():
    assert T.player_minutes(25.0, 10.0) == 25.0
    assert T.player_minutes(float("nan"), 40.0) == 30.0       # last season, capped
    assert T.player_minutes(0.0, float("nan")) == 12.0         # floor for unknowns


def test_gain_is_minutes_times_credit_capped_at_gap():
    fs = fs_of(rs_row(player_id=1, point_of_attack=85.0, spot_up=70.0))
    now, lasting, fills, also = T.coverage_fit(fs.loc[1], 25.0, NEEDS)
    assert now == pytest.approx(20.0)                 # 25 mpg x credit 1, gap 20
    assert lasting == pytest.approx(20.0)
    assert fills == ["Point-of-attack D +20 mpg"]
    assert also == ["Shooting"]                       # moderate: listed, not scored


def test_partial_credit_and_until_return():
    fs = fs_of(rs_row(player_id=2, pos_group="big", rim_protection=55.0))
    now, lasting, fills, _ = T.coverage_fit(fs.loc[2], 20.0, NEEDS)
    assert now == pytest.approx(10.0)                 # 20 mpg x credit 0.5
    assert lasting == 0                               # rim need is gone when healthy
    assert fills == ["Rim protection +10 mpg (until return)"]


def test_second_family_counts_half():
    fs = fs_of(rs_row(player_id=3, pos_group="wing", point_of_attack=90.0))
    gains = {"point_of_attack": 20.0, "rim_protection": 10.0}
    assert T.combine(gains) == pytest.approx(20 + T.EXTRA_FAMILY_SHARE * 10)
    assert T.combine({}) == 0


def test_connector_bonus_only_where_creation_is_a_need():
    needs = pd.DataFrame([{"horizon": "now", "family": "creation", "tier": "need",
                           "minutes": 10.0}])
    fs = fs_of(rs_row(player_id=4, pos_group="guard", creation=40.0, connecting=80.0))
    now, _, fills, _ = T.coverage_fit(fs.loc[4], 20.0, needs)
    assert now == pytest.approx(T.CONNECT_BONUS) and fills == ["connects (bonus)"]
    now, _, _, _ = T.coverage_fit(fs.loc[4], 20.0, NEEDS)
    assert now == 0


def test_no_role_scores_means_no_need_fit():
    now, lasting, fills, also = T.coverage_fit(None, 20.0, NEEDS)
    assert (now, lasting, fills, also) == (0, 0, [], [])


def _avail(rows):
    base = {"team_slug": "x", "team_record": "1-1", "age": 25, "position": "SF",
            "route": "picks only (trade exception)", "send_out": "", "tier_reasons": "",
            "roster_note": "", "mpg_now": 20.0, "mpg_last": 20.0, "realistic": True}
    return pd.DataFrame([{**base, **r} for r in rows])


def test_rank_orders_need_then_quality_and_skips_unrealistic():
    avail = _avail([
        {"player_name": "Fits", "nba_player_id": 1, "cap_hit": 2e6, "pie_last": 9.0,
         "price_tier": "2 second-round picks", "tax_change": 8e6},
        {"player_name": "NoFit", "nba_player_id": 2, "cap_hit": 2e6, "pie_last": 14.0,
         "price_tier": "2 second-round picks", "tax_change": 8e6},
        {"player_name": "Unreal", "nba_player_id": 3, "cap_hit": 2e6, "pie_last": 20.0,
         "price_tier": "4 real asset", "tax_change": 8e6, "realistic": False},
    ])
    roles = pd.DataFrame({"player_id": [1, 2, 3],
                          "off_primary": ["Spot-up spacer", "Post hub", "Primary creator"],
                          "off_secondary": ["", "", ""],
                          "def_primary": ["Point-of-attack defender (guards top options)",
                                          "No standout activity", ""],
                          "f_is_big": [0, float("nan"), 0]})
    team = pd.DataFrame({"player_name": ["W"], "nba_player_id": [99], "status": ["out_long"],
                         "expected_mpg": [30.0]})
    league = pd.DataFrame({"minutes": [600, 700, 800, 900], "pie": [6.0, 9.0, 12.0, 15.0]})
    rs = pd.DataFrame([rs_row(player_id=1, point_of_attack=80.0, spot_up=70.0),
                       rs_row(player_id=2, pos_group="big", post=90.0),
                       rs_row(player_id=3, pos_group="guard", creation=90.0)])
    out = T.rank(avail, roles, NEEDS, team, league, role_scores=rs)
    assert list(out["player_name"]) == ["Fits", "NoFit"]
    assert out.loc[0, "fills"] == "Point-of-attack D +20 mpg"
    assert out.loc[0, "quality_pct"] == pytest.approx(0.5)


def test_tax_wording():
    assert T._tax(9_000_000) == "tax +$9.0M"
    assert T._tax(-2_300_000) == "saves $2.3M in tax"


# --- role skill in quality (step c5) --------------------------------------------------------

POA = "Point-of-attack defender (guards top options)"


def test_matched_slots_by_family():
    p = pd.Series({"off_primary": "Spot-up spacer", "off_secondary": "Connector",
                   "def_primary": POA})
    assert T.matched_slots(p, {"point_of_attack", "shooting"}) == ["off1", "def1"]
    assert T.matched_slots(p, {"point_of_attack"}) == ["def1"]
    assert T.matched_slots(p, set()) == []


def test_role_skill_averages_matched_slots_then_falls_back():
    row = pd.Series({"off_primary": "Spot-up spacer", "off_primary_skill": 0.9,
                     "off_secondary": "", "off_secondary_skill": float("nan"),
                     "def_primary": POA, "def_primary_skill": 0.5})
    v, txt = T.role_skill(row, ["off1", "def1"])
    assert v == pytest.approx(0.7)
    assert txt == "Spot-up spacer 90%, Point-of-attack defender 50%"
    v, txt = T.role_skill(row, [])                    # position-only fit: overall average
    assert v == pytest.approx(0.7) and txt == "overall 70%"
    assert pd.isna(T.role_skill(None, ["off1"])[0])


def test_rank_blends_role_skill_with_pie():
    avail = _avail([{"player_name": "Fits", "nba_player_id": 1, "cap_hit": 2e6,
                     "pie_last": 9.0, "price_tier": "2 second-round picks",
                     "tax_change": 8e6}])
    roles = pd.DataFrame({"player_id": [1], "off_primary": ["Spot-up spacer"],
                          "off_secondary": [""], "def_primary": [POA], "f_is_big": [0]})
    team = pd.DataFrame({"player_name": ["W"], "nba_player_id": [99], "status": ["out_long"],
                         "expected_mpg": [30.0]})
    league = pd.DataFrame({"minutes": [600, 700, 800, 900], "pie": [6.0, 9.0, 12.0, 15.0]})
    skills = pd.DataFrame({"player_id": [1], "off_primary": ["Spot-up spacer"],
                           "off_primary_skill": [0.2], "off_secondary": [""],
                           "off_secondary_skill": [float("nan")], "def_primary": [POA],
                           "def_primary_skill": [0.9]})
    rs = pd.DataFrame([rs_row(player_id=1, point_of_attack=80.0, spot_up=70.0)])
    out = T.rank(avail, roles, NEEDS, team, league, skills, rs)
    # NEEDS asks for a point-of-attack defender, not a spacer: rated on defense only
    assert out.loc[0, "skill_pct"] == pytest.approx(0.9)
    assert out.loc[0, "skill_text"] == "Point-of-attack defender 90%"
    assert out.loc[0, "quality_pct"] == pytest.approx(0.7 * 0.9 + 0.3 * 0.5)
    without = T.rank(avail, roles, NEEDS, team, league, None, rs)  # no skills: PIE only
    assert without.loc[0, "quality_pct"] == pytest.approx(0.5)


# --- re-scoring for the app's sliders (step c7) --------------------------------------------

def _components():
    return pd.DataFrame({
        "player_name": ["NeedGuy", "GoodGuy"], "need_score": [1.0, 0.4],
        "skill_pct": [0.2, 0.95], "pie_pct": [0.3, 0.9], "price_score": [0.65, 0.65],
        "tax_score": [0.5, 0.5], "move_score": [0.5, 0.5]})


def test_score_targets_defaults_match_documented_weights():
    out = T.score_targets(_components()).set_index("player_name")
    q = 0.7 * 0.2 + 0.3 * 0.3
    cost = (0.65 + 0.5 + 0.5) / 3
    assert out.loc["NeedGuy", "quality_pct"] == pytest.approx(q)
    assert out.loc["NeedGuy", "score"] == pytest.approx(0.6 * 1.0 + 0.3 * q + 0.1 * cost)


def test_score_targets_weights_change_the_order_and_are_rescaled():
    base = T.score_targets(_components()).sort_values("score", ascending=False)
    assert base.iloc[0]["player_name"] == "NeedGuy"
    q_heavy = T.score_targets(_components(), {"need": 20, "quality": 80, "cost": 0})
    assert q_heavy.sort_values("score").iloc[-1]["player_name"] == "GoodGuy"
    same = T.score_targets(_components(), {"need": 6, "quality": 3, "cost": 1})
    assert list(same["score"]) == pytest.approx(list(base.sort_index()["score"]))


def test_score_targets_without_likelihood_drops_it_from_cost():
    c = _components().assign(move_score=float("nan"))
    out = T.score_targets(c)
    assert out.loc[0, "cost_score"] == pytest.approx((0.65 + 0.5) / 2)



def test_prefer_to_keep_player_in_package_halves_price_score():
    avail = _avail([
        {"player_name": "Clean", "nba_player_id": 1, "cap_hit": 2e6, "pie_last": 9.0,
         "price_tier": T.TIER_SEVERAL, "tax_change": 8e6, "uses_keep": ""},
        {"player_name": "Costly", "nba_player_id": 2, "cap_hit": 2e6, "pie_last": 9.0,
         "price_tier": T.TIER_SEVERAL, "tax_change": 8e6, "uses_keep": "Thomas Sorber"}])
    roles = pd.DataFrame({"player_id": [1, 2], "off_primary": ["Spot-up spacer"] * 2,
                          "off_secondary": ["", ""], "def_primary": [POA, POA],
                          "f_is_big": [0, 0]})
    team = pd.DataFrame({"player_name": ["W"], "nba_player_id": [99], "status": ["out_long"],
                         "expected_mpg": [30.0]})
    league = pd.DataFrame({"minutes": [600, 700, 800, 900], "pie": [6.0, 9.0, 12.0, 15.0]})
    out = T.rank(avail, roles, NEEDS, team, league).set_index("player_name")
    assert out.loc["Costly", "price_score"] == pytest.approx(
        out.loc["Clean", "price_score"] * T.KEEP_FACTOR)
    assert out.loc["Clean", "score"] > out.loc["Costly", "score"]


def test_weaker_families_are_a_light_tiebreak():
    fs = fs_of(rs_row(player_id=5, spot_up=90.0))
    assert T.weaker_fit(fs.loc[5], 25.0, NEEDS) == T.WEAKER_CAP     # shooting is "weaker"
    fit, lasting, weak = (pd.Series([20.0, 0.0]), pd.Series([20.0, 0.0]),
                          pd.Series([0.0, T.WEAKER_CAP * 1.5]))
    s = T.need_scores(fit, lasting, weak)
    assert s.iloc[0] == 1.0 and s.iloc[1] == pytest.approx(T.WEAKER_WITH_NEEDS)
    none = T.need_scores(pd.Series([0.0, 0.0]), pd.Series([0.0, 0.0]),
                         pd.Series([T.WEAKER_CAP * 1.5, 0.0]))
    assert list(none) == [T.WEAKER_NO_NEEDS, 0.0]                # small, never 1.0
