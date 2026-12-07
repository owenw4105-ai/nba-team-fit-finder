"""Target ranking (src/targets.py) on synthetic inputs. No network."""
import pandas as pd
import pytest

from src import targets as T

NEEDS = pd.DataFrame([
    {"horizon": "now", "need": "Point-of-attack defender (guards top options)",
     "kind": "vacated minutes", "minutes": 55.0, "short_term_only": False},
    {"horizon": "now", "need": "Rim protector (blocks + 2PT contests)",
     "kind": "vacated minutes", "minutes": 29.0, "short_term_only": True},
    {"horizon": "now", "need": "rim_protector", "kind": "checklist", "minutes": float("nan"),
     "short_term_only": False},
])
POS = {"perimeter": {"minutes": 55.0, "short": False, "players": ["W"]},
       "big": {"minutes": 29.0, "short": True, "players": ["B"]}}


def player(**kw):
    base = {"off_primary": "Spot-up spacer", "off_secondary": "", "def_primary": "",
            "is_big": 0}
    base.update(kw)
    return pd.Series(base)


def test_role_match_counts_minutes_and_lasting_excludes_until_return():
    fit, lasting, why = T.need_fit(
        player(def_primary="Point-of-attack defender (guards top options)"),
        NEEDS[NEEDS["horizon"] == "now"], POS)
    assert fit == pytest.approx(55 + 0.5 * 55)          # role + perimeter position credit
    assert lasting == pytest.approx(55 + 0.5 * 55)
    big_fit, big_lasting, _ = T.need_fit(
        player(is_big=1, def_primary="Rim protector (blocks + 2PT contests)"), NEEDS, POS)
    assert big_fit == pytest.approx(29 + 15 + 0.5 * 29)
    assert big_lasting == pytest.approx(15)               # the 29-minute need ends soon


def test_secondary_role_gets_partial_credit():
    fit, _, _ = T.need_fit(player(off_primary="Connector", off_secondary="Spot-up spacer"),
                           pd.DataFrame([{"need": "Spot-up spacer", "kind": "vacated minutes",
                                          "minutes": 20.0, "short_term_only": False}]),
                           {"perimeter": {"minutes": 0, "short": True, "players": []},
                            "big": {"minutes": 0, "short": True, "players": []}})
    assert fit == pytest.approx(T.SECONDARY_CREDIT * 20)


def test_position_only_player_still_registers_with_reason():
    fit, _, why = T.need_fit(player(off_primary="Role player (no clear role)"), NEEDS, POS)
    assert fit == pytest.approx(0.5 * 55) and why == ["perimeter minutes (W)"]


def test_unknown_size_gets_no_position_credit():
    fit, _, _ = T.need_fit(player(off_primary="Role player (no clear role)",
                                  is_big=float("nan")), NEEDS, POS)
    assert fit == 0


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
    out = T.rank(avail, roles, NEEDS, team, league)
    assert list(out["player_name"]) == ["Fits", "NoFit"]
    assert out.loc[0, "quality_pct"] == pytest.approx(0.5)


def test_tax_wording():
    assert T._tax(9_000_000) == "tax +$9.0M"
    assert T._tax(-2_300_000) == "saves $2.3M in tax"


# --- role skill in quality (step c5) --------------------------------------------------------

POA = "Point-of-attack defender (guards top options)"


def test_matched_slots_vacated_and_checklist():
    needs = pd.DataFrame({"kind": ["vacated minutes", "checklist"],
                          "need": [POA, "shooters"]})
    p = pd.Series({"off_primary": "Spot-up spacer", "off_secondary": "Connector",
                   "def_primary": POA})
    assert T.matched_slots(p, needs) == ["off1", "def1"]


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
    out = T.rank(avail, roles, NEEDS, team, league, skills)
    # NEEDS asks for a point-of-attack defender, not a spacer: rated on defense only
    assert out.loc[0, "skill_pct"] == pytest.approx(0.9)
    assert out.loc[0, "skill_text"] == "Point-of-attack defender 90%"
    assert out.loc[0, "quality_pct"] == pytest.approx(0.7 * 0.9 + 0.3 * 0.5)
    without = T.rank(avail, roles, NEEDS, team, league)          # no skills file: PIE only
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
