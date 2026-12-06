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
