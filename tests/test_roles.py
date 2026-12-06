"""Role rules (src/roles.py) on synthetic players. No network, no real files needed."""
import pandas as pd
import pytest

from src import roles


def pt(pid, name, poss: dict, season="2025-26"):
    return pd.DataFrame([{"player_id": pid, "player_name": name, "play_type": k, "poss": v,
                          "season": season} for k, v in poss.items()])


def test_blend_counts_current_season_double():
    last = pt(1, "A", {"spot_up": 100, "isolation": 100})
    cur = pt(1, "A", {"isolation": 50}, "2026-27")
    b = roles.blend_playtypes(last, cur)
    assert b.loc[1, "isolation"] == 200 and b.loc[1, "spot_up"] == 100
    assert b.loc[1, "poss_blended"] == 300


def test_rookie_uses_current_season_only():
    b = roles.blend_playtypes(pt(1, "A", {"cut": 10}), pt(2, "R", {"cut": 80}, "2026-27"))
    assert b.loc[2, "poss_blended"] == 160


def row(**kw):
    base = {f: 0.0 for f in ["creation_share", "movement_share", "finisher_share", "post_up",
                             "spot_up", "cut", "cs_3pa_36", "drives_36", "slash_score"]}
    base.update({"usg_pct": 18.0, "ast_pct": 10.0, "usg_pct_max": 18.0, "is_big": 0,
                 "is_big_max": 0, "blk_per100": 0.5, "stl_per100": 1.0, "drb_pct": 10.0,
                 "deflections_36": 1.0, "contests_2pt_36": 2.0, "contests_3pt_36": 1.0})
    base.update(kw)
    if "usg_pct" in kw:
        base["usg_pct_max"] = kw["usg_pct"]
    if "is_big" in kw:
        base["is_big_max"] = kw["is_big"]
    return pd.Series(base)


def keys(r, rules=roles.OFFENSE):
    return [k for k, _ in roles.assign(r, rules)]


def test_primary_creator_replaces_secondary_and_leads():
    k = keys(row(creation_share=0.6, usg_pct=32, spot_up=0.35, cs_3pa_36=4))
    assert k[0] == "primary_creator"
    assert "secondary_creator" not in k and "offensive_hub" not in k


def test_secondary_creator_below_primary_bar():
    assert keys(row(creation_share=0.35, usg_pct=22))[0] == "secondary_creator"


def test_high_usage_hub_without_pnr_iso_load():
    k = keys(row(usg_pct=30, post_up=0.2, creation_share=0.2))
    assert k[:2] == ["offensive_hub", "post_hub"]


def test_spacer_needs_volume_not_just_spot_ups():
    assert "spot_up_spacer" in keys(row(spot_up=0.4, cs_3pa_36=5))
    assert "spot_up_spacer" not in keys(row(spot_up=0.4, cs_3pa_36=1))


def test_bigs_get_big_labels_not_wing_labels():
    big = row(is_big=1, spot_up=0.4, cs_3pa_36=5, finisher_share=0.5, slash_score=2)
    k = keys(big)
    assert "stretch_big" in k and "roll_lob_big" in k
    assert "spot_up_spacer" not in k and "slasher_cutter" not in k


def test_unknown_size_gets_neither_big_nor_wing_only_labels():
    r = row(spot_up=0.4, cs_3pa_36=5, finisher_share=0.5)
    r["is_big"], r["is_big_max"] = float("nan"), float("nan")
    k = keys(r)
    assert "stretch_big" not in k and "spot_up_spacer" not in k


def test_connector_needs_low_usage():
    assert "connector" in keys(row(ast_pct=22, usg_pct=16))
    assert "connector" not in keys(row(ast_pct=22, usg_pct=24))


def test_defense_rim_protector_supersedes_helper():
    k = keys(row(is_big=1, blk_per100=3, contests_2pt_36=9, drb_pct=24), roles.DEFENSE)
    assert k[0] == "rim_protector" and "help_rebounder" not in k


def test_active_hands_needs_both_deflections_and_steals():
    assert "hands_gambler" in keys(row(deflections_36=4, stl_per100=2.2), roles.DEFENSE)
    assert "hands_gambler" not in keys(row(deflections_36=4, stl_per100=1.0),
                                             roles.DEFENSE)


def test_label_players_thin_sample_says_so():
    f = pd.DataFrame([dict(row(), player_name="Thin", poss_blended=40, def_minutes=100,
                           role_group="wing")], index=pd.Index([9], name="player_id"))
    out = roles.label_players(f).iloc[0]
    assert out["off_primary"] == "Not enough data" and out["def_primary"] == "Not enough data"


def test_build_features_end_to_end_small():
    last = pd.concat([pt(1, "Shooter", {"spot_up": 300, "transition": 100}),
                      pt(2, "Big", {"pnr_roll_man": 150, "cut": 100, "putback": 60,
                                    "spot_up": 20})])
    league = pd.DataFrame({"player_id": [1, 2], "usg_pct": [16, 17], "ast_pct": [8, 9],
                           "blk_per100": [0.3, 2.8], "stl_per100": [1.0, 0.8],
                           "drb_pct": [9, 25], "role_group": ["wing", "big"],
                           "height": ["6-7", "7-0"], "position": ["F", "C"]})
    cs = pd.DataFrame({"player_id": [1, 2], "player_name": ["Shooter", "Big"],
                       "catch_shoot_fg3a": [250, 5], "minutes_tracking": [1500, 1500]})
    dr = pd.DataFrame({"player_id": [1, 2], "player_name": ["Shooter", "Big"],
                       "drives": [100, 20], "minutes_tracking": [1500, 1500]})
    hu = pd.DataFrame({"player_id": [1, 2], "player_name": ["Shooter", "Big"],
                       "deflections": [60, 30], "contested_shots_2pt": [100, 400],
                       "contested_shots_3pt": [120, 50], "minutes_tracking": [1500, 1500]})
    f = roles.build_features(last, None, league, cs, None, dr, None, hu, None,
                             names=cs[["player_id", "player_name"]])
    out = roles.label_players(f).set_index("player_name")
    assert out.loc["Shooter", "off_primary"] == "Spot-up spacer"
    assert out.loc["Big", "off_primary"] == "Roll / lob big"
    assert out.loc["Big", "def_primary"].startswith("Rim protector")
    assert f.loc[1, "cs_3pa_36"] == pytest.approx(6.0)


def test_point_of_attack_needs_tough_assignments_and_beats_active_hands():
    poa = row(deflections_36=4, stl_per100=2.2, opp_usg_pctile=0.9)
    gambler = row(deflections_36=4, stl_per100=2.2, opp_usg_pctile=0.6)   # the Hield case
    k = keys(poa, roles.DEFENSE)
    assert k[0] == "point_of_attack" and "hands_gambler" not in k
    assert keys(gambler, roles.DEFENSE)[0] == "hands_gambler"
    assert "point_of_attack" not in keys(row(is_big=1, opp_usg_pctile=0.95), roles.DEFENSE)
    assert "point_of_attack" not in keys(row(opp_usg_pctile=float("nan")), roles.DEFENSE)


def test_matchups_give_perimeter_percentile():
    last = pd.concat([pt(i, f"P{i}", {"spot_up": 200}) for i in (1, 2, 3, 4)])
    league = pd.DataFrame({"player_id": [1, 2, 3, 4], "usg_pct": [15] * 4, "ast_pct": [10] * 4,
                           "blk_per100": [0.5] * 4, "stl_per100": [1.0] * 4,
                           "drb_pct": [10] * 4, "role_group": ["wing", "wing", "guard", "big"],
                           "height": ["6-6"] * 4, "position": ["F"] * 4})
    m = pd.DataFrame({"def_player_id": [1, 2, 3, 4], "meets_minimum": [True] * 4,
                      "opp_usg_pct": [22.0, 19.0, 20.0, 25.0]})
    f = roles.build_features(last, None, league, None, None, None, None, None, None,
                             names=last[["player_id", "player_name"]], matchups=m)
    assert f.loc[1, "opp_usg_pctile"] == pytest.approx(2 / 3)
    assert pd.isna(f.loc[4, "opp_usg_pctile"])          # bigs aren't ranked against wings
