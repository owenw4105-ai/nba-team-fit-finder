"""Tests for roster scoring and the candidate–incumbent relationship heuristic."""
import numpy as np
import pandas as pd
import pytest

from src.config import COMPONENTS, DEFAULT_WEIGHTS
from src.feature_engineering import build_features
from src.fit_model import score_candidates
from src.recommendations import run_pipeline
from src.roster import (clean_roster, normalize_player_id, roster_profile, score_roster,
                        suggest_relationship)


def make_league(n_per_group: int = 12, seed: int = 7) -> pd.DataFrame:
    """A small fake league with every column the model reads."""
    rng = np.random.default_rng(seed)
    rows, pid = [], 100
    for group in ["guard", "wing", "big"]:
        for _ in range(n_per_group):
            pid += 1
            fg3a = int(rng.integers(20, 500))
            rows.append({
                "player_id": pid, "player_name": f"P{pid}", "team": "AAA", "position": "G",
                "role_group": group, "age": 25, "games": 60,
                "minutes": float(rng.integers(900, 2600)),
                "fg3a": fg3a, "fg3_pct": rng.uniform(0.28, 0.42),
                "fg3a_per100": rng.uniform(1, 14), "fta": int(rng.integers(30, 300)),
                "ft_pct": rng.uniform(0.6, 0.9), "ts_pct": rng.uniform(0.52, 0.64),
                "ast_pct": rng.uniform(5, 35), "tov_pct": rng.uniform(7, 15),
                "stl_per100": rng.uniform(0.8, 2.5), "blk_per100": rng.uniform(0.1, 3),
                "d_fga": float(rng.integers(200, 900)), "d_fg_diff": rng.uniform(-4, 4),
                "orb_pct": rng.uniform(1, 12), "drb_pct": rng.uniform(8, 25),
                "usg_pct": rng.uniform(12, 30), "pie": rng.uniform(6, 15),
                "season": "2025-26", "source": "fake", "retrieved_date": "2026-10-13",
                "data_status": "OBSERVED"})
    df = pd.DataFrame(rows)
    # Two low-minute players for the sample-status tests.
    df.loc[0, "minutes"] = 300.0     # insufficient
    df.loc[1, "minutes"] = 650.0     # small sample
    return df


def ref_of(league):
    return league[league["minutes"] >= 500]


def roster_of(ids, names=None):
    names = names or [f"R{i}" for i in range(len(ids))]
    return pd.DataFrame({"player_id": ids, "player_name": names, "position": "G",
                         "roster_season": "2026-27", "source": "fake",
                         "retrieved_date": "2026-10-13"})


# ------------------------------------------------------------ reuse of the existing model
def test_roster_scores_identical_to_existing_pipeline():
    league = make_league()
    ids = [105, 117, 130]
    out, _ = score_roster(roster_of(ids), league, DEFAULT_WEIGHTS, reference=ref_of(league))

    subset = league[league.player_id.isin(ids)]
    direct = score_candidates(build_features(subset, reference=ref_of(league)), DEFAULT_WEIGHTS)
    via_app = run_pipeline(subset, DEFAULT_WEIGHTS, reference=ref_of(league))
    for pid in ids:
        mine = out[out.player_key == str(pid)].iloc[0]
        d = direct[direct.player_id == pid].iloc[0]
        a = via_app[via_app.player_id == pid].iloc[0]
        assert mine["fit_score"] == d["fit_score"] == a["fit_score"]
        for c in COMPONENTS:
            assert mine[c] == d[c]


def test_score_does_not_depend_on_who_else_is_on_the_roster():
    league = make_league()
    alone, _ = score_roster(roster_of([117]), league, DEFAULT_WEIGHTS, reference=ref_of(league))
    crowd, _ = score_roster(roster_of([117, 105, 130, 133]), league, DEFAULT_WEIGHTS,
                            reference=ref_of(league))
    a = alone[alone.player_key == "117"].iloc[0]
    b = crowd[crowd.player_key == "117"].iloc[0]
    assert a["fit_score"] == b["fit_score"]


def test_group_toggle_is_respected():
    league = make_league()
    on, _ = score_roster(roster_of([117]), league, DEFAULT_WEIGHTS, use_groups=True)
    off, _ = score_roster(roster_of([117]), league, DEFAULT_WEIGHTS, use_groups=False)
    assert on.loc[0, "rebounding"] != off.loc[0, "rebounding"]


# ------------------------------------------------------------ missing data & samples
def test_rookie_without_stats_is_kept_but_not_scored():
    league = make_league()
    out, _ = score_roster(roster_of([117, 999999], ["Vet", "Rookie"]), league, DEFAULT_WEIGHTS)
    rookie = out[out.player_name == "Rookie"].iloc[0]
    assert len(out) == 2
    assert rookie["sample_status"] == "no_stats" and not rookie["scored"]
    assert pd.isna(rookie["fit_score"])
    assert all(pd.isna(rookie[c]) for c in COMPONENTS)   # NaN, never 0


def test_insufficient_sample_is_listed_with_minutes_but_no_score():
    league = make_league()
    out, _ = score_roster(roster_of([101]), league, DEFAULT_WEIGHTS)   # 300 min
    row = out.iloc[0]
    assert row["sample_status"] == "insufficient"
    assert row["minutes"] == 300.0
    assert pd.isna(row["fit_score"]) and all(pd.isna(row[c]) for c in COMPONENTS)


def test_small_sample_is_scored_and_flagged():
    league = make_league()
    out, _ = score_roster(roster_of([102]), league, DEFAULT_WEIGHTS)   # 650 min
    row = out.iloc[0]
    assert row["sample_status"] == "small" and row["scored"]
    assert pd.notna(row["fit_score"])


def test_all_unscored_roster_does_not_crash_and_has_no_zeros():
    league = make_league()
    out, _ = score_roster(roster_of([101, 888888]), league, DEFAULT_WEIGHTS)
    assert not out["scored"].any()
    assert out["fit_score"].isna().all()
    assert np.isnan(roster_profile(out)).all()


def test_unscored_players_sort_after_scored_players():
    league = make_league()
    out, _ = score_roster(roster_of([999999, 101, 117, 130]), league, DEFAULT_WEIGHTS)
    flags = out["scored"].tolist()
    assert flags == sorted(flags, reverse=True)


# ------------------------------------------------------------ IDs, duplicates, bad records
def test_normalize_player_id_handles_types_and_garbage():
    s = pd.Series([1628983, 1628983.0, "1628983", " 42 ", None, "abc", -5, 3.5])
    assert normalize_player_id(s).tolist() == ["1628983", "1628983", "1628983", "42",
                                               None, None, None, None]


def test_ids_match_across_int_float_and_string():
    league = make_league()
    out, _ = score_roster(roster_of(["117", 130.0, 133]), league, DEFAULT_WEIGHTS)
    assert out["scored"].all()


def test_duplicate_roster_rows_are_removed_and_reported():
    r, issues = clean_roster(roster_of([117, "117", 130], ["A", "A again", "B"]))
    assert len(r) == 2
    assert any("duplicate" in i for i in issues)


def test_invalid_ids_are_kept_and_reported():
    league = make_league()
    out, issues = score_roster(roster_of([117, None, "abc"], ["Ok", "No ID", "Bad ID"]),
                               league, DEFAULT_WEIGHTS)
    assert len(out) == 3
    bad = out[out.player_name.isin(["No ID", "Bad ID"])]
    assert (bad["sample_status"] == "invalid_id").all() and bad["fit_score"].isna().all()
    assert sum("invalid player ID" in i for i in issues) == 2


def test_duplicate_league_rows_do_not_duplicate_roster_players():
    league = make_league()
    league = pd.concat([league, league[league.player_id == 117]], ignore_index=True)
    out, issues = score_roster(roster_of([117]), league, DEFAULT_WEIGHTS)
    assert len(out) == 1
    assert any("duplicate" in i for i in issues)


def test_stats_team_is_kept_separate_from_current_roster():
    league = make_league()
    league.loc[league.player_id == 117, "team"] = "BOS"
    out, _ = score_roster(roster_of([117], ["Newcomer"]), league, DEFAULT_WEIGHTS)
    row = out.iloc[0]
    assert row["stats_team"] == "BOS"
    assert row["player_name"] == "Newcomer"        # roster name, not overwritten by stats
    assert row["roster_season"] == "2026-27"


# ------------------------------------------------------------ team profile
def test_roster_profile_is_minutes_weighted_over_scored_players_only():
    df = pd.DataFrame({"scored": [True, True, False], "minutes": [3000, 1000, 2000],
                       **{c: [80.0, 40.0, 0.0] for c in COMPONENTS}})
    prof = roster_profile(df)
    assert prof["shooting"] == pytest.approx(70.0)   # (80*3000 + 40*1000) / 4000


# ------------------------------------------------------------ relationship heuristic
def okc(rows):
    base = {"scored": True, "role_group": "wing", "usg_pct": 18.0, "minutes": 1500}
    df = pd.DataFrame([{**base, **r} for r in rows])
    df["player_key"] = df["player_key"].astype(str)
    return df


def cand(**comps):
    base = {"player_id": 5, "role_group": "wing", **{c: 50.0 for c in COMPONENTS}}
    return pd.Series({**base, **comps})


def test_close_profile_is_potential_replacement():
    o = okc([{"player_key": "1", "player_name": "Inc", **{c: 55.0 for c in COMPONENTS}}])
    rel = suggest_relationship(cand(), o)
    assert rel.kind == "Potential replacement" and rel.incumbent_name == "Inc"
    assert rel.gap == pytest.approx(5.0)


def test_primary_creators_are_not_replacement_targets():
    o = okc([{"player_key": "1", "player_name": "Star", "usg_pct": 31.0,
              **{c: 50.0 for c in COMPONENTS}}])
    rel = suggest_relationship(cand(), o)
    assert rel.kind != "Potential replacement"


def test_new_strength_is_complementary_addition():
    o = okc([{"player_key": "1", "player_name": "Inc",
              **{c: 20.0 for c in COMPONENTS}, "shooting": 40.0}])
    rel = suggest_relationship(cand(shooting=85.0), o)
    assert rel.kind == "Complementary addition"
    assert rel.added_skills == ["Shooting"]


def test_strength_the_group_already_has_is_not_complementary():
    o = okc([{"player_key": "1", "player_name": "Inc", **{c: 10.0 for c in COMPONENTS},
              "shooting": 90.0}])
    rel = suggest_relationship(cand(shooting=85.0), o)
    assert rel.kind == "Unclear role"


def test_missing_components_or_empty_group_give_unclear_role():
    o = okc([{"player_key": "1", "player_name": "Inc", **{c: 50.0 for c in COMPONENTS}}])
    assert suggest_relationship(cand(defense=np.nan), o).kind == "Unclear role"
    assert suggest_relationship(cand(role_group="big"), o).kind == "Unclear role"


def test_candidate_is_never_compared_with_himself():
    o = okc([{"player_key": "5", "player_name": "Same guy", **{c: 50.0 for c in COMPONENTS}}])
    rel = suggest_relationship(cand(), o)
    assert rel.incumbent_key != "5"


# ------------------------------------------------------------ malformed rosters
def test_empty_roster_returns_empty_frame_without_crashing():
    league = make_league()
    out, issues = score_roster(roster_of([]), league, DEFAULT_WEIGHTS)
    assert out.empty and issues == []


def test_roster_with_only_id_and_name_still_scores():
    league = make_league()
    bare = pd.DataFrame({"player_id": [117, 999999], "player_name": ["A", "B"]})
    out, _ = score_roster(bare, league, DEFAULT_WEIGHTS)
    assert out.set_index("player_name").loc["A", "scored"]
    assert out.set_index("player_name").loc["B", "sample_status"] == "no_stats"


# ------------------------------------------------------------ parity beyond the defaults
@pytest.mark.parametrize("scenario", ["Prioritize shooting & spacing",
                                      "Prioritize defensive versatility"])
@pytest.mark.parametrize("use_groups", [True, False])
def test_roster_scores_match_candidate_pipeline_for_any_weights_and_grouping(scenario,
                                                                             use_groups):
    from src.config import SCENARIOS
    league, w = make_league(), SCENARIOS[scenario]
    ids = [105, 117, 130]
    out, _ = score_roster(roster_of(ids), league, w, use_groups=use_groups,
                          reference=ref_of(league))
    via_app = run_pipeline(league[league.player_id.isin(ids)], w, use_groups=use_groups,
                           reference=ref_of(league))
    for pid in ids:
        mine = out[out.player_key == str(pid)].iloc[0]
        theirs = via_app[via_app.player_id == pid].iloc[0]
        assert mine["fit_score"] == theirs["fit_score"]
        assert all(mine[c] == theirs[c] for c in COMPONENTS)


def test_candidate_position_override_decides_which_okc_group_he_is_compared_with():
    # Stats say wing, the candidate file overrides him to big: he is compared with OKC's bigs.
    o = okc([{"player_key": "1", "player_name": "Wing", "role_group": "wing",
              **{c: 50.0 for c in COMPONENTS}},
             {"player_key": "2", "player_name": "Big", "role_group": "big",
              **{c: 52.0 for c in COMPONENTS}}])
    rel = suggest_relationship(cand(role_group="big"), o)
    assert rel.incumbent_name == "Big"


# ------------------------------------------------------------ rule boundaries (unchanged rules)
def test_usage_exactly_at_cap_is_still_a_role_player():
    o = okc([{"player_key": "1", "player_name": "Inc", "usg_pct": 22.0,
              **{c: 55.0 for c in COMPONENTS}}])
    assert suggest_relationship(cand(), o).kind == "Potential replacement"


def test_incumbent_with_missing_usage_is_not_a_replacement_target():
    o = okc([{"player_key": "1", "player_name": "Inc", "usg_pct": np.nan,
              **{c: 55.0 for c in COMPONENTS}}])
    assert suggest_relationship(cand(), o).kind != "Potential replacement"


def test_gap_exactly_at_threshold_is_replacement_and_just_over_is_not():
    at = okc([{"player_key": "1", "player_name": "Inc", **{c: 65.0 for c in COMPONENTS}}])
    over = okc([{"player_key": "1", "player_name": "Inc", **{c: 65.1 for c in COMPONENTS}}])
    assert suggest_relationship(cand(), at).kind == "Potential replacement"
    assert suggest_relationship(cand(), over).kind != "Potential replacement"


def test_strength_threshold_is_inclusive_for_candidate_and_group():
    o = okc([{"player_key": "1", "player_name": "Inc", **{c: 10.0 for c in COMPONENTS}}])
    assert suggest_relationship(cand(shooting=70.0), o).added_skills == ["Shooting"]
    o70 = okc([{"player_key": "1", "player_name": "Inc", **{c: 10.0 for c in COMPONENTS},
                "shooting": 70.0}])
    assert suggest_relationship(cand(shooting=90.0), o70).kind == "Unclear role"


# ------------------------------------------------------------ explanation text
def test_replacement_text_counts_components_and_is_framed_as_model_based():
    o = okc([{"player_key": "1", "player_name": "Inc", **{c: 55.0 for c in COMPONENTS},
              "shooting": 40.0, "defense": 40.0}])
    rel = suggest_relationship(cand(), o)        # candidate is 50 everywhere
    assert rel.kind == "Potential replacement" and rel.higher_count == 2
    assert "higher than Inc in 2 of 5 components" in rel.reason
    assert "model-based comparison" in rel.reason


def test_replacement_text_flags_a_downgrade_in_every_component():
    o = okc([{"player_key": "1", "player_name": "Inc", **{c: 55.0 for c in COMPONENTS}}])
    rel = suggest_relationship(cand(), o)
    assert rel.higher_count == 0 and "lower or equal in all five" in rel.reason


def test_complementary_text_names_other_positions_and_flags_thin_group():
    o = okc([{"player_key": "1", "player_name": "Wing1", **{c: 20.0 for c in COMPONENTS}},
             {"player_key": "2", "player_name": "Stopper", "role_group": "guard",
              **{c: 20.0 for c in COMPONENTS}, "defense": 90.0},
             {"player_key": "3", "player_name": "Rim", "role_group": "big",
              **{c: 20.0 for c in COMPONENTS}, "defense": 75.0}])
    rel = suggest_relationship(cand(defense=85.0), o)
    assert rel.kind == "Complementary addition"
    assert rel.cross_group["Defense"] == ["Stopper (guard, 90)", "Rim (big, 75)"]
    assert "Stopper (guard, 90)" in rel.reason and "another position" in rel.reason
    assert "Only 1 OKC wing has a sufficient sample" in rel.reason


def test_complementary_text_without_cross_position_cover_or_thin_group():
    o = okc([{"player_key": str(i), "player_name": f"W{i}", **{c: 20.0 for c in COMPONENTS}}
             for i in range(1, 4)])
    rel = suggest_relationship(cand(defense=85.0), o)
    assert rel.kind == "Complementary addition" and rel.cross_group["Defense"] == []
    assert "No OKC player at another position" in rel.reason
    assert "thin" not in rel.reason
