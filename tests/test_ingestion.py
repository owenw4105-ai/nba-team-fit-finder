"""Tests for the transform layer, using small fake NBA.com-shaped tables."""
import json
from datetime import date

import numpy as np
import pandas as pd
import pytest

from src.build_candidates import build, is_verified, normalize_name, resolve_ids
import src.data_ingestion as di
from src.data_ingestion import (check_columns, height_to_inches, role_group_from,
                                to_fraction, to_percent_points, transform_league,
                                ts_fraction)


def fake_raw(ast_scale=1.0):
    ids = [1, 2, 3]
    totals = pd.DataFrame({
        "PLAYER_ID": ids, "PLAYER_NAME": ["Al Guard", "Bo Wing", "Cy Center"],
        "TEAM_ID": [10, 20, 1610612760], "TEAM_ABBREVIATION": ["AAA", "BBB", "OKC"],
        "AGE": [25, 28, 31], "GP": [70, 60, 50], "MIN": [2000, 1500, 900],
        "FG3A": [300, 250, 0], "FG3_PCT": [0.38, 0.36, 0.0],
        "FTA": [150, 100, 80], "FT_PCT": [0.85, 0.80, 0.60],
        "retrieved_date": "2026-10-13"})
    per100 = pd.DataFrame({"PLAYER_ID": ids, "FG3A": [9.0, 8.0, 0.0],
                           "STL": [1.5, 1.8, 1.0], "BLK": [0.3, 0.6, 2.5]})
    adv = pd.DataFrame({"PLAYER_ID": ids,
                        "AST_PCT": np.array([0.25, 0.10, 0.08]) * ast_scale,
                        "TM_TOV_PCT": [12.0, 10.0, 14.0], "TS_PCT": [0.58, 0.60, 0.65],
                        "USG_PCT": [0.22, 0.17, 0.15], "OREB_PCT": [0.02, 0.04, 0.12],
                        "DREB_PCT": [0.10, 0.14, 0.25], "PIE": [0.11, 0.10, 0.09]})
    index = pd.DataFrame({"PERSON_ID": ids, "POSITION": ["G", "F", "C"],
                          "HEIGHT": ["6-3", "6-7", "7-0"]})
    defense = pd.DataFrame({"CLOSE_DEF_PERSON_ID": [1, 2], "D_FGA": [500, 400],
                            "PCT_PLUSMINUS": [-0.02, 0.01]})
    return {"totals": totals, "per100": per100, "advanced": adv,
            "player_index": index, "defense": defense}


# ------------------------------------------------------------ scale handling
def test_to_percent_points_detects_fractions():
    assert to_percent_points(pd.Series([0.25, 0.10])).tolist() == pytest.approx([25, 10])
    assert to_percent_points(pd.Series([25.0, 10.0])).tolist() == pytest.approx([25, 10])


def test_to_fraction_detects_percentages():
    assert to_fraction(pd.Series([38.0, 40.0])).tolist() == pytest.approx([0.38, 0.40])
    assert to_fraction(pd.Series([0.38])).tolist() == pytest.approx([0.38])


def test_to_fraction_rejects_values_impossible_on_either_scale():
    with pytest.raises(ValueError, match="FT_PCT.*outside 0-1"):
        to_fraction(pd.Series([80.0, 150.0]), "FT_PCT")
    with pytest.raises(ValueError, match="FG3_PCT"):
        to_fraction(pd.Series([0.38, -0.1]), "FG3_PCT")


def test_to_fraction_keeps_missing_values_missing():
    out = to_fraction(pd.Series([0.38, np.nan]))
    assert out.iloc[0] == pytest.approx(0.38) and pd.isna(out.iloc[1])
    assert to_fraction(pd.Series([np.nan, np.nan])).isna().all()


def test_ts_pct_above_1_is_valid_and_never_rescaled():
    # Tiny samples (and-ones, free throws only) push TS% above 1. The old rule divided
    # the whole column by 100 as soon as one value passed 1.5; now nothing is rescaled.
    vals = [0.58, 1.136, 1.39, 0.0]
    assert ts_fraction(pd.Series(vals)).tolist() == pytest.approx(vals)


def test_ts_pct_on_an_unclear_scale_fails_loudly():
    with pytest.raises(ValueError, match="TS_PCT.*outside 0-1.5"):
        ts_fraction(pd.Series([58.0, 60.0]))


def test_transform_is_scale_invariant():
    a = transform_league(fake_raw(ast_scale=1), "2025-26")
    b = transform_league(fake_raw(ast_scale=100), "2025-26")
    assert a["ast_pct"].tolist() == pytest.approx(b["ast_pct"].tolist())


def test_ts_pct_with_a_tiny_sample_outlier_keeps_everyone_else_unchanged():
    raw = fake_raw()
    raw["advanced"] = raw["advanced"].assign(TS_PCT=[0.58, 0.60, 1.4])
    df = transform_league(raw, "2025-26")
    assert df.sort_values("player_id")["ts_pct"].tolist() == pytest.approx([0.58, 0.60, 1.4])


# ------------------------------------------------------------ positions
@pytest.mark.parametrize("pos,height,expected", [
    ("G", "6-3", "guard"), ("G-F", "6-6", "wing"), ("F", "6-7", "wing"),
    ("F", "6-10", "big"), ("F-C", "6-9", "big"), ("C", "7-0", "big"),
])
def test_role_group_mapping(pos, height, expected):
    assert role_group_from(pos, height_to_inches(height)) == expected


def test_role_group_unknown_is_nan():
    assert pd.isna(role_group_from(None)) and pd.isna(role_group_from(""))
    assert np.isnan(height_to_inches("tall"))


# ------------------------------------------------------------ transform
def test_transform_league_schema_and_provenance():
    df = transform_league(fake_raw(), "2025-26")
    assert len(df) == 3
    for col in ["player_id", "season", "source", "retrieved_date", "data_status",
                "role_group", "fg3_pct", "ast_pct", "d_fg_diff", "pie"]:
        assert col in df.columns
    assert (df["data_status"] == "OBSERVED").all()
    assert df.loc[df.player_id == 1, "ast_pct"].iloc[0] == pytest.approx(25.0)
    assert df.loc[df.player_id == 1, "d_fg_diff"].iloc[0] == pytest.approx(-2.0)


def test_zero_attempts_means_missing_not_zero_percent():
    df = transform_league(fake_raw(), "2025-26")
    assert pd.isna(df.loc[df.player_id == 3, "fg3_pct"].iloc[0])


def test_missing_defense_table_is_tolerated():
    raw = fake_raw()
    del raw["defense"]
    df = transform_league(raw, "2025-26")
    assert df["d_fg_diff"].isna().all()


def test_schema_change_fails_loudly():
    raw = fake_raw()
    raw["advanced"] = raw["advanced"].drop(columns=["USG_PCT"])
    with pytest.raises(ValueError, match="USG_PCT"):
        check_columns(raw)


# ------------------------------------------------------------ candidates
def test_normalize_name():
    assert normalize_name("Luka Dončić") == "luka doncic"
    assert normalize_name("Gary Payton II") == "gary payton"
    assert normalize_name("De'Aaron Fox") == "de aaron fox"


def test_resolve_ids_by_name_and_id_and_reports_problems():
    league = pd.DataFrame({"player_id": [1, 2, 3],
                           "player_name": ["Al Guard", "Same Name", "Same Name"]})
    manual = pd.DataFrame({"player_id": [np.nan, np.nan, 3, np.nan],
                           "player_name": ["al guard", "Same Name", "anything", "Nobody"]})
    ids, problems = resolve_ids(manual, league)
    assert ids.iloc[0] == 1 and ids.iloc[2] == 3
    assert pd.isna(ids.iloc[1]) and pd.isna(ids.iloc[3])
    assert any("2 players share" in p for p in problems)
    assert any("no match" in p for p in problems)


def test_verification_requires_sources_and_recent_date():
    today = date(2026, 10, 13)
    good = {"contract_source_url": "https://a", "availability_source_url": "https://b",
            "last_verified": "2026-10-01"}
    assert is_verified(pd.Series(good), today)
    assert not is_verified(pd.Series({**good, "last_verified": "2026-08-01"}), today)
    assert not is_verified(pd.Series({**good, "availability_source_url": ""}), today)
    assert not is_verified(pd.Series({**good, "last_verified": None}), today)


def test_build_joins_stats_and_flags_okc_players():
    league = transform_league(fake_raw(), "2025-26")
    manual = pd.DataFrame({"player_name": ["Bo Wing", "Cy Center", "Ghost"],
                           "role_group_override": [None, None, None],
                           "salary_musd": [10.0, 5.0, 1.0]})
    out, problems = build(manual, league, today=date(2026, 10, 13))
    assert set(out["player_name"]) == {"Bo Wing", "Cy Center"}
    assert not out["status_verified"].any()
    assert any("Ghost" in p for p in problems)
    assert any("OKC" in p for p in problems)
    assert out.loc[out.player_name == "Bo Wing", "salary_musd"].iloc[0] == 10.0


def test_role_group_override_wins():
    league = transform_league(fake_raw(), "2025-26")
    manual = pd.DataFrame({"player_name": ["Bo Wing"], "role_group_override": ["big"]})
    out, _ = build(manual, league)
    assert out["role_group"].iloc[0] == "big"


def test_built_candidates_pass_app_validation(tmp_path):
    from src.data_validation import load_candidates
    league = transform_league(fake_raw(), "2025-26")
    manual = pd.DataFrame({"player_name": ["Al Guard", "Bo Wing"],
                           "availability_confidence": ["high", "low"],
                           "asset_cost_category": ["low", "medium"]})
    out, _ = build(manual, league)
    path = tmp_path / "c.csv"
    out.to_csv(path, index=False)
    _, report = load_candidates(path)
    assert report.ok, report.errors


def test_current_team_overrides_stats_team():
    league = transform_league(fake_raw(), "2025-26")
    manual = pd.DataFrame({"player_name": ["Bo Wing", "Al Guard"],
                           "current_team": ["DET", None]})
    out, _ = build(manual, league)
    bo = out[out.player_name == "Bo Wing"].iloc[0]
    al = out[out.player_name == "Al Guard"].iloc[0]
    assert bo["team"] == "DET" and bo["stats_team"] == "BBB"
    assert al["team"] == "AAA"


# ------------------------------------------------------------ provenance date
def test_retrieved_date_comes_from_the_argument_when_raw_tables_carry_none():
    raw = fake_raw()
    raw["totals"] = raw["totals"].drop(columns="retrieved_date")
    assert (transform_league(raw, "2025-26", "2026-10-15")["retrieved_date"]
            == "2026-10-15").all()
    assert (transform_league(raw, "2025-26")["retrieved_date"] == "unknown").all()


def test_legacy_raw_files_with_a_date_column_still_rebuild_identically():
    legacy = transform_league(fake_raw(), "2025-26")           # date column 2026-10-13
    raw = fake_raw()
    raw["totals"] = raw["totals"].drop(columns="retrieved_date")
    new = transform_league(raw, "2025-26", "2026-10-13")       # date from manifest
    pd.testing.assert_frame_equal(legacy, new)


# ------------------------------------------------------------ fetch layer (no network)
class _FakeResponse:
    def __init__(self, text):
        self._text = text

    def get_response(self):
        return self._text


class _FakeEndpoint:
    def __init__(self, name, df):
        self.endpoint = name
        self.parameters = {"Season": "2025-26"}
        self._df = df
        self.nba_response = _FakeResponse(json.dumps(
            {"resultSets": [{"headers": list(df.columns), "rowSet": df.values.tolist()}]},
            indent=1) + "\n ")                               # odd spacing kept verbatim

    def get_data_frames(self):
        return [self._df.copy()]


@pytest.fixture
def fake_league_api(monkeypatch, tmp_path):
    from nba_api.stats.endpoints import (leaguedashplayerstats, leaguedashptdefend,
                                         playerindex)
    raw = fake_raw()
    raw["totals"] = raw["totals"].drop(columns="retrieved_date")   # as NBA.com sends it
    state = {"fail": set()}

    def player_stats(**kw):
        name = ("advanced" if kw["measure_type_detailed_defense"] == "Advanced" else
                "per100" if kw["per_mode_detailed"] == "Per100Possessions" else "totals")
        if name in state["fail"]:
            raise ConnectionError("simulated outage")
        return _FakeEndpoint(name, raw[name])

    def defense(**kw):
        if "defense" in state["fail"]:
            raise ConnectionError("simulated outage")
        return _FakeEndpoint("defense", raw["defense"])

    monkeypatch.setattr(leaguedashplayerstats, "LeagueDashPlayerStats", player_stats)
    monkeypatch.setattr(playerindex, "PlayerIndex",
                        lambda **kw: _FakeEndpoint("player_index", raw["player_index"]))
    monkeypatch.setattr(leaguedashptdefend, "LeagueDashPtDefend", defense)
    monkeypatch.setattr(di, "RAW_DIR", tmp_path / "raw")
    monkeypatch.setattr(di, "_call_with_retries", lambda req, label: req())
    return {"raw": raw, "state": state, "dir": tmp_path / "raw" / "2025-26"}


def test_raw_files_are_unmodified_copies_and_metadata_is_separate(fake_league_api):
    frames, manifest = di.fetch_raw("2025-26", pause=0)
    folder = fake_league_api["dir"]
    for name in di.RAW_FILES:
        saved = pd.read_csv(folder / f"{name}.csv")
        assert list(saved.columns) == list(fake_league_api["raw"][name].columns)
        assert "retrieved_date" not in saved.columns
        body = (folder / f"{name}.response.json").read_text(encoding="utf-8")
        assert body.endswith("\n ")                      # byte-for-byte, odd spacing kept
    on_disk = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    assert on_disk == manifest
    assert on_disk["season"] == "2025-26" and on_disk["retrieved_date"]
    assert on_disk["retrieved_at"] and on_disk["nba_api_version"]
    assert set(on_disk["tables"]) == set(di.RAW_FILES)
    assert on_disk["tables"]["totals"]["rows"] == 3


def test_fresh_download_and_offline_rebuild_give_the_same_league_file(fake_league_api):
    frames, manifest = di.fetch_raw("2025-26", pause=0)
    fresh = transform_league(frames, "2025-26", manifest["retrieved_date"])
    rebuilt = transform_league(di.load_raw("2025-26"), "2025-26",
                               di.read_manifest("2025-26")["retrieved_date"])
    pd.testing.assert_frame_equal(fresh, rebuilt)


def test_failed_required_table_leaves_previous_raw_files_untouched(fake_league_api):
    di.fetch_raw("2025-26", pause=0)
    folder = fake_league_api["dir"]
    before = {p.name: p.read_bytes() for p in folder.iterdir()}
    fake_league_api["state"]["fail"] = {"advanced"}
    with pytest.raises(ConnectionError):
        di.fetch_raw("2025-26", pause=0)
    assert {p.name: p.read_bytes() for p in folder.iterdir()} == before


def test_skipped_optional_table_is_recorded_and_stale_file_ignored(fake_league_api):
    di.fetch_raw("2025-26", pause=0)                       # first download has defense
    fake_league_api["state"]["fail"] = {"defense"}

    def no_defense(req, label):
        if label == "defense":
            raise RuntimeError("defense failed after 3 attempts")
        return req()
    di._call_with_retries = no_defense                     # restored by monkeypatch
    frames, manifest = di.fetch_raw("2025-26", pause=0)
    assert "defense" not in frames and manifest["skipped_optional"] == ["defense"]
    assert (fake_league_api["dir"] / "defense.csv").exists()   # old file not deleted
    assert "defense" not in di.load_raw("2025-26")              # ...but not used


def test_legacy_raw_folder_without_manifest_still_loads(fake_league_api):
    folder = fake_league_api["dir"]
    folder.mkdir(parents=True)
    for name, df in fake_raw().items():                    # totals has the date column
        df.to_csv(folder / f"{name}.csv", index=False)
    assert di.read_manifest("2025-26") == {}
    df = transform_league(di.load_raw("2025-26"), "2025-26")
    assert (df["retrieved_date"] == "2026-10-13").all()


def test_scale_error_stops_the_build_without_writing_the_league_file(fake_league_api,
                                                                    monkeypatch, tmp_path):
    fake_league_api["raw"]["advanced"]["TS_PCT"] = [58.0, 60.0, 65.0]   # unclear scale
    di.fetch_raw("2025-26", pause=0)
    monkeypatch.setattr(di, "PROCESSED_DIR", tmp_path / "processed")
    with pytest.raises(SystemExit, match="league file not written.*TS_PCT"):
        di.main(["--season", "2025-26", "--from-raw"])
    assert not (tmp_path / "processed" / "league_players_2025-26.csv").exists()


def test_from_raw_rebuild_uses_the_manifest_date(fake_league_api, monkeypatch, tmp_path):
    _, manifest = di.fetch_raw("2025-26", pause=0)
    monkeypatch.setattr(di, "PROCESSED_DIR", tmp_path / "processed")
    monkeypatch.setattr(di, "PROJECT_ROOT", tmp_path)       # for the printed path
    di.main(["--season", "2025-26", "--from-raw"])
    out = pd.read_csv(tmp_path / "processed" / "league_players_2025-26.csv")
    assert len(out) == 3 and (out["retrieved_date"] == manifest["retrieved_date"]).all()
