"""Offline tests for tracking ingestion. Fixtures mimic NBA.com's table shapes."""
import hashlib
import json

import numpy as np
import pandas as pd
import pytest
import requests

import src.tracking_ingestion as ti
from src.tracking_ingestion import (REQUIRED_COLUMNS, SEASON_TYPE, check_tracking_columns,
                                    latest_raw_folder, load_tracking_raw, transform_tracking,
                                    validate_join)

IDS = [101, 102, 103, 104]


def raw_catch_shoot(ids=IDS):
    n = len(ids)
    return pd.DataFrame({
        "PLAYER_ID": ids, "PLAYER_NAME": [f"P{i}" for i in ids], "TEAM_ID": [1] * n,
        "TEAM_ABBREVIATION": ["AAA"] * n, "GP": [60] * n, "W": [30] * n, "L": [30] * n,
        "MIN": [1500.0 + i for i in range(n)], "CATCH_SHOOT_FGM": [40] * n,
        "CATCH_SHOOT_FGA": [100] * n, "CATCH_SHOOT_FG_PCT": [0.4] * n,
        "CATCH_SHOOT_PTS": [120] * n, "CATCH_SHOOT_FG3M": [30] * n,
        "CATCH_SHOOT_FG3A": [80] * n, "CATCH_SHOOT_FG3_PCT": [0.375] * n,
        "CATCH_SHOOT_EFG_PCT": [0.55] * n})


def raw_drives(ids=IDS):
    n = len(ids)
    return pd.DataFrame({
        "PLAYER_ID": ids, "PLAYER_NAME": [f"P{i}" for i in ids], "TEAM_ID": [1] * n,
        "TEAM_ABBREVIATION": ["AAA"] * n, "GP": [60] * n, "MIN": [1500.0] * n,
        "DRIVES": [300] * n, "DRIVE_FGM": [60] * n, "DRIVE_FGA": [120] * n,
        "DRIVE_FG_PCT": [0.5] * n, "DRIVE_FTM": [20] * n, "DRIVE_FTA": [25] * n,
        "DRIVE_FT_PCT": [0.8] * n, "DRIVE_PTS": [150] * n, "DRIVE_PASSES": [90] * n,
        "DRIVE_AST": [30] * n, "DRIVE_TOV": [15] * n, "DRIVE_PTS_PCT": [0.25] * n})


def raw_hustle(ids=IDS):
    n = len(ids)
    return pd.DataFrame({
        "PLAYER_ID": ids, "PLAYER_NAME": [f"P{i}" for i in ids], "TEAM_ID": [1] * n,
        "TEAM_ABBREVIATION": ["AAA"] * n, "AGE": [25] * n, "G": [60] * n,
        "MIN": [1500.0] * n, "CONTESTED_SHOTS": [200] * n, "DEFLECTIONS": [90] * n,
        "CHARGES_DRAWN": [3] * n, "SCREEN_ASSISTS": [40] * n, "BOX_OUTS": [50] * n,
        "PCT_BOX_OUTS_OFF": [0.2] * n})


RAW = {"catch_shoot": raw_catch_shoot, "drives": raw_drives, "hustle": raw_hustle}


# ------------------------------------------------------------ schema validation
def test_all_required_columns_present_passes():
    check_tracking_columns({t: f() for t, f in RAW.items()})


@pytest.mark.parametrize("table", list(REQUIRED_COLUMNS))
def test_missing_required_column_fails_loudly_and_lists_actual_columns(table):
    raw = RAW[table]().drop(columns=[REQUIRED_COLUMNS[table][-1]])
    with pytest.raises(ValueError) as err:
        transform_tracking(raw, table, "2025-26")
    assert REQUIRED_COLUMNS[table][-1] in str(err.value)
    assert "got [" in str(err.value)


def test_missing_table_is_reported_when_checking_all():
    frames = {"catch_shoot": raw_catch_shoot(), "drives": raw_drives()}
    with pytest.raises(ValueError, match="hustle: table missing"):
        check_tracking_columns(frames)


def test_extra_columns_pass_through_lower_cased():
    raw = raw_drives().assign(DRIVE_SOMETHING_NEW=[1, 2, 3, 4])
    out, _ = transform_tracking(raw, "drives", "2025-26")
    assert "drive_something_new" in out.columns


def test_output_schema_and_provenance():
    out, issues = transform_tracking(raw_hustle(), "hustle", "2025-26", "2026-10-14")
    assert issues == []
    for col in ["player_id", "player_name", "team", "games", "minutes_tracking", "deflections",
                "contested_shots", "season", "season_type", "source", "retrieved_date",
                "data_status"]:
        assert col in out.columns, col
    assert (out["season"] == "2025-26").all()
    assert SEASON_TYPE == "Regular Season"
    assert (out["season_type"] == "Regular Season").all()
    assert (out["retrieved_date"] == "2026-10-14").all()
    assert out["source"].str.contains("hustle").all()
    assert out["player_id"].dtype == "int64"


def test_retrieved_date_is_unknown_when_not_supplied():
    out, _ = transform_tracking(raw_hustle(), "hustle", "2025-26")
    assert (out["retrieved_date"] == "unknown").all()


# ------------------------------------------------------------ IDs and duplicates
def test_ids_given_as_text_or_float_become_integers():
    raw = raw_catch_shoot().astype({"PLAYER_ID": "object"})
    raw.loc[0, "PLAYER_ID"], raw.loc[1, "PLAYER_ID"] = "101", 102.0
    out, issues = transform_tracking(raw, "catch_shoot", "2025-26")
    assert out["player_id"].tolist() == IDS and issues == []


def test_rows_without_valid_ids_are_dropped_and_reported():
    raw = raw_catch_shoot().astype({"PLAYER_ID": "object"})
    raw.loc[0, "PLAYER_ID"], raw.loc[1, "PLAYER_ID"] = None, "abc"
    out, issues = transform_tracking(raw, "catch_shoot", "2025-26")
    assert out["player_id"].tolist() == [103, 104]
    assert any("dropped 2 row(s) without a valid player ID" in i for i in issues)


def test_exact_duplicate_rows_are_collapsed_and_reported():
    raw = pd.concat([raw_hustle(), raw_hustle().iloc[[0]]], ignore_index=True)
    out, issues = transform_tracking(raw, "hustle", "2025-26")
    assert len(out) == 4 and out["player_id"].is_unique
    assert any("exact duplicate" in i for i in issues)


def test_conflicting_duplicates_keep_the_row_with_most_minutes():
    dup = raw_drives().iloc[[0]].assign(MIN=99.0, DRIVES=5)
    raw = pd.concat([dup, raw_drives()], ignore_index=True)     # smaller row listed first
    out, issues = transform_tracking(raw, "drives", "2025-26")
    assert out["player_id"].is_unique and len(out) == 4
    assert out.set_index("player_id").loc[101, "drives"] == 300
    assert any("listed more than once" in i and "101" in i for i in issues)


# ------------------------------------------------------------ missing values and scales
def test_missing_counts_stay_missing_not_zero():
    raw = raw_drives().astype({"DRIVE_PASSES": "float"})
    raw.loc[2, "DRIVE_PASSES"] = np.nan
    out, _ = transform_tracking(raw, "drives", "2025-26")
    assert pd.isna(out.set_index("player_id").loc[103, "drive_passes"])


def test_zero_attempts_make_percentages_missing_not_zero():
    raw = raw_catch_shoot()
    raw.loc[0, ["CATCH_SHOOT_FG3A", "CATCH_SHOOT_FG3M", "CATCH_SHOOT_FG3_PCT"]] = [0, 0, 0.0]
    out, _ = transform_tracking(raw, "catch_shoot", "2025-26")
    row = out.set_index("player_id").loc[101]
    assert pd.isna(row["catch_shoot_fg3_pct"])
    assert row["catch_shoot_fg3a"] == 0                    # the count itself is kept


def test_bounded_rates_on_0_to_100_scale_are_converted():
    raw = raw_catch_shoot().assign(CATCH_SHOOT_FG3_PCT=[37.5, 40.0, 35.0, 30.0])
    out, _ = transform_tracking(raw, "catch_shoot", "2025-26")
    assert out["catch_shoot_fg3_pct"].tolist() == pytest.approx([0.375, 0.4, 0.35, 0.3])


def test_hustle_shares_on_0_to_100_scale_are_converted():
    raw = raw_hustle().assign(PCT_BOX_OUTS_OFF=[20.0, 25.0, 0.0, 50.0])
    out, _ = transform_tracking(raw, "hustle", "2025-26")
    assert out["pct_box_outs_off"].tolist() == pytest.approx([0.2, 0.25, 0.0, 0.5])


def test_fraction_percentages_are_left_alone():
    out, _ = transform_tracking(raw_hustle(), "hustle", "2025-26")
    assert out["pct_box_outs_off"].tolist() == pytest.approx([0.2] * 4)


def test_unbounded_ratios_above_one_are_never_rescaled():
    # Real 2025-26 data: DRIVE_PTS_PCT reaches 2.0. It must not be divided by 100.
    raw = raw_drives().assign(DRIVE_PTS_PCT=[0.25, 1.2, 2.0, 0.0],
                              DRIVE_PASSES_PCT=[0.3, 0.4, 1.6, 0.2])
    out, _ = transform_tracking(raw, "drives", "2025-26")
    assert out["drive_pts_pct"].tolist() == pytest.approx([0.25, 1.2, 2.0, 0.0])
    assert out["drive_passes_pct"].tolist() == pytest.approx([0.3, 0.4, 1.6, 0.2])


def test_efg_up_to_1_5_is_valid_and_kept():
    raw = raw_catch_shoot().assign(CATCH_SHOOT_EFG_PCT=[0.55, 1.5, 1.2, 0.0])
    out, _ = transform_tracking(raw, "catch_shoot", "2025-26")
    assert out["catch_shoot_efg_pct"].tolist() == pytest.approx([0.55, 1.5, 1.2, 0.0])


def test_efg_on_an_unclear_scale_fails_loudly():
    raw = raw_catch_shoot().assign(CATCH_SHOOT_EFG_PCT=[55.0, 60.0, 50.0, 52.0])
    with pytest.raises(ValueError, match="catch_shoot_efg_pct.*outside 0-1.5"):
        transform_tracking(raw, "catch_shoot", "2025-26")


def test_bounded_rate_above_100_fails_loudly():
    raw = raw_drives().assign(DRIVE_FG_PCT=[50.0, 45.0, 150.0, 40.0])  # 1.5 after /100
    with pytest.raises(ValueError, match="drive_fg_pct"):
        transform_tracking(raw, "drives", "2025-26")


def test_negative_rate_fails_loudly():
    raw = raw_hustle().assign(PCT_BOX_OUTS_DEF=[0.2, -0.1, 0.3, 0.4])
    with pytest.raises(ValueError, match="pct_box_outs_def"):
        transform_tracking(raw, "hustle", "2025-26")


# ------------------------------------------------------------ joins to the league file
def league(ids_minutes):
    return pd.DataFrame({"player_id": list(ids_minutes), "minutes": list(ids_minutes.values())})


def test_validate_join_reports_matches_and_gaps():
    tracking, _ = transform_tracking(raw_hustle([101, 102, 999]), "hustle", "2025-26")
    lg = league({101: 2000, 102: 300, 103: 1500})
    j = validate_join(tracking, lg)
    assert j["tracking_players"] == 3 and j["matched_to_league"] == 2
    assert j["unmatched_ids"] == [999]
    assert j["rotation_players"] == 2 and j["rotation_covered"] == 1
    assert j["rotation_missing_ids"] == [103]


def test_validate_join_handles_mixed_id_types():
    tracking, _ = transform_tracking(raw_drives(), "drives", "2025-26")
    lg = pd.DataFrame({"player_id": ["101", 102.0, 103, 104], "minutes": [600] * 4})
    assert validate_join(tracking, lg)["matched_to_league"] == 4


def test_derived_table_merges_one_to_one_with_league():
    tracking, _ = transform_tracking(raw_catch_shoot(), "catch_shoot", "2025-26")
    lg = league({101: 2000, 102: 1000, 103: 800, 104: 600, 105: 700})
    merged = lg.merge(tracking, on="player_id", how="left", validate="one_to_one")
    assert len(merged) == 5
    assert merged.set_index("player_id").loc[105, "catch_shoot_fga"] != 0   # NaN, not 0
    assert pd.isna(merged.set_index("player_id").loc[105, "catch_shoot_fga"])


# ------------------------------------------------------------ fetch layer (no network)
class FakeResponse:
    def __init__(self, text):
        self._text = text

    def get_response(self):
        return self._text


class FakeEndpoint:
    calls = []

    def __init__(self, table, **kwargs):
        FakeEndpoint.calls.append(kwargs)
        self.table = table
        self.endpoint = "leaguehustlestatsplayer" if table == "hustle" else "leaguedashptstats"
        self.parameters = {"Season": kwargs["season"], "SeasonType": kwargs["season_type_all_star"]}
        df = RAW[table]()
        # A response body in NBA.com's shape, with odd spacing to prove it is kept verbatim.
        self.nba_response = FakeResponse(json.dumps(
            {"resultSets": [{"name": table, "headers": list(df.columns),
                             "rowSet": df.values.tolist()}]}, indent=1) + "\n ")

    def get_data_frames(self):
        return [RAW[self.table]()]


@pytest.fixture
def fake_nba(monkeypatch, tmp_path):
    from nba_api.stats.endpoints import leaguedashptstats, leaguehustlestatsplayer
    FakeEndpoint.calls = []
    measure = {"CatchShoot": "catch_shoot", "Drives": "drives"}
    monkeypatch.setattr(leaguedashptstats, "LeagueDashPtStats",
                        lambda **kw: FakeEndpoint(measure[kw["pt_measure_type"]], **kw))
    monkeypatch.setattr(leaguehustlestatsplayer, "LeagueHustleStatsPlayer",
                        lambda **kw: FakeEndpoint("hustle", **kw))
    monkeypatch.setattr(ti, "RAW_DIR", tmp_path / "raw")
    monkeypatch.setattr(ti, "PROCESSED_DIR", tmp_path / "processed")
    return tmp_path


def test_requests_set_season_and_regular_season_explicitly(fake_nba):
    ti.fetch_tracking_raw("2025-26", today="2026-10-14", pause=0)
    assert len(FakeEndpoint.calls) == 3
    for kw in FakeEndpoint.calls:
        assert kw["season"] == "2025-26"
        assert kw["season_type_all_star"] == "Regular Season"
    pt = [kw for kw in FakeEndpoint.calls if "pt_measure_type" in kw]
    assert {kw["pt_measure_type"] for kw in pt} == {"CatchShoot", "Drives"}
    assert all(kw["player_or_team"] == "Player" and kw["per_mode_simple"] == "Totals"
               for kw in pt)


def test_real_nba_api_classes_accept_the_parameters_and_build_the_right_query():
    """Builds the actual nba_api requests WITHOUT sending them (get_request=False)."""
    expected = {"catch_shoot": "CatchShoot", "drives": "Drives"}
    for table, (cls, kwargs) in ti.request_specs("2025-26", 30).items():
        endpoint = cls(**kwargs, get_request=False)
        params = endpoint.parameters
        assert params["Season"] == "2025-26", table
        assert params["SeasonType"] == "Regular Season", table
        assert params["PerMode"] == "Totals", table
        if table in expected:
            assert params["PlayerOrTeam"] == "Player"
            assert params["PtMeasureType"] == expected[table]


def test_raw_downloads_are_preserved_not_overwritten(fake_nba):
    _, first = ti.fetch_tracking_raw("2025-26", today="2026-10-14", pause=0)
    before = hashlib.md5((first / "hustle.csv").read_bytes()).hexdigest()
    _, second = ti.fetch_tracking_raw("2025-26", today="2026-10-14", pause=0)
    assert first != second and first.exists() and second.name == "2026-10-14_2"
    assert hashlib.md5((first / "hustle.csv").read_bytes()).hexdigest() == before
    assert latest_raw_folder("2025-26") == second


def test_failed_download_leaves_nothing_behind(fake_nba, monkeypatch):
    from nba_api.stats.endpoints import leaguehustlestatsplayer

    def boom(**kw):
        raise ConnectionError("NBA.com unreachable")
    monkeypatch.setattr(leaguehustlestatsplayer, "LeagueHustleStatsPlayer", boom)
    monkeypatch.setattr(ti.time, "sleep", lambda s: None)        # skip retry back-off
    with pytest.raises(RuntimeError, match="hustle failed"):
        ti.fetch_tracking_raw("2025-26", today="2026-10-14", pause=0)
    assert not (fake_nba / "raw").exists() or not any((fake_nba / "raw").rglob("*.csv"))


def test_latest_skips_incomplete_folders(fake_nba):
    _, good = ti.fetch_tracking_raw("2025-26", today="2026-10-14", pause=0)
    partial = ti.raw_folder("2025-26", "2026-10-15")
    partial.mkdir(parents=True)
    raw_hustle().to_csv(partial / "hustle.csv", index=False)       # only 1 of 3 tables
    assert latest_raw_folder("2025-26") == good


def test_raw_files_are_unmodified_copies_and_metadata_is_separate(fake_nba):
    _, folder = ti.fetch_tracking_raw("2025-26", today="2026-10-14", pause=0)
    for table in ti.TABLES:
        returned = RAW[table]()
        saved = pd.read_csv(folder / f"{table}.csv")
        assert list(saved.columns) == list(returned.columns)          # nothing added
        assert "retrieved_date" not in saved.columns
        pd.testing.assert_frame_equal(saved, returned, check_dtype=False)
        body = (folder / f"{table}.response.json").read_text(encoding="utf-8")
        assert body == FakeEndpoint(table, season="2025-26",
                                    season_type_all_star="Regular Season").nba_response._text
    manifest = json.loads((folder / "manifest.json").read_text())
    assert manifest["season"] == "2025-26" and manifest["season_type"] == "Regular Season"
    assert manifest["retrieved_date"] == "2026-10-14" and manifest["retrieved_at"]
    assert manifest["tables"]["hustle"]["rows"] == len(IDS)
    assert manifest["tables"]["drives"]["parameters"]["SeasonType"] == "Regular Season"


def test_rebuild_takes_retrieval_date_from_manifest(fake_nba):
    _, folder = ti.fetch_tracking_raw("2025-26", today="2026-10-14", pause=0)
    frames, manifest = load_tracking_raw(folder)
    out, _ = transform_tracking(frames["drives"], "drives", "2025-26",
                                manifest["retrieved_date"])
    assert (out["retrieved_date"] == "2026-10-14").all()


def test_latest_skips_folders_without_a_manifest(fake_nba):
    _, good = ti.fetch_tracking_raw("2025-26", today="2026-10-14", pause=0)
    no_manifest = ti.raw_folder("2025-26", "2026-10-16")
    no_manifest.mkdir(parents=True)
    for t in ti.TABLES:
        RAW[t]().to_csv(no_manifest / f"{t}.csv", index=False)
    assert latest_raw_folder("2025-26") == good


def test_rebuild_refuses_a_folder_from_another_season(fake_nba):
    _, folder = ti.fetch_tracking_raw("2025-26", today="2026-10-14", pause=0)
    with pytest.raises(SystemExit, match="season 2025-26, not 2024-25"):
        ti.main(["--season", "2024-25", "--from-raw", str(folder)])


def test_loading_a_download_with_a_missing_table_fails_clearly(fake_nba):
    _, folder = ti.fetch_tracking_raw("2025-26", today="2026-10-14", pause=0)
    (folder / "drives.csv").unlink()
    with pytest.raises(FileNotFoundError, match="drives"):
        load_tracking_raw(folder)


def test_from_raw_rebuild_writes_three_new_files_and_leaves_league_file_alone(
        fake_nba, monkeypatch):
    ti.fetch_tracking_raw("2025-26", today="2026-10-14", pause=0)
    processed = fake_nba / "processed"
    processed.mkdir()
    lg_file = processed / "league_players_2025-26.csv"
    league({101: 2000, 102: 1000, 103: 800, 104: 600}).to_csv(lg_file, index=False)
    monkeypatch.setattr(ti, "league_path", lambda season: processed / f"league_players_{season}.csv")
    before = hashlib.md5(lg_file.read_bytes()).hexdigest()
    FakeEndpoint.calls = []
    ti.main(["--season", "2025-26", "--from-raw"])
    assert FakeEndpoint.calls == []                     # --from-raw sends no requests
    for table in ti.TABLES:
        out = pd.read_csv(processed / f"tracking_{table}_2025-26.csv")
        assert len(out) == 4 and out["player_id"].is_unique
        assert (out["retrieved_date"] == "2026-10-14").all()
    assert hashlib.md5(lg_file.read_bytes()).hexdigest() == before


def test_scale_error_stops_the_build_before_any_derived_file_is_written(fake_nba):
    _, folder = ti.fetch_tracking_raw("2025-26", today="2026-10-14", pause=0)
    hustle_csv = folder / "hustle.csv"            # hustle is built last
    bad = pd.read_csv(hustle_csv)
    bad.loc[0, "PCT_BOX_OUTS_OFF"] = 450.0        # impossible on either scale
    bad.to_csv(hustle_csv, index=False)
    with pytest.raises(SystemExit, match="no derived files written.*pct_box_outs_off"):
        ti.main(["--season", "2025-26", "--from-raw", str(folder)])
    processed = fake_nba / "processed"
    assert not processed.exists() or not list(processed.glob("tracking_*"))


def test_network_is_blocked_during_tests():
    with pytest.raises(Exception, match="must not make network requests"):
        requests.get("https://stats.nba.com/stats/leaguehustlestatsplayer")
