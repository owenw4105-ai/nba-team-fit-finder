"""Offline tests for matchup ingestion. Fixtures mimic the measured 2025-26 response
(LeagueSeasonMatchups, league-wide): 27 columns, MATCHUP_MIN as M:SS text, whole or
fractional MATCHUP_TIME_SEC, help columns all 0, rates as fractions."""
import hashlib
import json

import numpy as np
import pandas as pd
import pytest
import requests

import src.matchup_ingestion as mi
from src.matchup_ingestion import (REQUIRED_COLUMNS, MatchupDataError, clock_seconds,
                                   join_report, load_matchups_raw, transform_matchups,
                                   validate_matchups)

SEASON = "2025-26"


def row(def_id, off_id, secs=1052.0, clock=None, fgm=8.0, fga=14.0, fg3m=3.0, fg3a=7.0):
    clock = clock or f"{int(round(secs)) // 60}:{int(round(secs)) % 60:02d}"
    return {"SEASON_ID": "22025", "OFF_PLAYER_ID": off_id, "OFF_PLAYER_NAME": f"O{off_id}",
            "DEF_PLAYER_ID": def_id, "DEF_PLAYER_NAME": f"D{def_id}", "GP": 5,
            "MATCHUP_MIN": clock, "PARTIAL_POSS": 90.5, "PLAYER_PTS": 21.0,
            "TEAM_PTS": 106.0, "MATCHUP_AST": 5.0, "MATCHUP_TOV": 2.0, "MATCHUP_BLK": 0.0,
            "MATCHUP_FGM": fgm, "MATCHUP_FGA": fga,
            "MATCHUP_FG_PCT": round(fgm / fga, 3) if fga else 0.0,
            "MATCHUP_FG3M": fg3m, "MATCHUP_FG3A": fg3a,
            "MATCHUP_FG3_PCT": round(fg3m / fg3a, 3) if fg3a else 0.0,
            "HELP_BLK": 0, "HELP_FGM": 0, "HELP_FGA": 0, "HELP_FG_PERC": 0,
            "MATCHUP_FTM": 2.0, "MATCHUP_FTA": 2.0, "SFL": 1.0, "MATCHUP_TIME_SEC": secs}


def raw_matchups():
    return pd.DataFrame([
        row(101, 201), row(101, 202, secs=539.6, clock="8:60"),     # NBA.com :60 quirk
        row(102, 201, secs=48.0, fgm=0.0, fga=0.0, fg3m=0.0, fg3a=0.0),
        row(102, 203, secs=19.4), row(103, 202, secs=0.1, clock="0:00")])


def raises(raw, match):
    with pytest.raises(MatchupDataError, match=match):
        validate_matchups(raw, SEASON)


# ------------------------------------------------------------ clock parsing
@pytest.mark.parametrize("text,secs", [("17:32", 1052), ("0:05", 5), ("8:60", 540),
                                       ("38:41", 2321), (" 1:00 ", 60)])
def test_clock_seconds_valid(text, secs):
    assert clock_seconds(text) == secs


@pytest.mark.parametrize("text", ["9:61", "17", "17:3", "abc", "", None, 17.5, "1:2:03"])
def test_clock_seconds_invalid_is_nan(text):
    assert np.isnan(clock_seconds(text))


# ------------------------------------------------------------ passing case
def test_valid_response_passes_and_transforms():
    out, notes = transform_matchups(raw_matchups(), SEASON, "2026-10-15")
    assert len(out) == 5 and not out.duplicated(["def_player_id", "off_player_id"]).any()
    assert out["def_player_id"].dtype == "int64" and out["off_player_id"].dtype == "int64"
    assert (out["season"] == SEASON).all() and (out["retrieved_date"] == "2026-10-15").all()
    assert (out["data_status"] == "OBSERVED").all() and (out["season_id"] == "22025").all()
    assert any("M:60" in n for n in notes)


def test_minutes_come_from_time_sec_and_clock_text_is_dropped():
    out, _ = transform_matchups(raw_matchups(), SEASON)
    r = out.set_index(["def_player_id", "off_player_id"])
    assert r.loc[(101, 202), "matchup_min"] == pytest.approx(539.6 / 60)
    assert r.loc[(101, 202), "matchup_time_sec"] == pytest.approx(539.6)
    assert "matchup_min_clock" not in out and out["matchup_min"].dtype == float


def test_help_columns_all_zero_are_left_out_and_noted():
    out, notes = transform_matchups(raw_matchups(), SEASON)
    assert not [c for c in out.columns if c.startswith("help_")]
    assert any("not populated" in n for n in notes)


def test_zero_attempts_make_percentages_blank_not_zero():
    out, _ = transform_matchups(raw_matchups(), SEASON)
    r = out.set_index(["def_player_id", "off_player_id"]).loc[(102, 201)]
    assert pd.isna(r["matchup_fg_pct"]) and pd.isna(r["matchup_fg3_pct"])
    assert r["matchup_fga"] == 0                      # the count itself is kept
    kept = out.set_index(["def_player_id", "off_player_id"]).loc[(101, 201)]
    assert kept["matchup_fg_pct"] == pytest.approx(0.571)


def test_traded_defender_appears_once_with_combined_totals():
    # League-wide data combines a traded defender's teams into one row per pair.
    raw = raw_matchups()
    out, _ = transform_matchups(raw, SEASON)
    assert out.groupby(["def_player_id", "off_player_id"]).size().max() == 1


# ------------------------------------------------------------ failing cases
def test_missing_required_column_fails_and_lists_it():
    raises(raw_matchups().drop(columns="MATCHUP_TIME_SEC"), "MATCHUP_TIME_SEC")


def test_empty_response_fails():
    raises(raw_matchups().iloc[:0], "no rows")


def test_wrong_season_id_fails():
    raw = raw_matchups()
    raw.loc[0, "SEASON_ID"] = "22024"
    raises(raw, "SEASON_ID must be 22025")


@pytest.mark.parametrize("bad", [np.nan, 0, -5, 101.5, "abc"])
def test_invalid_player_id_stops_the_build(bad):
    raw = raw_matchups().astype({"OFF_PLAYER_ID": object})
    raw.loc[1, "OFF_PLAYER_ID"] = bad
    raises(raw, "OFF_PLAYER_ID: 1 missing or invalid")


def test_self_matchup_stops_the_build():
    raw = raw_matchups()
    raw.loc[0, "OFF_PLAYER_ID"] = 101
    raises(raw, "against himself")


def test_exact_duplicate_row_stops_the_build():
    raw = pd.concat([raw_matchups(), raw_matchups().iloc[[0]]], ignore_index=True)
    raises(raw, r"1 exact duplicate row\(s\), 0 pair\(s\) with conflicting")


def test_conflicting_duplicate_pair_stops_the_build():
    extra = raw_matchups().iloc[[0]].assign(MATCHUP_TIME_SEC=60.0, MATCHUP_MIN="1:00")
    raises(pd.concat([raw_matchups(), extra], ignore_index=True),
           r"0 exact duplicate row\(s\), 1 pair\(s\) with conflicting")


@pytest.mark.parametrize("clock", ["9:61", "17", "", "1:2:03"])
def test_unparseable_clock_stops_the_build(clock):
    raw = raw_matchups()
    raw.loc[0, "MATCHUP_MIN"] = clock
    raises(raw, "MATCHUP_MIN is not M:SS")


def test_clock_disagreeing_with_time_sec_stops_the_build():
    raw = raw_matchups()
    raw.loc[0, "MATCHUP_MIN"] = "17:34"                # 2 s off from 1052
    raises(raw, "disagrees with MATCHUP_TIME_SEC")


def test_half_second_rounding_is_accepted():
    raw = pd.DataFrame([row(101, 201, secs=1051.5, clock="17:32")])
    validate_matchups(raw, SEASON)                     # 0.5 s difference: allowed


@pytest.mark.parametrize("secs", [0.0, -3.0, np.nan])
def test_time_sec_missing_or_not_positive_stops_the_build(secs):
    raw = raw_matchups()
    raw.loc[0, "MATCHUP_TIME_SEC"] = secs
    raises(raw, "MATCHUP_TIME_SEC missing or not above 0")


def test_more_makes_than_attempts_stops_the_build():
    raw = raw_matchups()
    raw.loc[0, "MATCHUP_FTM"] = 5.0                    # FTA is 2
    raises(raw, "MATCHUP_FTM/MATCHUP_FTA")


def test_rate_outside_0_1_stops_the_build():
    raw = raw_matchups()
    raw.loc[0, "MATCHUP_FG_PCT"] = 57.1                # 0-100 scale is not expected
    raises(raw, "MATCHUP_FG_PCT: 1 value")


def test_rate_not_matching_makes_over_attempts_stops_the_build():
    raw = raw_matchups()
    raw.loc[0, "MATCHUP_FG3_PCT"] = 0.5                # 3/7 = 0.429
    raises(raw, "MATCHUP_FG3_PCT does not equal")


def test_non_zero_help_value_stops_the_build_for_review():
    raw = raw_matchups()
    raw.loc[2, "HELP_BLK"] = 1
    raises(raw, "Help-defense columns now contain non-zero")


def test_all_problems_are_reported_together():
    raw = raw_matchups()
    raw.loc[0, "SEASON_ID"] = "22024"
    raw.loc[1, "HELP_FGA"] = 3
    with pytest.raises(MatchupDataError) as err:
        validate_matchups(raw, SEASON)
    assert "SEASON_ID" in str(err.value) and "Help-defense" in str(err.value)


# ------------------------------------------------------------ joins
def league(ids_minutes):
    return pd.DataFrame({"player_id": list(ids_minutes),
                         "minutes": list(ids_minutes.values())})


def test_join_report_counts_coverage_and_unmatched_ids():
    out, _ = transform_matchups(raw_matchups(), SEASON)
    lg = league({101: 2000, 102: 900, 201: 1500, 202: 300, 203: 700, 999: 800})
    j = join_report(out, lg)
    assert j["def"]["not_in_league_file"] == [103]
    assert j["def"]["rotation_covered"] == 2 and j["def"]["rotation_players"] == 5
    assert j["off"]["not_in_league_file"] == [] and j["off"]["rotation_covered"] == 2
    assert j["defender_share_of_league_file"] == pytest.approx(2 / 6)


# ------------------------------------------------------------ fetch layer (no network)
class FakeResponse:
    def __init__(self, text, status=200):
        self._text, self._status_code = text, status

    def get_response(self):
        return self._text


class FakeEndpoint:
    calls = []
    fail_times = 0

    def __init__(self, **kwargs):
        FakeEndpoint.calls.append(kwargs)
        if FakeEndpoint.fail_times:
            FakeEndpoint.fail_times -= 1
            raise ConnectionError("simulated timeout")
        self.endpoint = "leagueseasonmatchups"
        self.parameters = {"Season": kwargs["season"],
                           "SeasonType": kwargs["season_type_playoffs"],
                           "PerMode": kwargs["per_mode_simple"], "DefTeamID": None}
        df = raw_matchups()
        self.nba_response = FakeResponse(json.dumps(
            {"resultSets": [{"name": "SeasonMatchups", "headers": list(df.columns),
                             "rowSet": df.values.tolist()}]}, indent=1) + "\n ")

    def get_data_frames(self):
        return [raw_matchups()]


@pytest.fixture
def fake_nba(monkeypatch, tmp_path):
    from nba_api.stats.endpoints import leagueseasonmatchups
    FakeEndpoint.calls, FakeEndpoint.fail_times = [], 0
    monkeypatch.setattr(leagueseasonmatchups, "LeagueSeasonMatchups", FakeEndpoint)
    monkeypatch.setattr(mi, "RAW_DIR", tmp_path / "raw")
    monkeypatch.setattr(mi, "PROCESSED_DIR", tmp_path / "processed")
    monkeypatch.setattr("src.data_ingestion.time.sleep", lambda s: None)   # retry pauses
    return tmp_path


def test_request_is_league_wide_with_explicit_season_and_type(fake_nba):
    mi.fetch_matchups_raw(SEASON, today="2026-10-15")
    kw = FakeEndpoint.calls[0]
    assert len(FakeEndpoint.calls) == 1
    assert kw["season"] == SEASON and kw["season_type_playoffs"] == "Regular Season"
    assert kw["per_mode_simple"] == "Totals"
    assert not any(k.endswith("_nullable") for k in kw)        # all filters left blank


def test_real_nba_api_class_builds_a_league_wide_query():
    from nba_api.stats.endpoints import leagueseasonmatchups
    ep = leagueseasonmatchups.LeagueSeasonMatchups(**mi.request_kwargs(SEASON, 60),
                                                   get_request=False)
    p = ep.parameters
    assert p["Season"] == SEASON and p["SeasonType"] == "Regular Season"
    assert p["PerMode"] == "Totals" and p["LeagueID"] == "00"
    assert p["DefTeamID"] is None and p["OffTeamID"] is None
    assert p["DefPlayerID"] == "" and p["OffPlayerID"] == ""


def test_raw_files_are_unmodified_and_manifest_is_separate(fake_nba):
    _, folder = mi.fetch_matchups_raw(SEASON, today="2026-10-15")
    assert sorted(p.name for p in folder.iterdir()) == [
        "league.csv", "league.response.json", "manifest.json"]
    assert (folder / "league.response.json").read_text(encoding="utf-8").endswith("\n ")
    saved = pd.read_csv(folder / "league.csv", dtype={"MATCHUP_MIN": str})
    assert list(saved.columns) == REQUIRED_COLUMNS and "retrieved_date" not in saved
    assert saved.loc[1, "MATCHUP_MIN"] == "8:60"                      # quirk preserved
    m = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    assert m["season"] == SEASON and m["retrieved_date"] == "2026-10-15"
    assert m["retrieved_at"] and m["nba_api_version"] and m["http_status"] == 200
    assert m["tables"]["league"]["rows"] == 5


def test_earlier_downloads_are_never_overwritten(fake_nba):
    _, first = mi.fetch_matchups_raw(SEASON, today="2026-10-15")
    before = hashlib.md5((first / "league.csv").read_bytes()).hexdigest()
    _, second = mi.fetch_matchups_raw(SEASON, today="2026-10-15")
    assert second.name == "2026-10-15_2"
    assert hashlib.md5((first / "league.csv").read_bytes()).hexdigest() == before


def test_request_is_retried_then_succeeds(fake_nba):
    FakeEndpoint.fail_times = 2
    df, folder = mi.fetch_matchups_raw(SEASON, today="2026-10-15")
    assert len(FakeEndpoint.calls) == 3 and len(df) == 5 and (folder / "manifest.json").exists()


def test_failed_download_leaves_nothing_behind(fake_nba):
    FakeEndpoint.fail_times = 3
    with pytest.raises(RuntimeError):
        mi.fetch_matchups_raw(SEASON, today="2026-10-15")
    assert not (fake_nba / "raw").exists()
    with pytest.raises(SystemExit, match="Download failed, nothing was saved"):
        FakeEndpoint.fail_times = 3
        mi.main(["--season", SEASON])


def test_non_200_status_saves_nothing(fake_nba, monkeypatch):
    original = FakeEndpoint.__init__

    def init(self, **kw):
        original(self, **kw)
        self.nba_response._status_code = 500
    monkeypatch.setattr(FakeEndpoint, "__init__", init)
    with pytest.raises(RuntimeError, match="HTTP 500"):
        mi.fetch_matchups_raw(SEASON, today="2026-10-15")
    assert not (fake_nba / "raw").exists()


def test_latest_skips_folders_without_a_manifest(fake_nba):
    _, good = mi.fetch_matchups_raw(SEASON, today="2026-10-14")
    broken = mi.raw_folder(SEASON, "2026-10-15")
    broken.mkdir(parents=True)
    (broken / "league.csv").write_text("x\n")
    assert mi.latest_raw_folder(SEASON) == good


def test_loading_keeps_clock_and_season_id_as_text(fake_nba):
    _, folder = mi.fetch_matchups_raw(SEASON, today="2026-10-15")
    raw, manifest = load_matchups_raw(folder)
    assert raw["MATCHUP_MIN"].tolist()[1] == "8:60" and raw["SEASON_ID"].iloc[0] == "22025"
    assert manifest["retrieved_date"] == "2026-10-15"


# ------------------------------------------------------------ end to end (offline)
def test_from_raw_rebuild_writes_only_the_matchup_file(fake_nba, monkeypatch):
    mi.fetch_matchups_raw(SEASON, today="2026-10-15")
    processed = fake_nba / "processed"
    processed.mkdir()
    lg_file = processed / f"league_players_{SEASON}.csv"
    league({101: 2000, 102: 900, 103: 600, 201: 1500, 202: 700, 203: 800}).to_csv(
        lg_file, index=False)
    monkeypatch.setattr(mi, "league_path", lambda s: processed / f"league_players_{s}.csv")
    before = hashlib.md5(lg_file.read_bytes()).hexdigest()
    FakeEndpoint.calls = []
    mi.main(["--season", SEASON, "--from-raw"])
    assert FakeEndpoint.calls == []                          # --from-raw sends nothing
    assert sorted(p.name for p in processed.iterdir()) == [
        f"league_players_{SEASON}.csv", f"matchups_{SEASON}.csv"]
    out = pd.read_csv(processed / f"matchups_{SEASON}.csv")
    assert len(out) == 5 and (out["retrieved_date"] == "2026-10-15").all()
    assert hashlib.md5(lg_file.read_bytes()).hexdigest() == before


def test_validation_failure_writes_no_processed_file(fake_nba):
    _, folder = mi.fetch_matchups_raw(SEASON, today="2026-10-15")
    bad = pd.read_csv(folder / "league.csv", dtype={"MATCHUP_MIN": str, "SEASON_ID": str})
    bad.loc[0, "HELP_FGA"] = 4
    bad.to_csv(folder / "league.csv", index=False)
    with pytest.raises(SystemExit, match="Build stopped, no processed file written"):
        mi.main(["--season", SEASON, "--from-raw", str(folder)])
    assert not (fake_nba / "processed").exists()


def test_rebuild_refuses_a_folder_from_another_season(fake_nba):
    _, folder = mi.fetch_matchups_raw(SEASON, today="2026-10-15")
    with pytest.raises(SystemExit, match="season 2025-26, not 2024-25"):
        mi.main(["--season", "2024-25", "--from-raw", str(folder)])


def test_network_is_blocked_during_tests():
    with pytest.raises(Exception, match="must not make network requests"):
        requests.get("https://stats.nba.com/stats/leagueseasonmatchups")
