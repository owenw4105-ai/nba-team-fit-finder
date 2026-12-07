"""2026-27 season-to-date download (src/current_season.py): transforms only, no network."""
import json

import pandas as pd
import pytest

from src import current_season as cs

# NBA.com TeamCity / TeamName for all 30 teams -> Spotrac URL slug.
TEAMS = [
    ("Atlanta", "Hawks", "atlanta-hawks"), ("Boston", "Celtics", "boston-celtics"),
    ("Brooklyn", "Nets", "brooklyn-nets"), ("Charlotte", "Hornets", "charlotte-hornets"),
    ("Chicago", "Bulls", "chicago-bulls"), ("Cleveland", "Cavaliers", "cleveland-cavaliers"),
    ("Dallas", "Mavericks", "dallas-mavericks"), ("Denver", "Nuggets", "denver-nuggets"),
    ("Detroit", "Pistons", "detroit-pistons"),
    ("Golden State", "Warriors", "golden-state-warriors"),
    ("Houston", "Rockets", "houston-rockets"), ("Indiana", "Pacers", "indiana-pacers"),
    ("LA", "Clippers", "la-clippers"), ("Los Angeles", "Lakers", "los-angeles-lakers"),
    ("Memphis", "Grizzlies", "memphis-grizzlies"), ("Miami", "Heat", "miami-heat"),
    ("Milwaukee", "Bucks", "milwaukee-bucks"),
    ("Minnesota", "Timberwolves", "minnesota-timberwolves"),
    ("New Orleans", "Pelicans", "new-orleans-pelicans"),
    ("New York", "Knicks", "new-york-knicks"),
    ("Oklahoma City", "Thunder", "oklahoma-city-thunder"), ("Orlando", "Magic", "orlando-magic"),
    ("Philadelphia", "76ers", "philadelphia-76ers"), ("Phoenix", "Suns", "phoenix-suns"),
    ("Portland", "Trail Blazers", "portland-trail-blazers"),
    ("Sacramento", "Kings", "sacramento-kings"), ("San Antonio", "Spurs", "san-antonio-spurs"),
    ("Toronto", "Raptors", "toronto-raptors"), ("Utah", "Jazz", "utah-jazz"),
    ("Washington", "Wizards", "washington-wizards"),
]


def raw_standings():
    return pd.DataFrame({
        "TeamID": [1610612700 + i for i in range(30)],
        "TeamCity": [t[0] for t in TEAMS], "TeamName": [t[1] for t in TEAMS],
        "Conference": ["East"] * 15 + ["West"] * 15,
        "WINS": list(range(30)), "LOSSES": list(range(30, 0, -1)),
        "WinPCT": [i / 30 for i in range(30)], "PlayoffRank": list(range(1, 16)) * 2,
    })


def raw_players():
    return pd.DataFrame({
        "PLAYER_ID": [1, 2, 3], "PLAYER_NAME": ["A", "B", "C"],
        "TEAM_ID": [10, 10, 11], "TEAM_ABBREVIATION": ["OKC", "OKC", "SAC"],
        "AGE": [24, 30, 22], "GP": [10, 0, 5], "MIN": [250.0, 0.0, 20.0],
    })


@pytest.mark.parametrize("city,name,slug", TEAMS)
def test_spotrac_slug_for_every_team(city, name, slug):
    assert cs.spotrac_slug(city, name) == slug


def test_transform_standings():
    df = cs.transform_standings(raw_standings(), "2026-27", "2026-12-06")
    assert len(df) == 30 and set(df["team_slug"]) == {t[2] for t in TEAMS}
    assert (df["as_of"] == "2026-12-06").all()


def test_standings_must_have_30_teams():
    with pytest.raises(ValueError, match="30"):
        cs.transform_standings(raw_standings().head(29), "2026-27", "2026-12-06")


def test_transform_players_mpg_and_zero_games():
    df = cs.transform_players(raw_players(), "2026-27", "2026-12-06").set_index("player_id")
    assert df.loc[1, "mpg"] == 25.0
    assert pd.isna(df.loc[2, "mpg"])          # 0 games: missing, not 0
    assert df.loc[3, "mpg"] == 4.0


def test_duplicate_player_stops():
    raw = pd.concat([raw_players(), raw_players().head(1)])
    with pytest.raises(ValueError, match="more than once"):
        cs.transform_players(raw, "2026-27", "2026-12-06")


def test_schema_change_is_reported():
    with pytest.raises(ValueError, match="MIN"):
        cs.check_columns({"player_totals": raw_players().drop(columns="MIN"),
                          "standings": raw_standings()})


def test_rebuild_from_raw_folder(tmp_path, monkeypatch):
    folder = tmp_path / "2026-27" / "current" / "2026-12-06"
    folder.mkdir(parents=True)
    raw_players().to_csv(folder / "player_totals.csv", index=False)
    raw_standings().to_csv(folder / "standings.csv", index=False)
    (folder / "manifest.json").write_text(json.dumps({"retrieved_date": "2026-12-06"}))
    monkeypatch.setattr(cs, "RAW_DIR", tmp_path)
    monkeypatch.setattr(cs, "PROCESSED_DIR", tmp_path / "processed")
    monkeypatch.setattr(cs, "PROJECT_ROOT", tmp_path)
    cs.main(["--season", "2026-27", "--from-raw"])
    out = pd.read_csv(tmp_path / "processed" / "standings_2026-27.csv")
    assert len(out) == 30


def test_standings_keep_extras_when_present():
    raw = raw_standings().assign(HOME="5-2", ROAD="3-4", L10="7-3", strCurrentStreak="W 3",
                                 ConferenceGamesBack=1.5, PointsPG=115.2, OppPointsPG=110.0)
    df = cs.transform_standings(raw, "2026-27", "2026-12-06")
    r = df.iloc[0]
    assert (r["l10"], r["streak"], r["games_back"]) == ("7-3", "W 3", 1.5)
    assert r["diff"] == pytest.approx(5.2)


def test_standings_without_extras_still_build():
    df = cs.transform_standings(raw_standings(), "2026-27", "2026-12-06")
    assert {"l10", "streak", "ppg", "diff"} <= set(df.columns)
    assert df["l10"].isna().all() and df["diff"].isna().all()
