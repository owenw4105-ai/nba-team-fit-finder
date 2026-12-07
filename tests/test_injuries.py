"""ESPN injury page (src/injuries.py) and needs for every team (src/needs.py --all).
Small made-up pages and tables; real-data checks when the files exist. No network."""
from datetime import date

import pandas as pd
import pytest

from src import injuries as inj
from src import needs as nd
from src.data_ingestion import PROCESSED_DIR
from tests.test_needs import SEASON, team

PAGE_DATE = date(2026, 12, 6)


def row(name, pid, ret, status, note="note"):
    return (f'<tr class="Table__TR"><td class="col-name"><a href="https://www.espn.com/nba/'
            f'player/_/id/{pid}/x">{name}</a></td><td>G</td><td>{ret}</td>'
            f'<td><span>{status}</span></td><td>{note}</td></tr>')


def table(team_name, rows):
    return ('<div class="ResponsiveTable Table__league-injuries"><div class="Table__Title">'
            f'<span class="injuries__teamName ml2">{team_name}</span></div><table>'
            '<thead><tr><th>NAME</th></tr></thead><tbody>' + "".join(rows)
            + "</tbody></table></div>")


PAGE = (table("LA Clippers", [row("Star", 1, "Mar 17", "Out"),
                              row("Guard", 2, "Dec 8", "Day-To-Day"),
                              row("Wing", 3, "Dec 10", "Out")])
        + table("Oklahoma City Thunder", [row("Big", 4, "Jan 2", "Out"),
                                          row("Kid", 5, "Oct 1", "Out"),
                                          row("Nodate", 6, "", "Out")]))


def test_return_date_rolls_into_next_year():
    assert inj.return_date("Dec 8", PAGE_DATE) == date(2026, 12, 8)
    assert inj.return_date("Mar 17", PAGE_DATE) == date(2027, 3, 17)
    assert inj.return_date("Oct 1", PAGE_DATE) == date(2027, 10, 1)    # next season
    assert inj.return_date("", PAGE_DATE) is None


def test_parse_and_status_mapping():
    df = inj.parse(PAGE, PAGE_DATE).set_index("player_name")
    assert df.loc["Star", "team_slug"] == "la-clippers" and df.loc["Star", "espn_id"] == 1
    assert df.loc["Star", "status"] == "out_long"           # back after the deadline
    assert df.loc["Guard", "status"] == "day_to_day"
    assert df.loc["Wing", "status"] == "short_absence"      # four days: not a need
    assert df.loc["Big", "status"] == "out_short"           # back Jan 2, before Feb 11
    assert df.loc["Kid", "status"] == "out_long" and df.loc["Nodate", "status"] == "out_long"
    with pytest.raises(ValueError):
        inj.parse("<html></html>", PAGE_DATE)


def test_injury_availability_matches_names_and_skips_short_absences():
    sal, roles, cur, last = team()
    t = nd.team_table("t", sal, roles, cur, last, SEASON)
    injuries = pd.DataFrame({
        "team_slug": ["t", "t", "t", "other"],
        "player_name": ["Wing 3", "Big4", "Guard2", "Star"],
        "status": ["out_long", "out_short", "short_absence", "out_long"],
        "est_return": ["2027-03-01", "2027-01-02", "2026-12-08", "2027-03-01"]})
    a = nd.injury_availability(injuries, "t", t, aliases={"wing 3": "wing3"})
    assert dict(zip(a["player_name"], a["status"])) == {"Wing3": "out_long",
                                                         "Big4": "out_short"}
    assert nd.injury_availability(None, "t", t).empty


def test_build_league_uses_hand_file_over_espn():
    sal, roles, cur, last = team()
    sal2 = pd.concat([sal, sal.assign(team_slug="u", nba_player_id=sal["nba_player_id"] + 100)])
    ids = lambda df, col: pd.concat([df, df.assign(**{col: df[col] + 100})])  # noqa: E731
    roles2, cur2, last2 = ids(roles, "player_id"), ids(cur, "player_id"), ids(last, "player_id")
    injuries = pd.DataFrame({"team_slug": ["t", "u"], "player_name": ["Wing3", "Wing3"],
                             "status": ["out_long", "out_long"],
                             "est_return": [None, None]})
    manual = {"t": pd.DataFrame({"player_name": ["Big4"], "status": ["out_short"],
                                 "expected_return": ["2027-01-06"]})}
    needs, tables = nd.build_league(SEASON, sal2, roles2, cur2, last2, injuries, manual)
    out = tables[tables["status"] != "available"].set_index(["team_slug", "player_name"])
    assert list(out.index) == [("t", "Big4"), ("u", "Wing3")]    # t: hand file, not ESPN
    assert set(needs["team_slug"]) == {"t", "u"}
    assert set(needs.loc[needs["team_slug"] == "t", "injury_source"]) == {"manual"}


INJ = PROCESSED_DIR / "injuries_2026-27.csv"


@pytest.mark.skipif(not INJ.exists(), reason="run src.injuries --build first")
def test_real_injury_file_teams_match_salary_slugs():
    i = pd.read_csv(INJ)
    s = pd.read_csv(PROCESSED_DIR / "salaries_2026-27.csv")
    assert set(i["team_slug"]) <= set(s["team_slug"])
    assert set(i["status"]) <= {"out_short", "out_long", "day_to_day", "short_absence"}


def test_okc_uses_espn_by_default():
    assert "oklahoma-city-thunder" not in nd.MANUAL_AVAILABILITY
