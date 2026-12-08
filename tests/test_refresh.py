"""One-command refresh (src/refresh.py). No network: steps run through a fake runner."""
import os
from datetime import date, datetime

import pandas as pd
import pytest

from src import draft_picks, injuries, refresh, trade_exceptions


def test_plan_offline_has_no_network_steps():
    steps = refresh.plan(download=False)
    assert not any(s.network for s in steps)
    assert steps[0].module == "spotrac_ingestion" and steps[-1].module == "season_stats"
    mods = [s.module for s in steps]
    # dependencies: roles before skills; budgets before targets; picks before pick values
    assert mods.index("roles") < mods.index("skills") < mods.index("league_targets")
    assert mods.index("skills") < mods.index("role_scores") < mods.index("season_stats")
    assert mods.index("trade_exceptions") < mods.index("league_budgets") < \
        mods.index("league_targets")
    assert mods.index("draft_picks") < mods.index("pick_values") < mods.index("league_targets")


def test_plan_with_download_fetches_first():
    steps = refresh.plan(download=True)
    net = [s.module for s in steps if s.network]
    assert net == ["current_season", "player_index", "skill_ingestion", "playtype_ingestion",
                   "tracking_ingestion", "team_stats"]
    assert all(s.network for s in steps[:6]) and not any(s.network for s in steps[6:])
    # only team stats rebuilds from its saved download offline (it skips if there is none)
    assert [s.module for s in steps if "--from-raw" in s.argv] == ["team_stats"]


def test_run_all_stops_at_the_first_failure():
    calls = []

    def runner(module, argv):
        calls.append(module)
        print(f"running {module}")
        if module == "b":
            raise ValueError("boom")

    steps = [refresh.Step(m, m, []) for m in ("a", "b", "c")]
    res = refresh.run_all(steps, runner=runner, log=lambda *_: None)
    assert calls == ["a", "b"] and [r.ok for r in res] == [True, False]
    assert res[1].error == "ValueError: boom" and "running b" in res[1].output


def test_run_step_handles_argparse_exits():
    def bad(module, argv):
        raise SystemExit(2)

    def fine(module, argv):
        raise SystemExit(0)

    assert not refresh.run_step(refresh.Step("x", "x", []), bad).ok
    assert refresh.run_step(refresh.Step("x", "x", []), fine).ok


def _targets(rows):
    return pd.DataFrame(rows, columns=["buyer", "player_name", "score"])


def test_changes_by_team():
    before = _targets([("okc", "A", .9), ("okc", "B", .8), ("okc", "C", .7), ("okc", "D", .6),
                       ("uta", "X", .9), ("uta", "Y", .8), ("uta", "Z", .7)])
    after = _targets([("okc", "A", .9), ("okc", "B", .8), ("okc", "C", .7), ("okc", "E", .6),
                      ("uta", "Y", .9), ("uta", "X", .8), ("uta", "Z", .7),
                      ("was", "Q", .5)])
    lines = refresh.changes(before, after, n=4)
    assert lines == ["okc: top 3 A, B, C; in: E; out: D",
                     "uta: top 3 Y, X, Z (changed)",
                     "was: top 3 Q (new)"]
    assert refresh.changes(after, after, n=4)[0] == "okc: top 3 same (A, B, C)"


def test_report_text():
    ok = refresh.Result(refresh.Step("Roles", "roles", []), True, 1.2)
    bad = refresh.Result(refresh.Step("Skill scores", "skills", []), False, 0.4, "KeyError: x")
    text = refresh.report([ok, bad], [], ["ESPN injuries: last saved 9 days ago"],
                          ["ESPN injuries: imported x.html"], False,
                          when=datetime(2026, 12, 7, 9, 30))
    assert text.startswith("Fit Finder refresh, 2026-12-07 09:30\nMode: rebuild from saved")
    assert "Result: STOPPED at Skill scores" in text and "FAIL Skill scores (0s): KeyError" in text
    assert "Check:\n  ESPN injuries: last saved 9 days ago" in text


def test_stale_warnings():
    assert refresh.stale_warnings({"a": 3, "b": 9, "c": None}) == [
        "b: last saved 9 days ago; save a fresh copy", "c: never imported"]


def test_import_new_pages_only_when_newer(tmp_path, monkeypatch):
    saved, raw = tmp_path / "saved", tmp_path / "raw"
    saved.mkdir()
    for mod in (injuries, trade_exceptions, draft_picks):
        monkeypatch.setattr(mod, "RAW", raw / mod.__name__)
    page = saved / "NBA Injury Status - 2026-27 Season - ESPN.html"
    page.write_text("<html>injuries</html>")
    (saved / "NBA_Future_Draft_Picks.html").write_text("<html>old picks</html>")
    newer = saved / "NBA Future Draft Picks.html"
    newer.write_text("<html>new picks</html>")
    os.utime(newer, (2_000_000_000, 2_000_000_000))
    notes = refresh.import_new_pages(saved, log=lambda *_: None)
    assert notes == ["ESPN injuries: imported NBA Injury Status - 2026-27 Season - ESPN.html",
                     "Spotrac future picks: imported NBA Future Draft Picks.html"]
    assert draft_picks.newest_page().read_text() == "<html>new picks</html>"
    # nothing newer saved since: nothing imported the second time
    for p in saved.iterdir():
        os.utime(p, (1_000_000_000, 1_000_000_000))
    assert refresh.import_new_pages(saved, log=lambda *_: None) == []


def test_ages_from_dated_names(tmp_path):
    p = tmp_path / "2026-12-01.html"
    p.write_text("x")
    assert refresh._age(p, date(2026, 12, 10)) == 9
    d = tmp_path / "2026-11-30"
    d.mkdir()
    assert refresh._age(d, date(2026, 12, 10)) == 10
    assert refresh._age(None, date(2026, 12, 10)) is None


def test_dry_run_makes_no_requests(capsys):
    refresh.main(["--dry-run", "--download"])
    out = capsys.readouterr().out
    assert "<- NBA.com" in out and "NBA.com requests: about 25" in out
    refresh.main(["--dry-run"])
    assert "NBA.com requests: none" in capsys.readouterr().out
