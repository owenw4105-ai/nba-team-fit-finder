"""Headless smoke tests: the Streamlit app runs end to end on whatever data is present.

These use Streamlit's own test runner, so no browser is needed. The roster and
comparison checks are skipped when the real data files haven't been generated yet.

The player-detail test checks 4 representative players by default (fast). Set
FULL_APP_TEST=1 to walk every player page (about 2 minutes).
"""
import os
import shutil
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
APP = str(ROOT / "app.py")
REAL = ROOT / "data" / "processed" / "candidates.csv"
ROSTER = ROOT / "data" / "processed" / "okc_roster.csv"
FULL = os.environ.get("FULL_APP_TEST") == "1"
TABS = ["Dashboard", "OKC roster", "Rankings", "Compare", "Player detail", "What-if",
        "Data & assumptions"]


def run_app() -> AppTest:
    return AppTest.from_file(APP, default_timeout=120).run()


def tab(at: AppTest, label: str):
    return next(t for t in at.tabs if t.label == label)


def test_app_runs_with_all_tabs():
    at = run_app()
    assert not at.exception, at.exception
    assert [t.label for t in at.tabs] == TABS


def test_every_dataset_mode_and_scenario_runs():
    at = run_app()
    for choice in at.radio[0].options:
        at.radio[0].set_value(choice).run()
        assert not at.exception, (choice, at.exception)
    at.radio[0].set_value(at.radio[0].options[0]).run()
    for scenario in list(at.selectbox(key="scenario").options):
        at.selectbox(key="scenario").set_value(scenario).run()
        assert not at.exception, (scenario, at.exception)
    at.toggle[0].set_value(False).run()
    assert not at.exception


@pytest.mark.skipif(not ROSTER.exists(), reason="OKC roster not generated yet")
def test_roster_tab_lists_every_roster_player_without_fake_zeros():
    at = run_app()
    table = tab(at, "OKC roster").dataframe[0].value
    roster = pd.read_csv(ROSTER)
    assert set(roster["player_name"]) <= set(table["Player"])
    unscored = table[table["Status"].str.startswith("Not scored")]
    assert len(unscored) == (~table["Status"].str.startswith("Scored")).sum()
    assert unscored["Fit"].isna().all()
    assert not (table["Fit"] == 0).any()


@pytest.mark.skipif(not (REAL.exists() and ROSTER.exists()), reason="real data not generated")
def test_every_player_detail_page_and_okc_comparison_runs():
    at = run_app()
    names = next(s for s in at.selectbox if s.label == "Player").options
    if not FULL:
        names = names[:3] + names[-1:]
    for name in names:
        # Re-find widgets after every run; stale handles replay outdated widget state.
        next(s for s in at.selectbox if s.label == "Player").set_value(name).run()
        assert not at.exception, (name, at.exception)
        cmp_box = [s for s in at.selectbox if s.label == "Compare with an OKC player"]
        assert len(cmp_box) == 1, name
        # Exercise both the side-by-side view and the "no comparison" option.
        cmp_box[0].set_value(cmp_box[0].options[-1]).run()
        assert not at.exception, (name, at.exception)
        box = next(s for s in at.selectbox if s.label == "Compare with an OKC player")
        box.set_value(box.options[0]).run()
        assert not at.exception, (name, at.exception)


@pytest.mark.skipif(not (REAL.exists() and ROSTER.exists()), reason="real data not generated")
def test_compare_tab_accepts_okc_reference_players():
    at = run_app()
    okc_box = next(m for m in at.multiselect if m.label == "Add OKC players for reference")
    okc_box.set_value(okc_box.options[:2]).run()
    assert not at.exception, at.exception
    players = next(m for m in at.multiselect if m.label == "Players")
    players.set_value(players.options[:1]).run()   # 1 candidate + 2 OKC = valid comparison
    assert not at.exception, at.exception


# ------------------------------------------------------------ malformed roster files
# These run against a temporary copy of the app and data, never your real roster file.
@pytest.fixture
def app_copy(tmp_path):
    if not ROSTER.exists():
        pytest.skip("OKC roster not generated yet")
    shutil.copy(ROOT / "app.py", tmp_path / "app.py")
    shutil.copytree(ROOT / "data", tmp_path / "data")
    return tmp_path


def _run_copy(path) -> AppTest:
    return AppTest.from_file(str(path / "app.py"), default_timeout=120).run()


@pytest.mark.parametrize("content", ["header_only", "zero_bytes"])
def test_empty_roster_file_shows_a_message_and_other_tabs_still_render(app_copy, content):
    roster = app_copy / "data" / "processed" / "okc_roster.csv"
    if content == "header_only":
        pd.read_csv(roster).iloc[0:0].to_csv(roster, index=False)
    else:
        roster.write_text("")
    at = _run_copy(app_copy)
    assert not at.exception, at.exception
    assert [t.label for t in at.tabs] == TABS
    assert len(tab(at, "Rankings").dataframe) == 1           # later tabs still render
    assert any("empty or unreadable" in w.value for w in at.warning)


def test_roster_without_position_column_still_renders(app_copy):
    roster = app_copy / "data" / "processed" / "okc_roster.csv"
    pd.read_csv(roster).drop(columns=["position"]).to_csv(roster, index=False)
    at = _run_copy(app_copy)
    assert not at.exception, at.exception
    table = tab(at, "OKC roster").dataframe[0].value
    assert (table["Pos"] == "—").all()
    assert len(tab(at, "Rankings").dataframe) == 1


@pytest.mark.skipif(not (REAL.exists() and ROSTER.exists()), reason="real data not generated")
def test_synthetic_mode_says_comparisons_are_off():
    at = run_app()
    at.radio[0].set_value("Synthetic sample").run()
    assert not at.exception, at.exception
    assert any("switched off" in c.value for c in tab(at, "OKC roster").caption)
    assert any("switched off" in i.value for i in tab(at, "Player detail").info)
    assert not [m for m in at.multiselect if m.label == "Add OKC players for reference"]
