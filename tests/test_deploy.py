"""Ready for Streamlit Community Cloud (h6): the app only reads files that are committed
to git, never the git-ignored raw downloads, and never the network."""
import subprocess
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src import trade_finder as tf
from src.about import about_text

ROOT = Path(__file__).resolve().parents[1]
PAGE = str(ROOT / "app.py")
LEAGUE = tf.league_ready()


def _ignored(paths: set[Path]) -> list[str]:
    try:
        out = subprocess.run(["git", "check-ignore", *map(str, paths)], cwd=ROOT,
                             capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        pytest.skip("git not available")
    return out.stdout.split()


@pytest.mark.skipif(not LEAGUE, reason="run python -m src.league_targets first")
def test_app_reads_only_committed_files(monkeypatch):
    seen: set[Path] = set()
    real = pd.read_csv

    def spy(path, *a, **k):
        if isinstance(path, (str, Path)):
            seen.add(Path(path).resolve())
        return real(path, *a, **k)

    monkeypatch.setattr(pd, "read_csv", spy)
    b = tf.load_team("oklahoma-city-thunder")
    pid = str(int(b.targets["nba_player_id"].dropna().iloc[0]))
    for q in ({"team": "oklahoma-city-thunder"},
              {"team": "utah-jazz", "page": "team"},
              {"team": "utah-jazz", "page": "about"},
              {"team": "oklahoma-city-thunder", "list": "targets", "player": pid}):
        at = AppTest.from_file(PAGE, default_timeout=120)
        at.query_params.update(q)
        at.run()
        assert not at.exception, (q, at.exception)
    assert seen, "the app read no files?"
    raw = [p for p in seen if "data/raw" in p.as_posix()]
    assert not raw, f"app reads raw downloads (git-ignored): {raw}"
    assert not _ignored(seen), "app reads files git ignores"


def test_about_page_text():
    t = about_text("2026-12-06")
    assert "Data as of **2026-12-06**" in t
    assert "43%" in t and "0.25" in t and "Feb 11, 2027" in t
    assert "not affiliated with the NBA" in t


@pytest.mark.skipif(not LEAGUE, reason="run python -m src.league_targets first")
def test_about_page_renders():
    at = AppTest.from_file(PAGE, default_timeout=120)
    at.query_params.update({"team": "oklahoma-city-thunder", "page": "about"})
    at.run()
    assert not at.exception, at.exception
    assert any("How a team's targets are picked" in m.value for m in at.markdown)
    assert not [t.label for t in at.tabs]
    html = " ".join(h.proto.body for h in at.get("html"))
    assert ">How it works</a>" in html
