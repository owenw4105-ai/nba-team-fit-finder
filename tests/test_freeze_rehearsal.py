"""The rehearsal's "h7c unchanged" check: byte-identical backtest files, except the
display-only label columns of coverage_feb4.csv."""
import subprocess

import pandas as pd

from src import freeze_rehearsal as fr


def _repo(tmp_path):
    d = tmp_path / "r"
    (d / fr.BACKTEST_DIR).mkdir(parents=True)
    pd.DataFrame({"team_slug": ["ATL", "BOS"], "family": ["shooting", "size"],
                  "tier": ["need", "ok"], "gap_mpg": [4.5, 0.0],
                  "confidence": [None, "lower"]}).to_csv(
        d / fr.BACKTEST_DIR / "coverage_feb4.csv", index=False)
    (d / fr.BACKTEST_DIR / "report.txt").write_text("5 of 38\n")
    g = ["git", "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run(["git", "init", "-q"], cwd=d, check=True)
    subprocess.run(g + ["add", "-A"], cwd=d, check=True)
    subprocess.run(g + ["commit", "-q", "-m", "h7c"], cwd=d, check=True)
    return d


def test_label_columns_may_change(tmp_path):
    d = _repo(tmp_path)
    p = d / fr.BACKTEST_DIR / "coverage_feb4.csv"
    c = pd.read_csv(p)
    c.assign(confidence="lower", confidence_note="weaker signal").to_csv(p, index=False)
    assert fr.backtest_unchanged(d) == []


def test_results_may_not_change(tmp_path):
    d = _repo(tmp_path)
    p = d / fr.BACKTEST_DIR / "coverage_feb4.csv"
    pd.read_csv(p).assign(tier=["ok", "ok"]).to_csv(p, index=False)
    assert any("beyond the label columns" in x for x in fr.backtest_unchanged(d))
    d2 = _repo(tmp_path / "b")
    (d2 / fr.BACKTEST_DIR / "report.txt").write_text("6 of 38\n")
    assert any("report.txt" in x for x in fr.backtest_unchanged(d2))
