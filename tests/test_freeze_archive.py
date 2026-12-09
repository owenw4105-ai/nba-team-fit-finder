"""Freeze archive (src.freeze_archive) on a small fake project: build, verify, keep the
January and h7c raw inputs apart, catch tampering, restore with checksums."""
import json
import zipfile

import pytest

from src import freeze_archive as fa


@pytest.fixture
def project(tmp_path, monkeypatch):
    root = tmp_path / "proj"
    raw, proc, man = root / "data" / "raw", root / "data" / "processed", root / "data" / "manual"
    h7c = raw / "2025-26" / "backtest"
    for p, text in [(raw / "2026-27" / "current" / "2027-01-15" / "totals.csv", "a,b\n1,2\n"),
                    (raw / "spotrac" / "2027-01-15" / "okc.html", "<html/>"),
                    (h7c / "2026-02-05" / "tracking.csv", "x\n1\n"),
                    (proc / "needs_2026-27.csv", "team\nOKC\n"),
                    (man / "team_posture.csv", "team_slug,posture\nwashington-wizards,seller\n")]:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    frozen = proc / "freeze_test"
    frozen.mkdir()
    (frozen / "freeze_meta.json").write_text(json.dumps(
        {"data_cutoff": "2027-01-14", "window_start": "2027-01-15", "commit": "abc",
         "scoring_config": {"seed": 1}}))
    monkeypatch.setattr(fa, "PROJECT_ROOT", root)
    monkeypatch.setattr(fa, "H7C_RAW", h7c)
    monkeypatch.setattr(fa, "MANUAL_DIR", man)
    monkeypatch.setattr(fa, "SECTIONS", {
        "raw_january": (raw, ""), "raw_h7c": (h7c, ""), "processed": (proc, ""),
        "manual": (man, "")})
    return root, frozen


def test_build_verify_and_separate_raw(project, tmp_path):
    root, frozen = project
    z = fa.build(frozen, "freeze-test", tmp_path / "a.zip")
    assert fa.verify(z) == []
    names = zipfile.ZipFile(z).namelist()
    assert "raw_h7c/2026-02-05/tracking.csv" in names
    assert not any(n.startswith("raw_january/2025-26/backtest") for n in names)
    assert "raw_january/spotrac/2027-01-15/okc.html" in names
    info = json.loads(zipfile.ZipFile(z).read("FREEZE_INFO.json"))
    assert info["data_cutoff"] == "2027-01-14" and info["scoring_config"] == {"seed": 1}
    assert "washington-wizards,seller" in info["manual_overrides"]["team_posture"]
    assert info["environment"]["packages"] and info["file_counts"]["raw_h7c"] == 1
    with pytest.raises(SystemExit, match="never overwritten"):
        fa.build(frozen, "freeze-test", z)


def test_verify_catches_tampering(project, tmp_path):
    _, frozen = project
    z = fa.build(frozen, "freeze-test", tmp_path / "a.zip")
    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(z) as src, zipfile.ZipFile(bad, "w") as dst:
        for n in src.namelist():
            b = src.read(n)
            dst.writestr(n, b"changed" if n.endswith("needs_2026-27.csv") else b)
        dst.writestr("extra.txt", "x")
    errs = fa.verify(bad)
    assert any("hash mismatch: processed/needs_2026-27.csv" in e for e in errs)
    assert any("not in the manifest: extra.txt" in e for e in errs)


def test_restore_into_a_fresh_tree(project, tmp_path):
    root, frozen = project
    z = fa.build(frozen, "freeze-test", tmp_path / "a.zip")
    fresh = tmp_path / "fresh"
    fresh.mkdir()
    r = fa.restore(z, fresh, allow_other_commit=True)
    assert r["files"] == 6 and r["data_cutoff"] == "2027-01-14"
    assert (fresh / "data/raw/2025-26/backtest/2026-02-05/tracking.csv").read_text() == "x\n1\n"
    assert (fresh / "data/manual/team_posture.csv").exists()
    with pytest.raises(SystemExit, match="Check out the tag"):
        fa.restore(z, fresh)                       # not a clone at the archived commit


def test_check_env_reports_differences(project, tmp_path):
    _, frozen = project
    z = fa.build(frozen, "freeze-test", tmp_path / "a.zip")
    assert fa.check_env(z) == []                                   # same venv
    now = fa.installed()
    name = sorted(now)[0]
    changed = {**now, name: "0.0.0-other"}
    changed.pop(sorted(now)[1])
    errs = fa.check_env(z, current=changed, python="2.7.0 (old)")
    assert any(e.startswith("python: archived") for e in errs)
    assert any(e.startswith(f"{name}: archived") for e in errs)
    assert any("running not installed" in e for e in errs)
