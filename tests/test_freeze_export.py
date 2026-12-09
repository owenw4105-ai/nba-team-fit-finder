"""Freeze export (src.freeze_export): the rehearsal export is valid for the scorer, and the
checks catch what they're meant to catch. Built once from the processed files on disk."""
import json
import shutil

import pandas as pd
import pytest

from src import freeze_export as fe
from src import qa
from src import score_deadline as sd

NEEDED = ["players_2026-27_to_date.csv", "coverage_2026-27.csv", "role_scores_2026-27.csv",
          "skill_box_2026-27.csv", "league_targets_2026-27.csv", "keep_tiers_2026-27.csv",
          "deadline_moves_2025-26.csv"]


@pytest.fixture(scope="module")
def export(tmp_path_factory):
    if not all((fe.PROCESSED_DIR / n).exists() for n in NEEDED):
        pytest.skip("processed files not present")
    folder = tmp_path_factory.mktemp("exp") / "freeze"
    d = fe.load()
    fe.write(folder, fe.build(d), fe.meta(d, "test"))
    return folder, d


def _copy(export, tmp_path):
    folder, d = export
    c = tmp_path / "copy"
    shutil.copytree(folder, c)
    return c, d


def test_export_is_valid_and_complete(export):
    folder, d = export
    assert fe.validate(folder, d) == []
    snap = pd.read_csv(folder / "snapshot_players.csv")
    mv = pd.read_csv(folder / "move.csv")
    assert set(mv["player_id"]) == set(snap["player_id"])          # every player
    assert mv["move_likelihood"].between(0, 1).all()                # a probability
    meta = json.loads((folder / "freeze_meta.json").read_text())
    assert "published_at" not in meta and meta["scoring_config"]["seed"] == sd.SEED
    assert meta["window_start"] == "2027-01-15" and meta["data_cutoff"]
    sens = pd.read_csv(folder / "needs_sensitivity.csv")
    assert "point_of_attack" not in set(sens["family"])             # sensitivity inputs
    man = (folder / "MANIFEST.sha256").read_text().split("\n")
    assert any(line.endswith("  pools.csv") for line in man)


def test_pool_ranks_survive_sorting_by_player_id(export):
    folder, _ = export
    p = pd.read_csv(folder / "pools.csv")
    assert list(p["player_id"]) == list(p.sort_values(["buyer", "player_id"])["player_id"])
    for _, g in p.groupby("buyer"):
        o = g.sort_values(["fit", "pie"], ascending=False, kind="mergesort")
        assert list(o["rank_need"]) == list(range(1, len(g) + 1))


@pytest.mark.parametrize("damage, expect", [
    (lambda c: _edit(c, "move", lambda m: m.assign(move_likelihood=1.5)), "out-of-range"),
    (lambda c: _edit(c, "move", lambda m: m.iloc[1:]), "one row per snapshot"),
    (lambda c: _edit(c, "pools", lambda p: p.assign(rank_need=p["rank_need"].where(
        p.index != 0, 9999))), "rank_need"),
    (lambda c: _edit(c, "lists", lambda x: x.assign(verified=True)), "verified flags"),
    (lambda c: _edit(c, "postures", lambda x: x.drop(columns="posture")), "lacks columns"),
    (lambda c: _meta(c, published_at="2027-01-15T12:00:00Z"), "receipt"),
])
def test_validation_catches_problems(export, tmp_path, damage, expect):
    c, d = _copy(export, tmp_path)
    damage(c)
    errs = fe.validate(c, d)
    assert any(expect in e for e in errs), errs


def _edit(folder, name, fn):
    p = folder / f"{name}.csv"
    fn(pd.read_csv(p)).to_csv(p, index=False)


def _meta(folder, **kw):
    p = folder / "freeze_meta.json"
    p.write_text(json.dumps({**json.loads(p.read_text()), **kw}))


def test_compare_tolerates_last_digit_floats_only(export, tmp_path):
    folder, _ = export
    c, _ = _copy(export, tmp_path)
    assert fe.compare(folder, c) == []
    _edit(c, "pools", lambda p: p.assign(fit=p["fit"] + 1e-12))
    assert fe.compare(folder, c) == []
    _edit(c, "pools", lambda p: p.assign(fit=p["fit"] + 1e-6))
    assert fe.compare(folder, c) == ["pools.fit: numbers differ"]


def test_receipt_locks_the_frozen_files(export, tmp_path):
    c, _ = _copy(export, tmp_path)
    p = fe.write_receipt(c, tag="test")
    assert p == sd.receipt_path(c) and p.parent == c.parent          # outside the folder
    r = sd.read_receipt(c)
    assert r["published_at"] and set(r["prediction_hashes"]) == {x.name for x in c.iterdir()}
    assert sd.load_frozen(c)["meta"]["published_at"] == r["published_at"]
    with pytest.raises(SystemExit):
        fe.write_receipt(c)                                          # written once
    _edit(c, "needs", lambda n: n.assign(tier="ok"))
    with pytest.raises(SystemExit, match="don't match the publication receipt"):
        sd.load_frozen(c)


def test_final_guard():
    d = {"players": pd.DataFrame({"as_of": ["2026-12-06"]})}
    with pytest.raises(SystemExit, match="data through"):
        fe.final_guard(d, {"uncommitted_code": False})
    d = {"players": pd.DataFrame({"as_of": ["2027-01-15"]})}
    with pytest.raises(SystemExit, match="commit first"):
        fe.final_guard(d, {"uncommitted_code": True})
    fe.final_guard(d, {"uncommitted_code": False})                   # passes


def test_card_flagged_ignores_empty_cells():
    row = pd.DataFrame({"unverified": [float("nan")], "other_note": [None],
                        "roster_note": ["no end-of-bench player to waive"]}).iloc[0]
    assert qa.card_flagged(row)
    clean = pd.Series({"unverified": float("nan"), "other_note": "", "roster_note": None})
    assert not qa.card_flagged(clean)
