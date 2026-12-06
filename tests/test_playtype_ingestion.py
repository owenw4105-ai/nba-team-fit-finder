"""Play-type download (src/playtype_ingestion.py): transforms only, no network."""
import json

import pandas as pd
import pytest

from src import playtype_ingestion as pti


def table(pt, rows):
    cols = ["PLAYER_ID", "PLAYER_NAME", "TEAM_ID", "PLAY_TYPE", "GP", "POSS", "PTS", "FGM",
            "FGA", "TOV_POSS_PCT", "FT_POSS_PCT"]
    return pd.DataFrame([dict(zip(cols, [r[0], r[1], r[2], pt, *r[3:]])) for r in rows],
                        columns=cols)


def frames(**override):
    f = {pt: table(pt, [(1, "A", 10, 20, 50, 55, 20, 45, 0.10, 0.08)]) for pt in pti.PLAY_TYPES}
    f.update(override)
    return f


def test_one_row_per_player_and_play_type():
    out, issues = pti.transform(frames(), "2025-26", "2026-12-06")
    assert len(out) == len(pti.PLAY_TYPES) and not issues
    assert set(out["play_type"]) == set(pti.PLAY_TYPES.values())
    assert out.loc[0, "ppp"] == pytest.approx(55 / 50)


def test_traded_player_summed_with_weighted_rates():
    iso = table("Isolation", [(1, "A", 10, 10, 40, 40, 15, 35, 0.10, 0.05),
                              (1, "A", 11, 5, 10, 20, 8, 15, 0.20, 0.25)])
    out, _ = pti.transform(frames(Isolation=iso), "2025-26", "2026-12-06")
    r = out[out["play_type"] == "isolation"].iloc[0]
    assert r["teams"] == 2 and r["poss"] == 50 and r["pts"] == 60 and r["games"] == 15
    assert r["tov_poss_pct"] == pytest.approx((0.10 * 40 + 0.20 * 10) / 50)
    assert r["ft_poss_pct"] == pytest.approx((0.05 * 40 + 0.25 * 10) / 50)


def test_shares_sent_on_0_100_scale_are_converted():
    cut = table("Cut", [(1, "A", 10, 20, 50, 60, 25, 35, 12.0, 8.0)])
    out, _ = pti.transform(frames(Cut=cut), "2025-26", "2026-12-06")
    r = out[out["play_type"] == "cut"].iloc[0]
    assert r["tov_poss_pct"] == pytest.approx(0.12) and r["ft_poss_pct"] == pytest.approx(0.08)


def test_zero_possessions_gives_missing_rates_not_zero():
    misc = table("Misc", [(1, "A", 10, 3, 0, 0, 0, 0, 0.0, 0.0)])
    out, _ = pti.transform(frames(Misc=misc), "2025-26", "2026-12-06")
    r = out[out["play_type"] == "misc"].iloc[0]
    assert pd.isna(r["ppp"]) and pd.isna(r["tov_poss_pct"])


def test_wrong_play_type_in_table_stops():
    bad = table("Cut", [(1, "A", 10, 20, 50, 60, 25, 35, 0.1, 0.1)])
    with pytest.raises(ValueError, match="other play types"):
        pti.transform(frames(Isolation=bad), "2025-26", "2026-12-06")


def test_missing_columns_reported():
    f = frames()
    f["Spotup"] = f["Spotup"].drop(columns="POSS")
    with pytest.raises(ValueError, match="POSS"):
        pti.transform(f, "2025-26", "2026-12-06")


def test_empty_table_is_an_issue_not_a_crash():
    out, issues = pti.transform(frames(Misc=table("Misc", [])), "2025-26", "2026-12-06")
    assert any("Misc" in i for i in issues) and "misc" not in set(out["play_type"])


def test_rows_without_player_id_dropped_and_reported():
    iso = table("Isolation", [(1, "A", 10, 10, 40, 40, 15, 35, 0.1, 0.1),
                              (None, "?", 10, 1, 5, 5, 2, 4, 0.1, 0.1)])
    out, issues = pti.transform(frames(Isolation=iso), "2025-26", "2026-12-06")
    assert out["player_id"].eq(1).all() and any("without a player ID" in i for i in issues)


def test_rebuild_from_raw(tmp_path, monkeypatch):
    folder = tmp_path / "2025-26" / "playtypes" / "2026-12-06"
    folder.mkdir(parents=True)
    for pt, df in frames().items():
        df.to_csv(folder / f"{pt}.csv", index=False)
    (folder / "manifest.json").write_text(json.dumps({"retrieved_date": "2026-12-06"}))
    monkeypatch.setattr(pti, "RAW_DIR", tmp_path)
    monkeypatch.setattr(pti, "PROCESSED_DIR", tmp_path / "processed")
    monkeypatch.setattr(pti, "PROJECT_ROOT", tmp_path)
    pti.main(["--season", "2025-26", "--from-raw"])
    assert len(pd.read_csv(tmp_path / "processed" / "playtypes_2025-26.csv")) == 11


def test_label_case_differs_from_request():
    # Real NBA.com 2026-12-06: requested "PRRollman", rows labelled "PRRollMan"
    rm = table("PRRollMan", [(1, "A", 10, 20, 50, 60, 25, 35, 0.1, 0.1)])
    out, _ = pti.transform(frames(PRRollman=rm), "2025-26", "2026-12-06")
    assert "pnr_roll_man" in set(out["play_type"])
