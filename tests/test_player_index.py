"""Player-index download (src/player_index.py): transforms only, no network."""
import json

import pandas as pd
import pytest

from src import player_index as pidx


def raw(**override):
    df = pd.DataFrame({
        "PERSON_ID": [1642363, 2, 3], "PLAYER_FIRST_NAME": ["Nique", "Un", "Late"],
        "PLAYER_LAST_NAME": ["Clifford", "Drafted", "Pick"], "TEAM_ID": [1, 2, 3],
        "TEAM_ABBREVIATION": ["OKC", "SAC", "UTA"], "POSITION": ["G-F", "F", "C"],
        "HEIGHT": ["6-6", "6-8", "7-1"], "WEIGHT": ["200", "220", "250"],
        "DRAFT_YEAR": [2025, None, 2024], "DRAFT_ROUND": [1, None, 2],
        "DRAFT_NUMBER": [24, "Undrafted", 45], "FROM_YEAR": [2025, 2023, 2024],
    })
    for k, v in override.items():
        df[k] = v
    return df


def test_transform_draft_and_height():
    out = pidx.transform(raw(), "2026-27", "2026-12-06").set_index("player_id")
    assert out.loc[1642363, "draft_number"] == 24 and out.loc[1642363, "draft_round"] == 1
    assert out.loc[1642363, "height_in"] == 78
    assert pd.isna(out.loc[2, "draft_number"]) and pd.isna(out.loc[2, "draft_round"])
    assert out.loc[3, "player_name"] == "Late Pick"


def test_zero_draft_number_is_missing_not_zero():
    out = pidx.transform(raw(DRAFT_NUMBER=[0, 0, 0]), "2026-27", "x")
    assert out["draft_number"].isna().all()


def test_bad_round_stops():
    with pytest.raises(ValueError, match="draft rounds"):
        pidx.transform(raw(DRAFT_ROUND=[3, 1, 1]), "2026-27", "x")


def test_duplicate_player_stops():
    with pytest.raises(ValueError, match="more than once"):
        pidx.transform(pd.concat([raw(), raw().head(1)]), "2026-27", "x")


def test_schema_change_reported():
    with pytest.raises(ValueError, match="DRAFT_NUMBER"):
        pidx.transform(raw().drop(columns="DRAFT_NUMBER"), "2026-27", "x")


def test_rebuild_from_raw(tmp_path, monkeypatch):
    folder = tmp_path / "2026-27" / "player_index" / "2026-12-06"
    folder.mkdir(parents=True)
    raw().to_csv(folder / "player_index.csv", index=False)
    (folder / "manifest.json").write_text(json.dumps({"retrieved_date": "2026-12-06"}))
    monkeypatch.setattr(pidx, "RAW_DIR", tmp_path)
    monkeypatch.setattr(pidx, "PROCESSED_DIR", tmp_path / "processed")
    monkeypatch.setattr(pidx, "PROJECT_ROOT", tmp_path)
    pidx.main(["--season", "2026-27", "--from-raw"])
    assert len(pd.read_csv(tmp_path / "processed" / "player_index_2026-27.csv")) == 3
