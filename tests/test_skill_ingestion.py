"""Skill-score downloads (src/skill_ingestion.py): transforms only, no network."""
import pandas as pd
import pytest

from src import skill_ingestion as si


def box():
    return pd.DataFrame({
        "PLAYER_ID": [1, 2], "PLAYER_NAME": ["A", "B"], "GP": [20, 5], "MIN": [600, 40],
        "FGA": [200, 10], "FG3M": [40, 0], "FG3A": [100, 0], "FTM": [40, 0], "FTA": [50, 0],
        "AST": [80, 1], "TOV": [30, 2], "BLK": [5, 3], "STL": [20, 1], "PTS": [300, 8]})


def adv():
    return pd.DataFrame({"PLAYER_ID": [1, 2], "TS_PCT": [0.58, 0.40],
                         "USG_PCT": [0.22, 0.12], "AST_PCT": [0.25, 0.05],
                         "TM_TOV_PCT": [0.12, 0.2], "OREB_PCT": [0.02, 0.10],
                         "PIE": [0.11, 0.03]})


def pullup():
    return pd.DataFrame({"PLAYER_ID": [1, 2], "PLAYER_NAME": ["A", "B"], "GP": [20, 5],
                         "PULL_UP_FGM": [30, 0], "PULL_UP_FGA": [80, 0],
                         "PULL_UP_FG3M": [10, 0], "PULL_UP_FG3A": [30, 0]})


def rim(style="lt06"):
    base = {"CLOSE_DEF_PERSON_ID": [1, 2], "PLAYER_NAME": ["A", "B"], "GP": [20, 5]}
    if style == "lt06":
        base |= {"FGM_LT_06": [50, 0], "FGA_LT_06": [100, 0], "NS_LT_06_PCT": [0.62, 0.6]}
    else:
        base |= {"D_FGM": [50, 0], "D_FGA": [100, 0], "NORMAL_FG_PCT": [0.62, 0.6]}
    return pd.DataFrame(base)


def test_tables_for_matches_the_approved_requests():
    assert si.tables_for("2025-26") == ["pullup", "rim_defense"]
    assert si.tables_for("2026-27") == ["box", "advanced", "pullup", "rim_defense"]
    assert si.tables_for("2024-25") == ["pullup", "rim_defense"]   # approved 2026-12-07
    assert sum(len(v) for v in si.SEASON_TABLES.values()) == 8
    with pytest.raises(ValueError):
        si.tables_for("2023-24")


def test_transform_box():
    df = si.transform_box(box(), adv(), "2026-27").set_index("player_id")
    assert df.loc[1, "fg3_pct"] == 0.4 and df.loc[1, "ft_pct"] == 0.8
    assert df.loc[1, "fg3a_rate"] == 0.5 and df.loc[1, "ft_rate"] == 0.25
    assert pd.isna(df.loc[2, "fg3_pct"]) and pd.isna(df.loc[2, "ft_pct"])  # no attempts
    assert df.loc[1, "usg_pct"] == pytest.approx(22.0)
    assert df.loc[1, "ts_pct"] == pytest.approx(0.58)


def test_transform_pullup():
    df = si.transform_pullup(pullup(), "2025-26").set_index("player_id")
    assert df.loc[1, "pullup_efg_pct"] == pytest.approx((30 + 5) / 80)
    assert pd.isna(df.loc[2, "pullup_efg_pct"])


@pytest.mark.parametrize("style", ["lt06", "overall"])
def test_transform_rim_accepts_either_column_names(style):
    df = si.transform_rim(rim(style), "2025-26").set_index("player_id")
    assert df.loc[1, "rim_dfg_pct"] == 0.5
    assert df.loc[1, "rim_pct_diff"] == pytest.approx(-0.12)
    assert pd.isna(df.loc[2, "rim_dfg_pct"])


def test_check_columns_rejects_missing_rim_attempts():
    bad = rim().drop(columns=["FGA_LT_06"])
    with pytest.raises(ValueError, match="FGA_LT_06"):
        si.check_columns({"pullup": pullup(), "rim_defense": bad}, "2025-26")


def test_duplicate_player_rejected():
    with pytest.raises(ValueError, match="more than once"):
        si.transform_pullup(pd.concat([pullup(), pullup()]), "2025-26")


def test_build_from_raw(tmp_path, monkeypatch):
    monkeypatch.setattr(si, "PROCESSED_DIR", tmp_path / "processed")
    monkeypatch.setattr(si, "RAW_DIR", tmp_path / "raw")
    monkeypatch.setattr(si, "PROJECT_ROOT", tmp_path)
    folder = si.raw_folder("2026-27", "2026-12-06")
    folder.mkdir(parents=True)
    for name, df in {"box": box(), "advanced": adv(), "pullup": pullup(),
                     "rim_defense": rim()}.items():
        df.to_csv(folder / f"{name}.csv", index=False)
    (folder / si.MANIFEST).write_text("{}", encoding="utf-8")
    si.main(["--season", "2026-27", "--from-raw"])
    for name in ("box", "pullup", "rim_defense"):
        assert len(pd.read_csv(si.out_path(name, "2026-27"))) == 2
    with pytest.raises(FileNotFoundError):
        si.latest_raw_folder("2025-26")
