from io import StringIO
from pathlib import Path

import pandas as pd

from src.data_validation import load_candidates, validate_candidates

SAMPLE = Path(__file__).resolve().parents[1] / "data" / "sample" / "sample_candidates.csv"


def _sample() -> pd.DataFrame:
    return pd.read_csv(SAMPLE, dtype={"player_id": "string"})


def test_sample_file_is_valid_and_labeled_synthetic():
    df, report = load_candidates(SAMPLE)
    assert report.ok, report.errors
    assert (df["data_status"] == "SYNTHETIC_SAMPLE").all()
    assert any("SYNTHETIC" in w for w in report.warnings)


def test_sample_has_provenance_on_every_row():
    df = _sample()
    for col in ["source", "retrieved_date", "season", "player_id"]:
        assert df[col].notna().all(), col


def test_missing_required_column_is_an_error():
    report = validate_candidates(_sample().drop(columns=["player_id"]))
    assert not report.ok
    assert "player_id" in report.errors[0]


def test_duplicate_ids_are_an_error():
    df = _sample()
    df.loc[1, "player_id"] = df.loc[0, "player_id"]
    assert any("Duplicate" in e for e in validate_candidates(df).errors)


def test_percent_stored_as_0_100_is_caught():
    df = _sample()
    df.loc[0, "fg3_pct"] = 39.2
    assert any("fg3_pct" in e for e in validate_candidates(df).errors)


def test_missing_values_and_small_samples_are_warnings_not_errors():
    report = validate_candidates(_sample())
    assert report.ok
    assert any("Missing d_fg_diff" in w for w in report.warnings)
    assert any("Small samples" in w for w in report.warnings)


def test_bad_category_values_are_errors():
    df = _sample()
    df.loc[0, "availability_confidence"] = "definitely"
    assert not validate_candidates(df).ok


def test_load_from_uploaded_buffer():
    buf = StringIO(SAMPLE.read_text())
    df, report = load_candidates(buf)
    assert report.ok and len(df) == 15
    assert df["status_verified"].dtype == bool
