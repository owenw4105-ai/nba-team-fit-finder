"""Loading and validating candidate CSVs.

The app accepts either the bundled sample file or a user-uploaded CSV with the
same schema. Validation separates *errors* (the file can't be scored) from
*warnings* (it can be scored, but something deserves a look).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import IO

import pandas as pd

from src.config import LOW_SAMPLE_MINUTES, METRICS

IDENTITY_COLUMNS = ["player_id", "player_name", "position", "role_group", "team", "season"]
PROVENANCE_COLUMNS = ["source", "retrieved_date", "data_status"]
REQUIRED_COLUMNS = IDENTITY_COLUMNS + PROVENANCE_COLUMNS + ["minutes", "usg_pct"]

# Raw stat columns the metrics need (usage_fit is derived from usg_pct).
STAT_COLUMNS = sorted({m.column for m in METRICS if not m.pre_scaled}
                      | {m.shrink_by for m in METRICS if m.shrink_by})

# Columns stored as fractions (0-1) rather than percentages (0-100).
FRACTION_COLUMNS = ["fg3_pct", "ft_pct", "ts_pct"]

OPTIONAL_COLUMNS = [
    "archetype", "age", "games", "pie", "salary_musd", "contract_years_remaining",
    "option_type", "acquisition_route", "availability_confidence",
    "availability_evidence", "asset_cost_category", "status_verified", "source_url",
    "health_note", "stats_team", "contract_source_url", "availability_source_url",
    "last_verified", "notes",
]

VALID_ROLE_GROUPS = {"guard", "wing", "big"}
VALID_CONFIDENCE = {"high", "medium", "low", "unknown"}
VALID_ASSET_COST = {"low", "medium", "high", "unknown"}


@dataclass
class ValidationReport:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


def validate_candidates(df: pd.DataFrame) -> ValidationReport:
    """Check schema, value ranges, duplicates and missing data."""
    report = ValidationReport()

    missing_required = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_required:
        report.errors.append(f"Missing required columns: {', '.join(missing_required)}")
        return report  # nothing else is meaningful

    missing_stats = [c for c in STAT_COLUMNS if c not in df.columns]
    if missing_stats:
        report.warnings.append(
            f"Stat columns absent (their metrics will be skipped): {', '.join(missing_stats)}")

    if df.empty:
        report.errors.append("The file has no rows.")
        return report

    dupes = df["player_id"][df["player_id"].duplicated()].unique().tolist()
    if dupes:
        report.errors.append(f"Duplicate player_id values: {', '.join(map(str, dupes))}")

    if df["player_id"].isna().any():
        report.errors.append("Some rows have no player_id; IDs are required for joins.")

    bad_groups = set(df["role_group"].dropna().astype("string").str.lower()) - VALID_ROLE_GROUPS
    if bad_groups:
        report.errors.append(
            f"Unknown role_group values {sorted(bad_groups)}; use guard / wing / big.")

    for col in FRACTION_COLUMNS:
        if col in df.columns:
            s = pd.to_numeric(df[col], errors="coerce")
            if (s > 1).any():
                report.errors.append(
                    f"{col} looks like a percentage (values > 1). Store it as a fraction, e.g. 0.38.")
            if (s < 0).any():
                report.errors.append(f"{col} has negative values.")

    for col in [c for c in STAT_COLUMNS if c in df.columns]:
        if df[col].isna().any():
            names = df.loc[df[col].isna(), "player_name"].tolist()
            report.warnings.append(f"Missing {col} for: {', '.join(names)}")

    low = df.loc[pd.to_numeric(df["minutes"], errors="coerce") < LOW_SAMPLE_MINUTES, "player_name"]
    if len(low):
        report.warnings.append(
            f"Small samples (< {LOW_SAMPLE_MINUTES:.0f} min), stats are heavily regressed: "
            + ", ".join(low))

    if "availability_confidence" in df.columns:
        bad = set(df["availability_confidence"].dropna().astype("string").str.lower()) - VALID_CONFIDENCE
        if bad:
            report.errors.append(f"Unknown availability_confidence values: {sorted(bad)}")
    if "asset_cost_category" in df.columns:
        bad = set(df["asset_cost_category"].dropna().astype("string").str.lower()) - VALID_ASSET_COST
        if bad:
            report.errors.append(f"Unknown asset_cost_category values: {sorted(bad)}")

    if (df["data_status"].astype(str).str.upper() == "SYNTHETIC_SAMPLE").any():
        report.warnings.append(
            "Dataset contains SYNTHETIC sample rows. These are not real players and "
            "must not be read as recommendations.")

    return report


def _coerce_types(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in STAT_COLUMNS + ["usg_pct", "age", "games", "pie", "salary_musd",
                               "contract_years_remaining"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in ["role_group", "availability_confidence", "asset_cost_category"]:
        if col in df.columns:
            df[col] = df[col].astype("string").str.strip().str.lower()
    if "status_verified" in df.columns:
        df["status_verified"] = (df["status_verified"].astype(str).str.strip().str.lower()
                                 .isin({"true", "1", "yes"}))
    else:
        df["status_verified"] = False
    for col in OPTIONAL_COLUMNS:
        if col not in df.columns:
            df[col] = pd.NA
    return df


def load_candidates(source: str | Path | IO) -> tuple[pd.DataFrame, ValidationReport]:
    """Read a candidate CSV, coerce types, and validate it.

    Returns the dataframe (possibly unusable if the report has errors) and the
    validation report.
    """
    raw = pd.read_csv(source, dtype={"player_id": "string"})
    report = validate_candidates(raw)
    if not report.ok:
        return raw, report
    return _coerce_types(raw), report
