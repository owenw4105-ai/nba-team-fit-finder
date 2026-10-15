"""Per-player features from the committed tracking data (Step 3, Patch 3.2).

NOT USED BY THE MODEL YET. Nothing in the v1 pipeline or the app imports this module;
wiring these features into a v2 model is a later, separately reviewed step.

Three layers, kept apart on purpose:

1. **Features** (``build_tracking_features``): plain calculations from the committed,
   validated files ``data/processed/tracking_{catch_shoot,hustle}_<season>.csv``. No
   shrinkage, no weights.
2. **Shrinkage settings** (``SHRINKAGE``): the sample-size column and k for each feature,
   as approved after Patches 3.0/3.0b. ``apply_shrinkage`` applies them with the SAME
   ``shrink_toward_mean`` and position-group prior that v1 uses; nothing new is invented.
3. **Scoring weights**: not here (Patch 3.4).

Rules (verified on the real 2025-26 files in Patches 3.0/3.0b):

* Every rate uses its own table's minutes. Catch-and-shoot minutes equal the league
  file's; hustle minutes cover only some games, so league minutes would be wrong there.
* Minutes of 0 or missing make every rate MISSING (never 0, never infinite).
* Catch-and-shoot 3PA missing means 0 attempts ONLY when the league file confirms 0 total
  3PA (true for all 35 such players in 2025-26). Otherwise it stays missing and a data
  issue is reported. 0 attempts gives volume 0 and a MISSING 3P% (never 0%).
* C&S 3P% is recomputed from makes and attempts (it matched NBA.com's rounded value
  within 0.0005).
* Every league player keeps a row; a player absent from a tracking table gets missing
  features and a False coverage flag. A missing tracking file is reported, not fatal.
* After shrinkage, a verified 0 shooting volume stays exactly 0: the group prior must not
  give a confirmed non-shooter positive volume.

Defensive ACTIVITY is not defensive EFFECTIVENESS. Deflections and contests count how
often a player is involved; they do not show that the involvement worked. Deflections
carry a measured team/scheme effect (between-team share 0.13 vs 0.08 by chance), and
contests reflect role and assignment (and overlap with blocks for bigs, 0.78). Their
contribution must be validated, not assumed.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.feature_engineering import group_prior, shrink_toward_mean

SEASON = "2025-26"
TABLES = ("catch_shoot", "hustle")

# feature -> documentation. "kind" separates shooting from defensive ACTIVITY.
FEATURES: dict[str, dict[str, str]] = {
    "cs_fg3_pct": {
        "label": "Catch-and-shoot 3P%",
        "kind": "shooting accuracy",
        "meaning": "Catch-and-shoot 3PM / 3PA, recomputed from counts.",
        "caveat": "Noisy in one season (reliability: guards 0.42, wings ~0, bigs 0.23). "
                  "Missing (not 0%) with 0 attempts."},
    "cs_fg3a_per36": {
        "label": "Catch-and-shoot 3PA per 36",
        "kind": "shooting volume",
        "meaning": "Catch-and-shoot 3PA per 36 catch-and-shoot-table minutes.",
        "caveat": "Volume, not accuracy. Very stable (0.94-0.98) but reflects role as well "
                  "as skill. 0 for confirmed non-shooters."},
    "deflections_per36": {
        "label": "Deflections per 36",
        "kind": "defensive activity",
        "meaning": "Deflections per 36 hustle-table minutes.",
        "caveat": "Activity, not effectiveness. Measured team/scheme effect; overlaps "
                  "steals (0.84-0.87)."},
    "contests_3pt_per36": {
        "label": "3PT contests per 36",
        "kind": "defensive activity",
        "meaning": "Contested 3-point shots per 36 hustle-table minutes.",
        "caveat": "Activity, not effectiveness. Reflects role and assignment. Intended for "
                  "guards and wings."},
    "contests_2pt_per36": {
        "label": "2PT contests per 36",
        "kind": "defensive activity",
        "meaning": "Contested 2-point shots per 36 hustle-table minutes.",
        "caveat": "Activity, not effectiveness. Overlaps blocks for bigs (0.78). Intended "
                  "for bigs."},
}

# feature -> (sample-size column, k). Approved 2026-10-15 after Patch 3.0b.
SHRINKAGE: dict[str, tuple[str, float]] = {
    "cs_fg3_pct": ("cs_fg3a", 150.0),
    "cs_fg3a_per36": ("cs_minutes", 100.0),
    "deflections_per36": ("hustle_minutes", 100.0),
    "contests_3pt_per36": ("hustle_minutes", 100.0),
    "contests_2pt_per36": ("hustle_minutes", 100.0),
}
ZERO_PRESERVING = {"cs_fg3a_per36": "cs_fg3a"}   # feature -> attempts column proving 0

OUTPUT_COLUMNS = ["player_id", "player_name", "role_group", "minutes",
                  "has_catch_shoot", "cs_minutes", "cs_fg3a", "cs_fg3m",
                  "cs_fg3_pct", "cs_fg3a_per36",
                  "has_hustle", "hustle_minutes", "deflections",
                  "contested_shots_3pt", "contested_shots_2pt",
                  "deflections_per36", "contests_3pt_per36", "contests_2pt_per36"]


def _num(s) -> pd.Series:
    return pd.to_numeric(s, errors="coerce").astype(float)


def _ids(s: pd.Series) -> pd.Series:
    """1628983, 1628983.0 or "1628983" -> 1628983 (Int64); anything else -> <NA>."""
    x = pd.to_numeric(s, errors="coerce")
    ok = x.notna() & (x > 0) & (x == np.floor(x))
    return x.where(ok).astype("Int64")


def per36(count: pd.Series, minutes: pd.Series) -> pd.Series:
    """count / minutes * 36; missing when minutes are 0 or missing (never inf or 0)."""
    m = _num(minutes)
    return (_num(count) / m.where(m > 0)) * 36


def _keyed(df: pd.DataFrame, name: str) -> pd.DataFrame:
    d = df.copy()
    d["player_id"] = _ids(d["player_id"])
    bad = d["player_id"].isna()
    if bad.any():
        raise ValueError(f"{name}: {int(bad.sum())} row(s) without a valid player ID.")
    dup = d["player_id"].duplicated(keep=False)
    if dup.any():
        raise ValueError(f"{name}: duplicate player IDs {sorted(d.loc[dup, 'player_id'].unique())[:5]}")
    return d.set_index("player_id")


def build_tracking_features(league: pd.DataFrame, catch_shoot: pd.DataFrame | None,
                            hustle: pd.DataFrame | None) -> tuple[pd.DataFrame, list[str]]:
    """One row per league player with the tracking features (no shrinkage).

    ``catch_shoot`` / ``hustle`` are the derived tracking tables (lower-case columns, as
    written by ``src.tracking_ingestion``); pass None if a file is missing.
    Returns (features, data issues).
    """
    issues: list[str] = []
    lg = _keyed(league, "league file")
    out = pd.DataFrame(index=lg.index)
    out["player_name"] = lg.get("player_name")
    out["role_group"] = lg.get("role_group")
    out["minutes"] = _num(lg.get("minutes"))

    # ---- catch-and-shoot
    if catch_shoot is None:
        issues.append("Catch-and-shoot file missing: catch-and-shoot features are blank.")
        cs = pd.DataFrame(index=pd.Index([], dtype="Int64", name="player_id"))
    else:
        cs = _keyed(catch_shoot, "catch-and-shoot table")
        extra = cs.index.difference(out.index)
        if len(extra):
            issues.append(f"Catch-and-shoot: {len(extra)} player(s) not in the league file "
                          "were ignored.")
    out["has_catch_shoot"] = out.index.isin(cs.index)
    out["cs_minutes"] = _num(cs.get("minutes_tracking", pd.Series(dtype=float))).reindex(out.index)
    fg3a = _num(cs.get("catch_shoot_fg3a", pd.Series(dtype=float))).reindex(out.index)
    fg3m = _num(cs.get("catch_shoot_fg3m", pd.Series(dtype=float))).reindex(out.index)
    league_3pa = _num(lg.get("fg3a"))
    unrecorded = out["has_catch_shoot"] & fg3a.isna()
    verified_zero = unrecorded & (league_3pa == 0)
    fg3a[verified_zero] = 0.0
    fg3m[verified_zero & fg3m.isna()] = 0.0
    unexplained = unrecorded & ~verified_zero
    if unexplained.any():
        names = out.loc[unexplained, "player_name"].astype(str).tolist()
        issues.append(f"Catch-and-shoot 3PA missing for {int(unexplained.sum())} player(s) "
                      f"whose league 3PA is not 0; left missing: {', '.join(names[:5])}")
    out["cs_fg3a"] = fg3a
    out["cs_fg3m"] = fg3m
    out["cs_fg3_pct"] = fg3m / fg3a.where(fg3a > 0)
    out["cs_fg3a_per36"] = per36(fg3a, out["cs_minutes"])

    # ---- hustle
    if hustle is None:
        issues.append("Hustle file missing: deflection and contest features are blank.")
        hu = pd.DataFrame(index=pd.Index([], dtype="Int64", name="player_id"))
    else:
        hu = _keyed(hustle, "hustle table")
        extra = hu.index.difference(out.index)
        if len(extra):
            issues.append(f"Hustle: {len(extra)} player(s) not in the league file were ignored.")
    out["has_hustle"] = out.index.isin(hu.index)
    out["hustle_minutes"] = _num(hu.get("minutes_tracking", pd.Series(dtype=float))).reindex(out.index)
    for raw, feat in (("deflections", "deflections_per36"),
                      ("contested_shots_3pt", "contests_3pt_per36"),
                      ("contested_shots_2pt", "contests_2pt_per36")):
        out[raw] = _num(hu.get(raw, pd.Series(dtype=float))).reindex(out.index)
        out[feat] = per36(out[raw], out["hustle_minutes"])

    out = out.reset_index()
    return out[OUTPUT_COLUMNS], issues


def apply_shrinkage(features: pd.DataFrame, reference: pd.DataFrame,
                    use_groups: bool = True) -> pd.DataFrame:
    """Add ``<feature>_shrunk`` columns using the approved SHRINKAGE settings.

    Same machinery as v1: ``shrink_toward_mean`` toward the position-group mean of the
    reference pool's player values (``group_prior``). Missing values stay missing. A
    verified 0 shooting volume (0 attempts) stays exactly 0.
    """
    out = features.copy()
    for feat, (sample_col, k) in SHRINKAGE.items():
        prior = group_prior(out, reference, feat, use_groups)
        shrunk = shrink_toward_mean(out[feat], out[sample_col], prior, k)
        if feat in ZERO_PRESERVING:
            attempts = _num(out[ZERO_PRESERVING[feat]])
            shrunk = shrunk.where(~((attempts == 0) & (_num(out[feat]) == 0)), 0.0)
        out[f"{feat}_shrunk"] = shrunk
    return out


def tracking_path(table: str, season: str = SEASON,
                  processed_dir: Path | None = None) -> Path:
    if processed_dir is None:
        from src.data_ingestion import PROCESSED_DIR
        processed_dir = PROCESSED_DIR
    return Path(processed_dir) / f"tracking_{table}_{season}.csv"


def load_tracking_features(league: pd.DataFrame, season: str = SEASON,
                           processed_dir: Path | None = None
                           ) -> tuple[pd.DataFrame, list[str]]:
    """Read the committed derived tracking files and build the features.

    A missing file is reported in the issues list (its features are blank), not fatal.
    """
    tables = {}
    for t in TABLES:
        p = tracking_path(t, season, processed_dir)
        tables[t] = pd.read_csv(p) if p.exists() else None
    return build_tracking_features(league, tables["catch_shoot"], tables["hustle"])


def coverage_summary(features: pd.DataFrame, min_minutes: float = 500) -> dict:
    """Counts only (no scores, no rankings): what is present, missing or zero."""
    pool = features[_num(features["minutes"]) >= min_minutes]
    feats = list(FEATURES)
    return {
        "players": int(len(features)),
        "pool_players": int(len(pool)),
        "pool_with_catch_shoot": int(pool["has_catch_shoot"].sum()),
        "pool_with_hustle": int(pool["has_hustle"].sum()),
        "pool_missing": {f: int(pool[f].isna().sum()) for f in feats},
        "pool_zero_cs_3pa": int((pool["cs_fg3a"] == 0).sum()),
        "pool_zero_cs_3pa_by_group": {str(k): int(v) for k, v in
                                      pool[pool["cs_fg3a"] == 0]["role_group"]
                                      .value_counts().items()},
        "any_infinite": bool(np.isinf(features[feats].to_numpy(dtype=float)).any()),
        "kinds": {f: FEATURES[f]["kind"] for f in feats},
    }
