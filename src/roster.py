"""Score OKC's current roster with the *existing* model, for diagnosis and comparison.

Nothing here changes how anyone is scored. Roster players go through the same
``build_features`` → ``score_candidates`` functions, against the same league
reference pool, as the candidates. So a roster player's fit score sits on the same
scale as a candidate's. A given player gets the same score whichever list he is in.

What this module adds:

* **Sample status.** Every roster member is kept, and each one is labeled:

  - ``ok``: enough minutes, so the player is scored.
  - ``small``: 500-799 minutes. Scored, but flagged.
  - ``insufficient``: under 500 minutes. Not scored.
  - ``no_stats``: not in the stats file (rookies, players who didn't play).
  - ``invalid_id``: the roster row can't be matched to any player.

  Unscored players get missing values (NaN), never zeros.
* **A relationship heuristic** between a candidate and the scored OKC players:
  potential replacement, complementary addition, or unclear role. It is a
  transparent rule of thumb for orienting a comparison, not a fact about how
  OKC would use the player.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.config import (COMPONENT_LABELS, COMPONENTS, LOW_SAMPLE_MINUTES,
                        MIN_REFERENCE_MINUTES, STRENGTH_THRESHOLD, USAGE_BAND)
from src.feature_engineering import build_features
from src.fit_model import score_candidates

SAMPLE_LABELS = {
    "ok": "Sufficient sample",
    "small": "Small sample (scored, treat with caution)",
    "insufficient": "Insufficient sample (not scored)",
    "no_stats": "No stats in this season (not scored)",
    "invalid_id": "Invalid roster record (not scored)",
}

# A candidate counts as a "potential replacement" for an OKC player when their
# five component percentiles differ by no more than this on average (root mean
# square, in percentile points). Chosen as a round, readable number, not fitted.
REPLACEMENT_MAX_GAP = 15.0

# A same-position comparison group this small is flagged as thin in explanations.
THIN_GROUP_MAX = 2

# League columns renamed on merge so they can't be mistaken for current-roster facts.
_LEAGUE_RENAMES = {"player_name": "stats_player_name", "team": "stats_team",
                   "position": "stats_position", "height": "stats_height", "age": "stats_age",
                   "season": "stats_season", "source": "stats_source",
                   "retrieved_date": "stats_retrieved_date", "data_status": "stats_data_status"}


def normalize_player_id(ids: pd.Series) -> pd.Series:
    """Turn IDs given as 1628983, 1628983.0 or "1628983" into the string "1628983".

    Anything that isn't a positive whole number becomes missing (None).
    """
    num = pd.to_numeric(ids, errors="coerce")
    valid = num.notna() & (num > 0) & (num == np.floor(num))
    out = pd.Series([None] * len(ids), index=ids.index, dtype="object")
    out[valid] = num[valid].astype("int64").astype(str)
    return out


def clean_roster(roster: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Normalize IDs, flag invalid ones, and remove duplicate entries for the same player.

    Rows with an invalid ID are *kept* (status ``invalid_id``) so nobody vanishes
    silently. For duplicate IDs the first row is kept and the rest are reported.
    """
    issues: list[str] = []
    r = roster.copy().reset_index(drop=True)
    if "player_id" not in r.columns:
        r["player_id"] = pd.NA
    if "player_name" not in r.columns:
        r["player_name"] = "(unnamed)"
    r["player_key"] = normalize_player_id(r["player_id"])

    for _, row in r[r["player_key"].isna()].iterrows():
        issues.append(f"{row['player_name']}: missing or invalid player ID "
                      f"({row['player_id']!r}); shown but not scored.")

    dup = r["player_key"].notna() & r["player_key"].duplicated(keep="first")
    for _, row in r[dup].iterrows():
        issues.append(f"{row['player_name']}: duplicate roster entry for ID "
                      f"{row['player_key']} removed.")
    return r[~dup].reset_index(drop=True), issues


def score_roster(roster: pd.DataFrame, league: pd.DataFrame, weights: dict[str, float], *,
                 use_groups: bool = True, reference: pd.DataFrame | None = None,
                 min_minutes: float = MIN_REFERENCE_MINUTES,
                 small_minutes: float = LOW_SAMPLE_MINUTES) -> tuple[pd.DataFrame, list[str]]:
    """Score every roster member with the existing pipeline; label who can't be scored.

    Args:
        roster: Current roster, one row per player (needs ``player_id`` and ``player_name``).
        league: League-wide stats for the reference season (``league_players_<season>.csv``).
        weights: Team-priority weights, the same ones used for the candidates.
        use_groups: Same meaning as for the candidates.
        reference: Percentile pool. Pass the app's pool so scores match the candidates
            exactly. Default: league players with ``min_minutes`` or more.
        min_minutes: Below this, a player is "insufficient" and is not scored.
        small_minutes: Below this (but at or above ``min_minutes``), a player is
            scored but flagged "small".

    Returns:
        A frame with one row per roster member, plus a list of data issues. Scored
        players come first, sorted by minutes. Score columns are NaN for everyone
        who isn't scored.
    """
    r, issues = clean_roster(roster)

    lg = league.copy()
    lg["player_key"] = normalize_player_id(lg["player_id"])
    lg = lg.dropna(subset=["player_key"])
    if lg["player_key"].duplicated().any():
        issues.append("League stats file has duplicate player IDs; first row used.")
        lg = lg.drop_duplicates("player_key")
    if reference is None:
        reference = league[pd.to_numeric(league["minutes"], errors="coerce") >= min_minutes]

    stats = lg.drop(columns=["player_id"]).rename(columns=_LEAGUE_RENAMES)
    merged = r.merge(stats, on="player_key", how="left")

    minutes = pd.to_numeric(merged.get("minutes"), errors="coerce")
    has_stats = merged["player_key"].notna() & merged["stats_player_name"].notna()
    eligible = has_stats & (minutes >= min_minutes)

    status = pd.Series("no_stats", index=merged.index, dtype="object")
    status[merged["player_key"].isna()] = "invalid_id"
    status[has_stats & ~(minutes >= min_minutes)] = "insufficient"
    status[eligible & (minutes < small_minutes)] = "small"
    status[eligible & (minutes >= small_minutes)] = "ok"
    merged["sample_status"] = status
    merged["sample_label"] = status.map(SAMPLE_LABELS)
    merged["scored"] = eligible

    if eligible.any():
        # Rebuild the scoring frame with the league's own column names, exactly as
        # the candidate pipeline sees them, and run the unchanged scoring functions.
        to_score = lg.set_index("player_key").loc[merged.loc[eligible, "player_key"]]
        to_score = to_score.reset_index()
        scored = score_candidates(build_features(to_score, reference=reference,
                                                 use_groups=use_groups), weights)
        scored = scored.drop(columns=["fit_rank"])
        new_cols = [c for c in scored.columns if c not in lg.columns or c == "player_key"]
        merged = merged.merge(scored[new_cols], on="player_key", how="left")
    else:
        for c in COMPONENTS + ["fit_score", "fit_coverage"] + [f"contrib_{c}" for c in COMPONENTS]:
            merged[c] = np.nan

    order = merged.assign(_unscored=~merged["scored"], _min=minutes.fillna(-1))
    order = order.sort_values(["_unscored", "_min"], ascending=[True, False])
    return order.drop(columns=["_unscored", "_min"]).reset_index(drop=True), issues


def roster_profile(scored_roster: pd.DataFrame) -> pd.Series:
    """Minutes-weighted average of each component over the scored roster players.

    Diagnostic only: it is the generic model's picture of the team, not a needs model.
    """
    s = scored_roster[scored_roster["scored"]]
    if s.empty:
        return pd.Series(np.nan, index=COMPONENTS)
    w = pd.to_numeric(s["minutes"], errors="coerce")
    return pd.Series({c: float(np.average(s[c], weights=w)) for c in COMPONENTS})


@dataclass
class Relationship:
    kind: str                       # "Potential replacement" | "Complementary addition" | "Unclear role"
    reason: str
    incumbent_key: str | None = None  # suggested OKC player to compare against (may be None)
    incumbent_name: str | None = None
    gap: float | None = None          # RMS component gap to the suggested incumbent
    added_skills: list[str] = field(default_factory=list)
    higher_count: int | None = None   # replacement only: components where candidate > incumbent
    group_size: int | None = None     # scored OKC players in the candidate's position group
    # complementary only: OKC players in *other* position groups already at 70+ in an added skill
    cross_group: dict[str, list[str]] = field(default_factory=dict)


def profile_gap(a: pd.Series, b: pd.Series) -> float:
    """Root-mean-square difference across the five component percentiles."""
    diffs = [a[c] - b[c] for c in COMPONENTS if pd.notna(a.get(c)) and pd.notna(b.get(c))]
    return float(np.sqrt(np.mean(np.square(diffs)))) if diffs else np.nan


def suggest_relationship(candidate: pd.Series, okc_scored: pd.DataFrame, *,
                         usage_cap: float = USAGE_BAND[1],
                         max_gap: float = REPLACEMENT_MAX_GAP) -> Relationship:
    """Heuristic: how might a candidate relate to OKC's scored players?

    Rules (all labeled as a heuristic in the app):
      1. The candidate needs all five component scores, else "Unclear role".
      2. Only OKC players in the same position group are compared. The candidate
         himself is excluded if he is already on the roster.
      3. "Potential replacement": the closest same-group OKC player whose usage is at
         or below ``usage_cap`` is within ``max_gap`` RMS percentile points.
         Higher-usage players are treated as primary creators, not role players a
         trade target would replace. This reuses the existing usage-band assumption.
      4. "Complementary addition": otherwise, the candidate scores at or above the
         strength threshold in a component where no same-group OKC player does.
      5. "Unclear role": none of the above.

    The explanations add context without changing which label is chosen. A replacement
    explanation says in how many components the candidate scores higher than the
    incumbent. A complementary explanation names OKC players in other position groups
    who already score 70+ in the added skill, and flags a thin comparison group.
    """
    if any(pd.isna(candidate.get(c)) for c in COMPONENTS):
        return Relationship("Unclear role", "He doesn't have all five component scores, so "
                            "there's no reliable profile to compare.")
    cand_key = normalize_player_id(pd.Series([candidate.get("player_id")])).iloc[0]
    pool = okc_scored[okc_scored["scored"]] if "scored" in okc_scored else okc_scored
    if cand_key is not None:
        pool = pool[pool["player_key"] != cand_key]
    group = candidate.get("role_group")
    same = pool[pool["role_group"] == group]
    group_size = len(same)
    if same.empty:
        return Relationship("Unclear role", f"No OKC {group} has a sufficient 2025-26 "
                            "sample to compare against.")

    gaps = same.apply(lambda r: profile_gap(candidate, r), axis=1).dropna()
    if gaps.empty:
        return Relationship("Unclear role", f"OKC's {group}s have no comparable component "
                            "scores.")
    same = same.loc[gaps.index]
    role_players = same[pd.to_numeric(same["usg_pct"], errors="coerce") <= usage_cap]
    if not role_players.empty:
        rp_gaps = gaps[role_players.index]
        best = rp_gaps.idxmin()
        if rp_gaps[best] <= max_gap:
            inc = same.loc[best]
            higher = sum(int(candidate[c] > inc[c]) for c in COMPONENTS)
            direction = (" (lower or equal in all five)" if higher == 0 else
                         " (higher in all five)" if higher == len(COMPONENTS) else "")
            return Relationship(
                "Potential replacement",
                f"His component profile is closest to {inc['player_name']}'s (average gap "
                f"{rp_gaps[best]:.0f} percentile points), so he'd likely compete for that "
                f"role rather than add a new one. Under this model he scores higher than "
                f"{inc['player_name']} in {higher} of {len(COMPONENTS)} components{direction}. "
                "That is a model-based comparison, not a basketball judgment of who is better.",
                inc["player_key"], inc["player_name"], float(rp_gaps[best]),
                higher_count=higher, group_size=group_size)

    nearest = same.loc[gaps.idxmin()]
    group_best = same[COMPONENTS].max()
    added_cols = [c for c in COMPONENTS
                  if candidate[c] >= STRENGTH_THRESHOLD and group_best[c] < STRENGTH_THRESHOLD]
    added = [COMPONENT_LABELS[c] for c in added_cols]
    if added:
        others = pool[pool["role_group"] != group]
        cross: dict[str, list[str]] = {}
        context = []
        for c in added_cols:
            hits = others[others[c] >= STRENGTH_THRESHOLD].sort_values(c, ascending=False)
            cross[COMPONENT_LABELS[c]] = [
                f"{r['player_name']} ({r['role_group']}, {r[c]:.0f})" for _, r in hits.iterrows()]
            if len(hits):
                shown = cross[COMPONENT_LABELS[c]][:3]
                more = f" and {len(hits) - 3} more" if len(hits) > 3 else ""
                context.append(f"{COMPONENT_LABELS[c].lower()}: {', '.join(shown)}{more}")
        if context:
            cross_text = (" Elsewhere on the roster, OKC players at other positions already "
                          f"score {STRENGTH_THRESHOLD:.0f}+ in " + "; ".join(context) + ". "
                          "Each is scored against his own comparison group, so OKC may already "
                          "cover this skill from another position.")
        else:
            cross_text = (f" No OKC player at another position scores {STRENGTH_THRESHOLD:.0f}+ "
                          "in it either.")
        thin = (f" Only {group_size} OKC {group}{'' if group_size == 1 else 's'} "
                f"{'has' if group_size == 1 else 'have'} a sufficient sample, so this "
                "comparison group is thin." if group_size <= THIN_GROUP_MAX else "")
        return Relationship(
            "Complementary addition",
            f"He scores {STRENGTH_THRESHOLD:.0f}+ in {', '.join(added).lower()}, where no OKC "
            f"{group} with a sufficient sample does.{thin}{cross_text} "
            f"{nearest['player_name']} is the closest OKC profile, shown for reference.",
            nearest["player_key"], nearest["player_name"], float(gaps[nearest.name]), added,
            group_size=group_size, cross_group=cross)

    return Relationship(
        "Unclear role",
        f"No OKC {group} role player has a close profile match, and he doesn't add a "
        f"{STRENGTH_THRESHOLD:.0f}+ component that OKC's {group}s lack. Pick a comparison "
        "manually if you have one in mind.")
