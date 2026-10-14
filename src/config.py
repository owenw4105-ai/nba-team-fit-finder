"""Central configuration: metric registry, component definitions, default weights.

Everything that is a *modeling assumption* lives here so it is easy to find,
inspect in the app, and change without touching scoring code.
"""
from __future__ import annotations

from dataclasses import dataclass

# --------------------------------------------------------------------------
# Fit components (the five team-need dimensions)
# --------------------------------------------------------------------------
COMPONENTS: list[str] = ["shooting", "playmaking", "defense", "rebounding", "role_fit"]

COMPONENT_LABELS: dict[str, str] = {
    "shooting": "Shooting",
    "playmaking": "Playmaking",
    "defense": "Defense",
    "rebounding": "Rebounding",
    "role_fit": "Role compatibility",
}


@dataclass(frozen=True)
class Metric:
    """One input statistic and how it feeds the fit model.

    Attributes:
        column: Column name in the candidate dataset.
        component: Which fit component this metric contributes to.
        label: Human-readable name.
        higher_is_better: False for stats like turnover rate.
        weight: Relative weight *within* its component.
        evidence: "skill" if it measures the skill fairly directly,
            "proxy" if it is an indirect or context-dependent indicator.
        shrink_by: Sample-size column used to regress the stat toward the
            pool average (None = no shrinkage).
        shrink_k: Prior strength, in the units of ``shrink_by``. A player
            with exactly ``shrink_k`` attempts/minutes is pulled halfway to
            the average.
        pre_scaled: True if the column is already on a 0-100 scale and should
            not be converted to a percentile.
        note: Plain-English caveat shown in the app.
    """

    column: str
    component: str
    label: str
    higher_is_better: bool = True
    weight: float = 1.0
    evidence: str = "skill"
    shrink_by: str | None = None
    shrink_k: float = 0.0
    pre_scaled: bool = False
    note: str = ""


METRICS: list[Metric] = [
    # --- Shooting -------------------------------------------------------
    Metric("fg3_pct", "shooting", "3P%", weight=1.0, evidence="skill",
           shrink_by="fg3a", shrink_k=300,
           note="Accuracy is very noisy below a few hundred attempts, so it is "
                "regressed toward the pool average by attempts."),
    Metric("fg3a_per100", "shooting", "3PA per 100 poss.", weight=1.0, evidence="proxy",
           note="Volume signals willingness/defensive respect; it does not measure "
                "accuracy. Kept separate from 3P% rather than using 3PM, which "
                "would mix the two."),
    Metric("ft_pct", "shooting", "FT%", weight=0.5, evidence="proxy",
           shrink_by="fta", shrink_k=100,
           note="Stabilizes faster than 3P% and is a decent indicator of shooting touch."),
    # --- Playmaking -----------------------------------------------------
    Metric("ast_pct", "playmaking", "AST%", weight=1.0, evidence="proxy",
           shrink_by="minutes", shrink_k=500,
           note="Depends on role and teammates' finishing; a proxy for passing, "
                "not a direct measure of creation."),
    Metric("tov_pct", "playmaking", "TOV%", higher_is_better=False, weight=0.6,
           evidence="skill", shrink_by="minutes", shrink_k=500,
           note="Lower is better. Low-usage players often have low TOV% simply "
                "because they handle the ball less."),
    # --- Defense --------------------------------------------------------
    Metric("d_fg_diff", "defense", "Matchup FG% vs. expected", higher_is_better=False,
           weight=1.0, evidence="proxy", shrink_by="d_fga", shrink_k=400,
           note="NBA.com tracking: opponents' FG% when he is the closest defender, minus "
                "their usual FG%. Negative = good. Noisy, and depends on who he is "
                "assigned to guard and on help defense."),
    Metric("stl_per100", "defense", "Steals per 100", weight=0.5, evidence="proxy",
           shrink_by="minutes", shrink_k=500,
           note="Activity indicator; gambling can inflate it."),
    Metric("blk_per100", "defense", "Blocks per 100", weight=0.5, evidence="proxy",
           shrink_by="minutes", shrink_k=500,
           note="Rim-protection indicator; strongly position-dependent."),
    # --- Rebounding -----------------------------------------------------
    Metric("drb_pct", "rebounding", "DRB%", weight=1.0, evidence="skill",
           shrink_by="minutes", shrink_k=500,
           note="Partly scheme-dependent (who is assigned to box out)."),
    Metric("orb_pct", "rebounding", "ORB%", weight=0.5, evidence="skill",
           shrink_by="minutes", shrink_k=500,
           note="Also reflects team strategy (crashing vs. getting back)."),
    # --- Role compatibility --------------------------------------------
    Metric("ts_pct", "role_fit", "TS%", weight=1.0, evidence="skill",
           shrink_by="minutes", shrink_k=500,
           note="Scoring efficiency. Efficiency at lower usage is what a "
                "complementary player needs."),
    Metric("usage_fit", "role_fit", "Usage-band fit", weight=1.0, evidence="proxy",
           pre_scaled=True,
           note="Derived: 100 when usage sits inside the target band, falling off "
                "outside it. Assumes OKC's primary creators already absorb high "
                "usage — an assumption to verify against the real roster."),
]

# Target usage band for a complementary role player (percent of possessions).
USAGE_BAND: tuple[float, float] = (16.0, 22.0)
USAGE_PENALTY_PER_POINT: float = 10.0

# Player-quality indicator shown beside (never inside) the fit score.
QUALITY_COLUMN: str = "pie"
QUALITY_LABEL: str = "PIE (quality)"
QUALITY_HELP: str = ("Player Impact Estimate from NBA.com: share of game events a player "
                     "accounts for while on court (league average ~10). A general quality "
                     "signal, deliberately NOT part of the fit score.")

# League reference pool for percentiles: players with at least this many minutes.
MIN_REFERENCE_MINUTES: float = 500.0

# Below this many minutes a player is flagged as a small sample.
LOW_SAMPLE_MINUTES: float = 800.0

# Minimum players in a position group before group percentiles are trusted;
# otherwise percentiles fall back to the whole reference pool.
MIN_GROUP_SIZE: int = 5

# Component scores at/above or at/below these thresholds become
# "strengths" / "weaknesses" in explanations.
STRENGTH_THRESHOLD: float = 70.0
WEAKNESS_THRESHOLD: float = 35.0

# --------------------------------------------------------------------------
# Team-priority weights. Illustrative defaults — NOT an objective statement
# of what OKC needs. Any non-negative numbers work; they are normalized.
# --------------------------------------------------------------------------
DEFAULT_WEIGHTS: dict[str, float] = {
    "shooting": 30,
    "playmaking": 15,
    "defense": 25,
    "rebounding": 10,
    "role_fit": 20,
}

SCENARIOS: dict[str, dict[str, float]] = {
    "Balanced (illustrative default)": DEFAULT_WEIGHTS,
    "Prioritize shooting & spacing": {
        "shooting": 50, "playmaking": 10, "defense": 15, "rebounding": 5, "role_fit": 20},
    "Prioritize defensive versatility": {
        "shooting": 15, "playmaking": 10, "defense": 50, "rebounding": 15, "role_fit": 10},
    "Secondary creation": {
        "shooting": 20, "playmaking": 45, "defense": 10, "rebounding": 5, "role_fit": 20},
    "Size & rebounding": {
        "shooting": 10, "playmaking": 10, "defense": 30, "rebounding": 40, "role_fit": 10},
}
