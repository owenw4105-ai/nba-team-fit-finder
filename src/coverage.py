"""Role coverage and team needs from the 0-100 role scores (h7b). Rules, not a model.

Replaces the head-count checklist ("does the top 9 have 1 rim protector, 3 creators?").
For each team, each **role family** and each horizon (right now / everyone healthy):

1. **Expected minutes**: the player's minutes per game in his role on this team
   (``src.needs.expected_minutes``) times an **availability factor** (``AVAILABILITY``:
   healthy 1.0, out but back soon 0.75, out long-term 0), fitted to 240 a night by
   ``src.rotation.baseline`` (h7k; before that the end of the bench lost its minutes
   first and short rotations stayed short).
2. **Coverage** (minutes a night): each player's minutes x his credit in the family,
   where credit = (score - 45) / 20, clipped to 0-1. A player scoring 65+ counts fully,
   45 or less not at all, 55 half. A player's family score is his best role score in it.
3. **Tier**, against the other 29 teams (Owen + ChatGPT review, 2026-12-07):
   * **need**: coverage in the league's bottom 25% *and* below the family's minimum
     adequacy level (``FAMILIES``). Needs drive the target rankings;
   * **moderate**: bottom 40% otherwise. Shown, but doesn't drive anything;
   * **ok**: the rest;
   * **not enough data**: more than ``MAX_THIN`` of the family's minutes come from
     players with an Insufficient sample (or no score), unless the team is adequate anyway.
   Percentiles are thresholds on the coverage numbers, so tied teams land in the same
   tier and the count per tier isn't forced. Every row keeps the coverage and league rank.

Families group the role scores so that "no post hub" alone never becomes a trade need.
Within a family a player's minutes count once, at his best role score in it. The roles
inside a family are still shown (``SPECIALISTS``: e.g. spot-up vs movement shooting,
primary creation = creation 80+), so the team page can say "shooting is fine, movement
shooting is thin" without that becoming a need.
Active hands, connecting and rebounding describe players but aren't needs.

The adequacy levels are hand-set starting points (Claude, 2026-12-07), written as players
on the floor (``FAMILIES``; x 48 = minutes a night from fully credited players). Review them against the counts ``python -m src.needs --all``
prints.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# family -> (label, side for the evidence label, role-score columns, adequacy in players
# on the floor). Adequacy x 48 = minutes a night: "a creator on the floor all game" = 1.0,
# "two shooters all game" = 2.0, "a rim protector half the game" = 0.5.
FAMILIES = {
    "creation": ("Creation", "off", ["creation", "post"], 1.0),
    "shooting": ("Shooting", "off", ["spot_up", "movement", "stretch_big"], 2.0),
    "finishing": ("Finishing", "off", ["roll_big", "slashing"], 0.75),
    "point_of_attack": ("Point-of-attack D", "def", ["point_of_attack"], 0.75),
    "perimeter_d": ("Perimeter D", "def", ["perimeter_d", "mobile_big"], 2.0),
    "rim_protection": ("Rim protection", "def", ["rim_protection"], 0.5),
    "size": ("Size (bigs)", "def", [], 1.0),     # minutes from bigs and wings who defend
                                                 # like bigs (role_scores.functional_bigs)
}
GAME = 48.0
FAMILY_LABEL = {k: v[0] for k, v in FAMILIES.items()}
CREDIT_FLOOR, CREDIT_FULL = 45.0, 65.0
NEED_PCT, MODERATE_PCT = 0.25, 0.40
MAX_THIN = 0.40
TEAM_MINUTES = 240.0
AVAILABILITY = {"available": 1.0, "out_short": 0.75, "out_long": 0.0}
HORIZONS = ("now", "full_health")
TIERS = ("need", "moderate", "ok", "not enough data")
# Lower-confidence families, with the reason shown on hover. Point-of-attack and
# perimeter D: their need flags move most when adequacy moves +-20% (threshold report,
# 2026-12-07). Finishing and creation (h7e): team stats disagree with the coverage numbers
# (h7d agreement check: FG% at the rim -0.21, assist rate -0.08). A label only: tiers and
# targets don't change.
LOWER_CONFIDENCE = {
    "point_of_attack": "Need flags here change most when the adequate level moves 20%: "
                       "treat as a weaker signal",
    "perimeter_d": "Need flags here change most when the adequate level moves 20%: "
                   "treat as a weaker signal",
    "finishing": "Team stats don't back this family up (teams flagged thin finish at the "
                 "rim better than average): treat as a weaker signal",
    "creation": "Team stats don't back this family up (assist and turnover rates barely "
                "match it): treat as a weaker signal",
}
SITUATION_TEXT = {
    "nobody": "No rotation player does this job (nobody scores above 45)",
    "short": "Some coverage, not enough minutes",
    "thin": "Too little data on the players who play these minutes",
}

# Specialist breakdown inside a family (ChatGPT review, 2026-12-07: "family-level needs,
# role-level explanations"). Shown, never a need on its own. Each entry: label, role-score
# column, minimum score (None = the usual 45-65 credit), and the minutes a night under
# which the team page calls it limited.
SPECIALISTS = {
    "creation": [("Primary creation (80+)", "creation", 80.0, 24.0)],
    "shooting": [("Spot-up", "spot_up", None, 24.0), ("Movement", "movement", None, 12.0),
                 ("Stretch big", "stretch_big", None, 12.0)],
    "finishing": [("Roll / lob", "roll_big", None, 12.0), ("Slashing", "slashing", None, 12.0)],
    "perimeter_d": [("Perimeter contests", "perimeter_d", None, 24.0),
                    ("Mobile bigs", "mobile_big", None, 12.0)],
}

# the yes/no role labels (src.roles) that belong to each family: used to rate a target's
# quality on the skill that fills the need, and to highlight tags on the cards
LABEL_FAMILY = {
    "Primary creator": "creation", "Offensive hub (high usage)": "creation",
    "Secondary creator": "creation", "Post hub": "creation",
    "Spot-up spacer": "shooting", "Movement shooter": "shooting", "Stretch big": "shooting",
    "Roll / lob big": "finishing", "Slasher / cutter": "finishing",
    "Point-of-attack defender (guards top options)": "point_of_attack",
    "Perimeter contester (3PT contests)": "perimeter_d",
    "Mobile big (contests out to the arc)": "perimeter_d",
    "Rim protector (blocks + 2PT contests)": "rim_protection",
}


def credit(score) -> pd.Series | float:
    """0-1 credit for a 0-100 role score: 45 or less = 0, 65+ = 1, linear between."""
    s = pd.to_numeric(score, errors="coerce")
    return np.clip((s - CREDIT_FLOOR) / (CREDIT_FULL - CREDIT_FLOOR), 0, 1)


def family_scores(rs: pd.DataFrame) -> pd.DataFrame:
    """player_id -> best role score per family (size: 100 for bigs, 0 otherwise), plus
    each side's evidence label."""
    r = rs.drop_duplicates("player_id").set_index("player_id")
    out = pd.DataFrame(index=r.index)
    for fam, (_, _, cols, _) in FAMILIES.items():
        if fam == "size":
            fb = r["functional_big"].fillna(False).astype(bool) if "functional_big" in r \
                else False
            out[fam] = np.where((r["pos_group"] == "big") | fb, 100.0,
                                np.where(r["pos_group"].notna(), 0.0, np.nan))
        else:
            have = [c for c in cols if c in r]
            out[fam] = r[have].max(axis=1, skipna=True) if have else np.nan
    out["pos_group"] = r["pos_group"]
    for side in ("off", "def"):
        out[f"{side}_evidence"] = r.get(f"{side}_evidence", "")
    if "connecting" in r:
        out["connecting"] = r["connecting"]
    for specs in SPECIALISTS.values():
        for _, col, _, _ in specs:
            if col in r and f"r_{col}" not in out:
                out[f"r_{col}"] = r[col]
    return out


def specialists(t: pd.DataFrame, fs: pd.DataFrame, mins: pd.Series, fam: str
                ) -> tuple[str, str]:
    """('Spot-up 70 · Movement 12 · Stretch big 8 mpg', 'limited: Movement') for one
    family. Each role counted on its own, so these don't add up to the family total (a
    player who both spots up and runs off screens counts once in the family)."""
    specs = SPECIALISTS.get(fam)
    if not specs:
        return "", ""
    pid = pd.to_numeric(t["nba_player_id"], errors="coerce")
    parts, thin = [], []
    for label, col, min_score, limited in specs:
        sc = pid.map(fs[f"r_{col}"]) if f"r_{col}" in fs else pd.Series(np.nan, index=t.index)
        c = ((sc >= min_score).astype(float) if min_score is not None else credit(sc)).fillna(0)
        v = float((mins * c).sum())
        parts.append(f"{label} {v:.0f}")
        if v < limited:
            thin.append(label)
    return " · ".join(parts) + " mpg", ("limited: " + ", ".join(thin)) if thin else ""


def raw_minutes(t: pd.DataFrame, horizon: str) -> pd.Series:
    """Expected minutes x availability (everyone at full minutes for full health)."""
    if horizon == "full_health":
        return t["expected_mpg"].fillna(0).astype(float)
    return (t["expected_mpg"].fillna(0) * t["status"].map(AVAILABILITY).fillna(1.0)
            ).astype(float)


def team_minutes(t: pd.DataFrame, horizon: str) -> pd.Series:
    """Minutes a night for each player in one horizon: ``src.rotation.baseline`` (h7k),
    the same baseline the trade views use. 240 in all when it can be: above 240 the top
    five keep theirs and every bench player gives up the same minutes; below it the
    rotation picks up the rest."""
    from src.rotation import baseline
    m = raw_minutes(t, horizon)
    return pd.Series(baseline(m.to_numpy(), np.array([""] * len(m), dtype=object)),
                     index=m.index)


def team_minutes_h7c(t: pd.DataFrame, horizon: str) -> pd.Series:
    """The trim the h7c backtest was run with (before h7k): above 240 the end of the bench
    loses its minutes first; below 240 nothing is added. Kept so the backtest's published
    result can be rerun exactly; nothing else uses it."""
    m = raw_minutes(t, horizon)
    order = m.sort_values(ascending=False, kind="mergesort")
    before = order.cumsum() - order
    trimmed = order.clip(upper=(TEAM_MINUTES - before).clip(lower=0))
    return trimmed.reindex(m.index)


def team_coverage(t: pd.DataFrame, fs: pd.DataFrame, horizon: str,
                  minutes_fn=None) -> pd.DataFrame:
    """One row per family for one team table (src.needs.team_table + status).
    ``minutes_fn``: ``team_minutes`` (default) or ``team_minutes_h7c`` for the backtest."""
    mins = (minutes_fn or team_minutes)(t, horizon)
    pid = pd.to_numeric(t["nba_player_id"], errors="coerce")
    rows = []
    known = pid.map(fs["pos_group"]).notna() if "pos_group" in fs else pd.Series(
        False, index=t.index)
    for fam, (label, side, _, floor) in FAMILIES.items():
        adequate = floor * GAME
        score = pid.map(fs[fam]) if fam in fs else pd.Series(np.nan, index=t.index)
        c = credit(score).fillna(0)
        cov = mins * c
        # no score because the role isn't his position's (guards have no rim protection
        # score) counts as 0, not as missing data
        if fam == "size":
            thin = ~known
        else:
            ev = pid.map(fs[f"{side}_evidence"])
            thin = ~known | (ev == "Insufficient")
        tot = mins.sum()
        thin_share = float(mins[thin].sum() / tot) if tot > 0 else 1.0
        played = mins > 0
        avg = (float(np.average(score[played & score.notna()],
                                weights=mins[played & score.notna()]))
               if (played & score.notna()).any() else np.nan)
        top = (pd.DataFrame({"n": t["player_name"], "m": cov, "s": score})
               .query("m > 0.5").sort_values("m", ascending=False).head(3))
        breakdown, limited = specialists(t, fs, mins, fam)
        rows.append({"horizon": horizon, "family": fam, "label": label,
                     "breakdown": breakdown, "specialist_note": limited,
                     "coverage": round(float(cov.sum()), 1), "adequate_mpg": adequate,
                     "avg_score": round(avg, 1) if pd.notna(avg) else np.nan,
                     "thin_share": round(thin_share, 2),
                     "contributors": ", ".join(f"{n} {m:.0f} ({s:.0f})"
                                               for n, m, s in top.itertuples(index=False))})
    return pd.DataFrame(rows)


def assign_tiers(cov: pd.DataFrame) -> pd.DataFrame:
    """League rank, percentile thresholds and tier per (horizon, family). Expects one row
    per team, horizon and family (``team_slug`` column)."""
    out = []
    for (h, fam), g in cov.groupby(["horizon", "family"], sort=False):
        g = g.copy()
        g["league_rank"] = g["coverage"].rank(ascending=False, method="min").astype(int)
        g["teams"] = len(g)
        cut_need = g["coverage"].quantile(NEED_PCT)
        cut_mod = g["coverage"].quantile(MODERATE_PCT)
        below = g["coverage"] < g["adequate_mpg"]
        tier = np.where((g["coverage"] <= cut_need) & below, "need",
                        np.where(g["coverage"] <= cut_mod, "moderate", "ok"))
        thin = (g["thin_share"] > MAX_THIN) & below
        g["tier"] = np.where(thin & (tier != "ok"), "not enough data", tier)
        g["gap_mpg"] = np.where(g["tier"] == "need",
                                (g["adequate_mpg"] - g["coverage"]).clip(lower=0), 0.0)
        g["situation"] = np.where(g["tier"] == "not enough data", "thin",
                                  np.where(g["coverage"] < 1, "nobody",
                                           np.where(below, "short", "")))
        g["confidence"] = "lower" if fam in LOWER_CONFIDENCE else ""
        g["confidence_note"] = LOWER_CONFIDENCE.get(fam, "")
        out.append(g)
    return pd.concat(out, ignore_index=True)


TIER_ORDER = {"ok": 0, "moderate": 1, "need": 2}


def tier_cuts(cov: pd.DataFrame, horizon: str = "now") -> dict[str, tuple[float, float, float]]:
    """family -> (need cut, moderate cut, adequate mpg) for one horizon, the same
    thresholds ``assign_tiers`` used. For asking "which tier would this team be in with
    X minutes covered?" without re-ranking the league (h7e package check)."""
    out = {}
    for fam, g in cov[cov["horizon"] == horizon].groupby("family", sort=False):
        out[fam] = (float(g["coverage"].quantile(NEED_PCT)),
                    float(g["coverage"].quantile(MODERATE_PCT)),
                    float(g["adequate_mpg"].iloc[0]))
    return out


def tier_for(value: float, cuts: tuple[float, float, float]) -> str:
    """need / moderate / ok for a coverage number against fixed league cuts (the
    not-enough-data tier is left out: it depends on sample sizes, not on minutes)."""
    cut_need, cut_mod, adequate = cuts
    if value <= cut_need and value < adequate:
        return "need"
    return "moderate" if value <= cut_mod else "ok"


def league_coverage(tables: pd.DataFrame, rs: pd.DataFrame,
                    minutes_fn=None) -> pd.DataFrame:
    """Coverage and tiers for every team (``tables`` from ``src.needs.build_league``)."""
    fs = family_scores(rs)
    parts = []
    for slug, t in tables.groupby("team_slug", sort=True):
        for h in HORIZONS:
            parts.append(team_coverage(t, fs, h, minutes_fn).assign(team_slug=slug))
    return assign_tiers(pd.concat(parts, ignore_index=True))


def reason(r) -> str:
    """'27th of 30, 14 mpg covered (adequate: 24) - Hartenstein 9 (66), ...'"""
    head = (f"{_ordinal(r['league_rank'])} of {r['teams']}, {r['coverage']:.0f} mpg covered "
            f"(adequate: {r['adequate_mpg']:.0f})")
    if r["tier"] == "not enough data":
        head += f"; {r['thin_share']:.0%} of the minutes have too little data"
    elif r.get("situation") == "nobody":
        head += "; no rotation player does this job"
    if r.get("confidence") == "lower":
        head += " [lower-confidence family]"
    return head + (f" - {r['contributors']}" if isinstance(r["contributors"], str)
                   and r["contributors"] else "")


def _ordinal(n) -> str:
    n = int(n)
    suf = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suf}"


def needs_rows(cov: pd.DataFrame) -> pd.DataFrame:
    """The needs file: needs and moderate weaknesses, both horizons, in the columns the
    app reads (``need``, ``minutes`` = gap, ``short_term_only`` = a need now that is gone
    when everyone is healthy), plus the coverage numbers."""
    c = cov[cov["tier"].isin(["need", "moderate"])].copy()
    for col in ("situation", "confidence", "confidence_note"):
        if col not in c:
            c[col] = ""
    full = cov[cov["horizon"] == "full_health"].set_index(["team_slug", "family"])["tier"]
    later = [full.get((s, f), "ok") for s, f in zip(c["team_slug"], c["family"])]
    c["short_term_only"] = (c["horizon"] == "now") & (c["tier"] == "need") & \
        pd.Series([x != "need" for x in later], index=c.index)
    c["need"] = c["label"]
    c["kind"] = c["tier"]
    c["side"] = c["family"].map(lambda f: "offense" if FAMILIES[f][1] == "off" else "defense")
    c["minutes"] = c["gap_mpg"].where(c["tier"] == "need")
    c["from_players"] = c["contributors"]
    c["reason"] = [reason(r) for _, r in c.iterrows()]
    c["priority"] = c["gap_mpg"] + (c["tier"] == "need") * 100
    cols = ["team_slug", "horizon", "need", "family", "tier", "side", "kind", "minutes",
            "from_players", "short_term_only", "reason", "priority", "coverage",
            "adequate_mpg", "league_rank", "teams", "avg_score", "thin_share", "breakdown",
            "specialist_note", "situation", "confidence", "confidence_note"]
    return (c.sort_values(["team_slug", "horizon", "priority"], ascending=[True, False, False],
                          kind="mergesort")[cols].reset_index(drop=True))


def tier_counts(cov: pd.DataFrame, horizon: str = "now") -> pd.DataFrame:
    """Teams per tier and family (for the review printout)."""
    g = cov[cov["horizon"] == horizon]
    return (g.pivot_table(index="family", columns="tier", values="team_slug",
                          aggfunc="count", fill_value=0)
            .reindex(columns=list(TIERS), fill_value=0).reindex(list(FAMILIES)))
