"""Team posture: contender / middle / seller (h7f). Rules, plus Owen's hand-set overrides.

Before h7f the posture came from win % alone (40% or under: seller, 60% or over: buyer).
Twenty-odd games in that was too blunt (Owen, 2026-12-08): Toronto was the 10th seed and
over the tax, Indiana half a game out and over the tax, both "sellers".

Automatic rules (``RULES``), on the standings and the payroll:

* **contender** (stored as ``buyer``, the label the rest of the code and last deadline's
  evidence use): 5+ games clear of the play-in line (the 10th seed in its conference), or a
  point differential of +5 a game or better;
* **seller**: 2+ games behind the 10th seed, a differential of -5 or worse, *and* not paying
  the tax (a team over the tax isn't tearing it down in December);
* **middle**: everyone else.

``data/manual/team_posture.csv`` (team_slug, posture, note) beats the rules: Owen's read of
a front office (trade rumors, a star coming back) is information the standings don't have.
``posture`` there may be contender / buyer, middle or seller.

Only the current season uses this. Last deadline's evidence and the h7c backtest keep the
win % labels they were built with.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.cap_config import CapYear
from src.cap_rules import OVER_FIRST_APRON, OVER_SECOND_APRON, OVER_TAX, cap_position

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MANUAL_FILE = PROJECT_ROOT / "data" / "manual" / "team_posture.csv"

RULES = {
    "playin_seed": 10,          # the play-in line: the 10th seed in the conference
    "contender_clear": 5.0,     # games clear of the line
    "contender_diff": 5.0,      # point differential a game
    "seller_behind": 2.0,       # games behind the line
    "seller_diff": -5.0,
}
TAX_PAYING = {OVER_TAX, OVER_FIRST_APRON, OVER_SECOND_APRON}
ALIASES = {"contender": "buyer", "buyer": "buyer", "middle": "middle", "seller": "seller"}
DISPLAY = {"buyer": "contender", "middle": "middle", "seller": "seller"}


def games_behind_line(standings: pd.DataFrame, seed: int = RULES["playin_seed"]) -> pd.Series:
    """team_slug -> games behind the ``seed``-th team in its conference (negative = ahead)."""
    out = {}
    for _, g in standings.groupby("conference"):
        g = g.sort_values(["win_pct", "wins"], ascending=False, kind="mergesort")
        if len(g) < seed:
            continue
        line = g.iloc[seed - 1]
        for _, r in g.iterrows():
            out[r["team_slug"]] = ((line["wins"] - r["wins"]) + (r["losses"] - line["losses"])) / 2
    return pd.Series(out, dtype=float)


def auto_posture(behind: float, diff: float, cap_pos: str,
                 rules: dict = RULES) -> tuple[str, str]:
    """(posture, reason) from games behind the play-in line, differential and cap position."""
    if pd.isna(behind):
        return "middle", "no standings"
    d = 0.0 if pd.isna(diff) else float(diff)
    where = (f"{-behind:g} games clear of the play-in line" if behind < 0
             else "on the play-in line" if behind == 0
             else f"{behind:g} games behind the play-in line")
    if -behind >= rules["contender_clear"] or d >= rules["contender_diff"]:
        return "buyer", f"{where}, {d:+.1f} a game"
    if behind >= rules["seller_behind"] and d <= rules["seller_diff"]:
        if cap_pos in TAX_PAYING:
            return "middle", f"{where}, {d:+.1f} a game, but paying the tax"
        return "seller", f"{where}, {d:+.1f} a game"
    return "middle", f"{where}, {d:+.1f} a game"


def read_manual(path: Path = MANUAL_FILE) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=["team_slug", "posture", "note"])
    m = pd.read_csv(path, dtype=str).fillna("")
    bad = set(m["posture"].str.strip().str.lower()) - set(ALIASES)
    if bad:
        raise ValueError(f"{path.name}: unknown posture(s) {sorted(bad)}; use contender, "
                         "middle or seller")
    return m


def league_postures(standings: pd.DataFrame, team_cap: pd.DataFrame, cy: CapYear,
                    manual: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per team: posture (buyer / middle / seller), reason, source (auto / manual),
    games behind the play-in line, differential, cap position."""
    behind = games_behind_line(standings)
    st = standings.set_index("team_slug")
    tc = team_cap.set_index("team_slug")
    man = {} if manual is None or not len(manual) else {
        r["team_slug"]: (ALIASES[r["posture"].strip().lower()], r.get("note", ""))
        for _, r in manual.iterrows()}
    rows = []
    for slug in sorted(set(st.index) | set(tc.index)):
        cap_pos = (cap_position(int(tc.at[slug, "cap_allocations"]),
                                int(tc.at[slug, "tax_salaries"]),
                                int(tc.at[slug, "apron_salaries"]), cy)
                   if slug in tc.index else "")
        diff = st["diff"].get(slug) if "diff" in st else float("nan")
        posture, reason = auto_posture(behind.get(slug, float("nan")), diff, cap_pos)
        source = "auto"
        if slug in man:
            posture, note = man[slug]
            reason, source = (note or "set by hand"), "manual"
        rows.append({"team_slug": slug, "posture": posture, "posture_reason": reason,
                     "posture_source": source,
                     "behind_playin": behind.get(slug, float("nan")), "diff": diff,
                     "cap_position": cap_pos})
    return pd.DataFrame(rows)


def posture_map(postures: pd.DataFrame) -> dict[str, str]:
    return dict(zip(postures["team_slug"], postures["posture"]))
