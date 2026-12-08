"""What a trade package costs the buyer in role coverage (h7e). Rules, not a model.

The package builder (``src.availability.okc_route``) used to check only salary, keep tiers
and minutes, so it could send out the player the new one was meant to back up, or open a
new thin spot while filling another (Owen, 2026-12-07: "the Rockets needed a big and then
would send out Steven Adams").

For each legal package this module answers: **which families drop a tier** if these
players leave and the target arrives? Right-now horizon only.

* **Before**: the buyer's coverage per family from the needs step (``coverage_<season>``).
* **Lost**: each outgoing player's minutes this season (what he actually plays, *not* his
  share after the 240-minute trim: a backup the trim leaves at 0, like Clint Capela behind
  Steven Adams, still costs his real minutes) x his availability now x his family credit.
* **Gained**: the target's likely minutes (``src.targets.player_minutes``, 12-30) x his
  credit.
* **After** = before - lost + gained, floored at 0. Nobody else's minutes move (a
  shortcut: re-running the rotation for every package would be ~1M rotations a run).
* **Tier** before and after against the league's current cuts (``coverage.tier_cuts``),
  other teams unchanged. A family that goes ok -> moderate, moderate -> need or
  ok -> need is **hurt**.

The package order puts fewer hurt families right after fewer prefer-to-keep players; a
package that hurts is never dropped (salary matching sometimes forces one), it's flagged.

The need score and target ranking don't use any of this, so the h7c backtest still
describes the ranking (the backtest never looked at packages).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src import coverage as cv

LOSES_MIN_MPG = 5.0          # a family shows in "Loses: ..." from this many minutes a night
STANDOUT = {                 # role scores worth naming when a player leaves, never needs
    "off_rebounding": (90.0, "offensive rebounding"),
}
FAMILY_ORDER = list(cv.FAMILIES)
SHORT_LABEL = {"creation": "creation", "shooting": "shooting", "finishing": "finishing",
               "point_of_attack": "point-of-attack D", "perimeter_d": "perimeter D",
               "rim_protection": "rim protection", "size": "size"}


@dataclass(frozen=True)
class CoverageView:
    """One buyer's coverage, the league cuts, and what each of his players covers."""
    before: np.ndarray                                  # coverage per family (FAMILY_ORDER)
    cuts: tuple                                         # (need, moderate, adequate) per family
    players: dict = field(default_factory=dict)         # name -> coverage per family (array)
    notes: dict = field(default_factory=dict)           # name -> standout text ("" if none)
    scores: pd.DataFrame | None = None                  # family scores (coverage.family_scores)

    def tiers(self, values: np.ndarray) -> list[str]:
        return [cv.tier_for(float(v), c) for v, c in zip(values, self.cuts)]

    def tier_index(self, values: np.ndarray) -> np.ndarray:
        """0 ok, 1 moderate, 2 need per family: ``tiers`` as numbers, vectorised (the
        package builder asks this for every legal package)."""
        c = np.asarray(self.cuts, dtype=float)
        need = (values <= c[..., 0]) & (values < c[..., 2])
        return np.where(need, 2, np.where(values <= c[..., 1], 1, 0))


def _availability(status) -> float:
    return cv.AVAILABILITY.get(str(status), 1.0)


def player_vector(scores_row, minutes: float) -> np.ndarray:
    """Minutes a night of coverage per family for one player at ``minutes``."""
    if scores_row is None:
        return np.zeros(len(FAMILY_ORDER))
    cr = [cv.credit(scores_row.get(f)) for f in FAMILY_ORDER]
    return np.nan_to_num(np.array(cr, dtype=float)) * float(minutes)


def standout(rs_row) -> str:
    """'offensive rebounding 100' for role scores in STANDOUT, else ''."""
    if rs_row is None:
        return ""
    out = []
    for col, (floor, text) in STANDOUT.items():
        v = rs_row.get(col)
        if pd.notna(v) and float(v) >= floor:
            out.append(f"{text} {int(v)}")
    return ", ".join(out)


def build_view(slug: str, coverage: pd.DataFrame, table: pd.DataFrame,
               role_scores: pd.DataFrame, horizon: str = "now") -> CoverageView | None:
    """``coverage``: the league coverage file; ``table``: this team's player table from the
    needs step (player_name, nba_player_id, mpg_now, status); ``role_scores``: the role
    scores file. None when the coverage file has no row for the team."""
    mine = coverage[(coverage["team_slug"] == slug) & (coverage["horizon"] == horizon)]
    if not len(mine) or role_scores is None or not len(role_scores):
        return None
    cov = mine.set_index("family")["coverage"]
    cuts_all = cv.tier_cuts(coverage, horizon)
    before = np.array([float(cov.get(f, 0.0)) for f in FAMILY_ORDER])
    cuts = tuple(cuts_all[f] for f in FAMILY_ORDER)
    fs = cv.family_scores(role_scores)
    rs = role_scores.drop_duplicates("player_id").set_index("player_id")
    players, notes = {}, {}
    for _, p in table.iterrows():
        pid = pd.to_numeric(p.get("nba_player_id"), errors="coerce")
        row = fs.loc[int(pid)] if pd.notna(pid) and int(pid) in fs.index else None
        mins = p.get("mpg_now")
        mins = 0.0 if pd.isna(mins) else float(mins)
        players[p["player_name"]] = player_vector(row, mins * _availability(p.get("status")))
        notes[p["player_name"]] = standout(rs.loc[int(pid)] if pd.notna(pid)
                                           and int(pid) in rs.index else None)
    return CoverageView(before, cuts, players, notes, fs)


def target_gain(view: CoverageView, r: pd.Series) -> np.ndarray:
    """Coverage the target brings at his likely minutes for the buyer."""
    from src.targets import player_minutes
    pid = pd.to_numeric(r.get("nba_player_id"), errors="coerce")
    row = (view.scores.loc[int(pid)] if view.scores is not None and pd.notna(pid)
           and int(pid) in view.scores.index else None)
    return player_vector(row, player_minutes(r.get("mpg_now"), r.get("mpg_last")))


def after(view: CoverageView, names, gain: np.ndarray) -> np.ndarray:
    lost = sum((view.players.get(n, 0.0) for n in names), np.zeros(len(FAMILY_ORDER)))
    return np.clip(view.before - lost + gain, 0, None)


def hurt_counts(view: CoverageView, packages: list, gain: np.ndarray) -> list[list[str]]:
    """``hurt`` for many packages at once (one numpy pass; the package builder checks a
    few hundred legal packages per target)."""
    if not packages:
        return []
    zero = np.zeros(len(FAMILY_ORDER))
    lost = np.array([sum((view.players.get(n, zero) for n in names), zero)
                     for names in packages])
    t0 = view.tier_index(view.before)
    t1 = view.tier_index(np.clip(view.before - lost + gain, 0, None))
    worse = t1 > t0
    return [[f for f, w in zip(FAMILY_ORDER, row) if w] if names else []
            for names, row in zip(packages, worse)]


def hurt(view: CoverageView, names, gain: np.ndarray) -> list[str]:
    """Families that drop a tier with this package (FAMILY_ORDER keys)."""
    if not names:
        return []
    worse = view.tier_index(after(view, names, gain)) > view.tier_index(view.before)
    return [f for f, w in zip(FAMILY_ORDER, worse) if w]


def loses_text(view: CoverageView, names, waived=()) -> str:
    """'Steven Adams (finishing, size; offensive rebounding 100)'. Players who cover nothing
    and have no standout skill are left out; ``waived`` ones are marked (h7e2)."""
    parts = []
    for n in names:
        label = f"{n}, waived" if n in waived else n
        v = view.players.get(n)
        fams = ([] if v is None else
                [SHORT_LABEL[f] for f, x in
                 sorted(zip(FAMILY_ORDER, v), key=lambda t: -t[1]) if x >= LOSES_MIN_MPG])
        note = view.notes.get(n, "")
        if fams or note:
            parts.append(f"{label} ({', '.join(fams)}{'; ' if fams and note else ''}{note})")
    return "; ".join(parts)


def change_text(view: CoverageView, names, gain: np.ndarray, min_change: float = 3.0) -> str:
    """Families whose coverage moves by ``min_change``+ minutes a night:
    'Rim protection 0 -> 19 mpg (need -> moderate); Finishing 39 -> 26 mpg (moderate)'."""
    a = after(view, names, gain)
    t0, t1 = view.tiers(view.before), view.tiers(a)
    out = []
    for f, b0, b1, x, y in zip(FAMILY_ORDER, view.before, a, t0, t1):
        if abs(b1 - b0) < min_change:
            continue
        tier = x if x == y else f"{x} -> {y}"
        out.append(f"{cv.FAMILY_LABEL[f]} {b0:.0f} -> {b1:.0f} mpg ({tier})")
    return "; ".join(out)
