"""What a trade package does to both teams' rotations and role coverage (h7e, h7i).

The package builder (``src.availability.okc_route``) used to check only salary, keep tiers
and minutes, so it could send out the player the new one was meant to back up, or open a
new thin spot while filling another (Owen, 2026-12-07: "the Rockets needed a big and then
would send out Steven Adams").

For each legal package this module answers: **which families drop a tier** if these
players leave and the target arrives? Right-now horizon only.

Since h7i the minutes come from ``src.rotation`` (Owen, 2026-12-08: "the minutes would be
different"): the team's baseline at 240 minutes, then the players leaving drop out, the
arrivals get their likely minutes and the rest of the rotation gives or takes minutes,
position group first. Before h7i nobody else's minutes moved (a shortcut).

* **Coverage** = each player's projected minutes x his family credit (``coverage.credit``).
* **Before / after** both use ``src.rotation``, the same baseline as the Team page's thin
  spots since h7k, so the "before" on a card is the team as the Team page shows it.
* **Tier** before and after against the league's current cuts (``coverage.tier_cuts``),
  frozen: other teams aren't re-ranked. A family that goes ok -> moderate, moderate ->
  need or ok -> need is **hurt**.

The package order puts fewer hurt families right after fewer prefer-to-keep players; a
package that hurts is never dropped (salary matching sometimes forces one), it's flagged.
Estimated minutes, not a coaching prediction. The need score and target ranking don't use
any of this, so the h7c backtest still describes the ranking.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src import coverage as cv
from src import rotation as rot

LOSES_MIN_MPG = 5.0          # a family shows in "Loses: ..." from this many minutes a night
MINUTES_SHOWN = 1.0          # a player shows in the minutes list when he moves this much
STANDOUT = {                 # role scores worth naming when a player leaves, never needs
    "off_rebounding": (90.0, "offensive rebounding"),
}
FAMILY_ORDER = list(cv.FAMILIES)
NF = len(FAMILY_ORDER)
SHORT_LABEL = {"creation": "creation", "shooting": "shooting", "finishing": "finishing",
               "point_of_attack": "point-of-attack D", "perimeter_d": "perimeter D",
               "rim_protection": "rim protection", "size": "size"}


@dataclass(frozen=True)
class CoverageView:
    """One team's rotation, what each player covers, and the league cuts."""
    names: tuple                         # players on the roster
    credit: np.ndarray                   # (players, families) 0-1 credit
    base: np.ndarray                     # baseline minutes (src.rotation.baseline)
    raw: np.ndarray                      # his own expected minutes (before the 240 fit)
    groups: np.ndarray                   # guard / wing / big ("" if unknown)
    cuts: tuple                          # (need, moderate, adequate) per family
    notes: dict = field(default_factory=dict)       # name -> standout text
    scores: pd.DataFrame | None = None              # family scores (coverage.family_scores)
    group_of: dict = field(default_factory=dict)    # player_id -> position group

    @property
    def index(self) -> dict:
        return {n: i for i, n in enumerate(self.names)}

    @property
    def before(self) -> np.ndarray:
        return self.credit.T @ self.base if len(self.names) else np.zeros(NF)

    def tiers(self, values: np.ndarray) -> list[str]:
        return [cv.tier_for(float(v), c) for v, c in zip(values, self.cuts)]

    def tier_index(self, values: np.ndarray) -> np.ndarray:
        """0 ok, 1 moderate, 2 need per family: ``tiers`` as numbers, vectorised."""
        c = np.asarray(self.cuts, dtype=float)
        need = (values <= c[..., 0]) & (values < c[..., 2])
        return np.where(need, 2, np.where(values <= c[..., 1], 1, 0))


# an arriving player: (name, credit per family, likely minutes, position group)
Arrival = tuple


def _availability(status) -> float:
    return cv.AVAILABILITY.get(str(status), 1.0)


def credit_row(scores_row) -> np.ndarray:
    if scores_row is None:
        return np.zeros(NF)
    return np.nan_to_num(np.array([cv.credit(scores_row.get(f)) for f in FAMILY_ORDER],
                                  dtype=float))


def player_vector(scores_row, minutes: float) -> np.ndarray:
    """Minutes a night of coverage per family for one player at ``minutes``."""
    return credit_row(scores_row) * float(minutes)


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


def make_view(names, credit, raw, groups, cuts, notes=None, scores=None,
              group_of=None) -> CoverageView:
    raw = np.clip(np.nan_to_num(np.asarray(raw, dtype=float)), 0, None)
    groups = np.asarray(groups, dtype=object)
    credit = np.asarray(credit, dtype=float).reshape(len(names), NF)
    return CoverageView(tuple(names), credit, rot.baseline(raw, groups), raw, groups, cuts,
                        notes or {}, scores, group_of or {})


def build_view(slug: str, coverage: pd.DataFrame, table: pd.DataFrame,
               role_scores: pd.DataFrame, horizon: str = "now") -> CoverageView | None:
    """``coverage``: the league coverage file (for the cuts); ``table``: this team's player
    table from the needs step (player_name, nba_player_id, expected_mpg, status);
    ``role_scores``: the role scores file. None when the team has no coverage rows."""
    mine = coverage[(coverage["team_slug"] == slug) & (coverage["horizon"] == horizon)]
    if not len(mine) or role_scores is None or not len(role_scores):
        return None
    cuts_all = cv.tier_cuts(coverage, horizon)
    cuts = tuple(cuts_all[f] for f in FAMILY_ORDER)
    fs = cv.family_scores(role_scores)
    rs = role_scores.drop_duplicates("player_id").set_index("player_id")
    group_of = rs["pos_group"].dropna().to_dict() if "pos_group" in rs else {}
    names, credit, raw, groups, notes = [], [], [], [], {}
    mins_col = "expected_mpg" if "expected_mpg" in table else "mpg_now"
    for _, p in table.iterrows():
        pid = pd.to_numeric(p.get("nba_player_id"), errors="coerce")
        has = pd.notna(pid) and int(pid) in fs.index
        names.append(p["player_name"])
        credit.append(credit_row(fs.loc[int(pid)] if has else None))
        m = p.get(mins_col)
        raw.append((0.0 if pd.isna(m) else float(m)) * _availability(p.get("status")))
        groups.append(group_of.get(int(pid), "") if pd.notna(pid) else "")
        notes[p["player_name"]] = standout(rs.loc[int(pid)] if pd.notna(pid)
                                           and int(pid) in rs.index else None)
    return make_view(names, credit, raw, groups, cuts, notes, fs, group_of)


def target_arrival(view: CoverageView, r: pd.Series,
                   home: CoverageView | None = None) -> Arrival:
    """The target as an arrival: his credit, starting minutes and position group. h7k: he
    starts at his minutes in his own team's baseline (``home``), the same number the rest
    of the app uses for him; without it, his likely minutes (``src.targets.player_minutes``,
    12-30). He can pick up more in the reshuffle (``src.rotation``)."""
    from src.targets import player_minutes
    pid = pd.to_numeric(r.get("nba_player_id"), errors="coerce")
    row = (view.scores.loc[int(pid)] if view.scores is not None and pd.notna(pid)
           and int(pid) in view.scores.index else None)
    group = view.group_of.get(int(pid), "") if pd.notna(pid) else ""
    name = r.get("player_name", "new player")
    if home is not None and name in home.index:
        start = float(home.base[home.index[name]])
    else:
        start = player_minutes(r.get("mpg_now"), r.get("mpg_last"))
    return (name, credit_row(row), start, group)


# kept for older callers and tests: the target's coverage at his likely minutes
def target_gain(view: CoverageView, r: pd.Series) -> np.ndarray:
    _, c, m, _ = target_arrival(view, r)
    return c * m


def scenario(view: CoverageView, leaving, arrivals: list) -> tuple:
    """(minutes of the team's players after, minutes of each arrival, coverage after)."""
    idx = view.index
    out = [idx[n] for n in leaving if n in idx]
    inc = [(m, g) for _, _, m, g in arrivals]
    m, m_in = rot.after_trade(view.base, rot.caps(view.raw), view.groups, out, inc)
    cov = view.credit.T @ m if len(m) else np.zeros(NF)
    for (_, c, _, _), x in zip(arrivals, m_in):
        cov = cov + c * x
    return m, m_in, cov


def after(view: CoverageView, names, arrivals) -> np.ndarray:
    return scenario(view, names, _as_list(arrivals))[2]


def _as_list(arrivals) -> list:
    if arrivals is None:
        return []
    if isinstance(arrivals, tuple) and len(arrivals) == 4 and isinstance(arrivals[0], str):
        return [arrivals]
    return list(arrivals)


def hurt(view: CoverageView, names, arrivals) -> list[str]:
    """Families that drop a tier with this package (FAMILY_ORDER keys)."""
    if not names:
        return []
    worse = view.tier_index(after(view, names, arrivals)) > view.tier_index(view.before)
    return [f for f, w in zip(FAMILY_ORDER, worse) if w]


def hurt_counts(view: CoverageView, packages: list, arrivals) -> list[list[str]]:
    """``hurt`` for many packages (the package builder checks a few hundred per target)."""
    t0 = view.tier_index(view.before)
    arr = _as_list(arrivals)
    out = []
    for names in packages:
        if not names:
            out.append([])
            continue
        worse = view.tier_index(scenario(view, names, arr)[2]) > t0
        out.append([f for f, w in zip(FAMILY_ORDER, worse) if w])
    return out


def loses_text(view: CoverageView, names, waived=()) -> str:
    """'Steven Adams (finishing, size; offensive rebounding 100)'. Players who cover nothing
    and have no standout skill are left out; ``waived`` ones are marked (h7e2)."""
    idx = view.index
    parts = []
    for n in names:
        label = f"{n}, waived" if n in waived else n
        v = view.credit[idx[n]] * view.base[idx[n]] if n in idx else None
        fams = ([] if v is None else
                [SHORT_LABEL[f] for f, x in
                 sorted(zip(FAMILY_ORDER, v), key=lambda t: -t[1]) if x >= LOSES_MIN_MPG])
        note = view.notes.get(n, "")
        if fams or note:
            parts.append(f"{label} ({', '.join(fams)}{'; ' if fams and note else ''}{note})")
    return "; ".join(parts)


def change_text(view: CoverageView, names, arrivals, min_change: float = 3.0) -> str:
    """Families whose coverage moves by ``min_change``+ minutes a night:
    'Rim protection 8 -> 24 mpg (need -> ok); Finishing 39 -> 30 mpg (moderate)'."""
    a = after(view, names, arrivals)
    b = view.before
    t0, t1 = view.tiers(b), view.tiers(a)
    out = []
    for f, b0, b1, x, y in zip(FAMILY_ORDER, b, a, t0, t1):
        if abs(b1 - b0) < min_change:
            continue
        tier = x if x == y else f"{x} -> {y}"
        out.append(f"{cv.FAMILY_LABEL[f]} {b0:.0f} -> {b1:.0f} mpg ({tier})")
    return "; ".join(out)


def minutes_text(view: CoverageView, names, arrivals) -> str:
    """'Isaiah Stewart 0 -> 19 (new); Steven Adams 13 -> 0 (leaves); Clint Capela 8 -> 4'
    for every player whose minutes move ``MINUTES_SHOWN``+."""
    arr = _as_list(arrivals)
    m, m_in, _ = scenario(view, names, arr)
    leaving = set(names)
    rows = [(a[0], 0.0, x, "new" + (f"; expanded role, up from {a[2]:.0f}"
                                     if x - a[2] >= rot.EXPANDED_ROLE else ""))
            for a, x in zip(arr, m_in) if x >= MINUTES_SHOWN]
    for n, b0, b1 in zip(view.names, view.base, m):
        if abs(b1 - b0) >= MINUTES_SHOWN:
            rows.append((n, b0, b1, "leaves" if n in leaving else ""))
    rows.sort(key=lambda r: (-round(abs(r[2] - r[1]), 3), r[0]))   # same order anywhere
    return "; ".join(f"{n} {b0:.0f} -> {b1:.0f}" + (f" ({tag})" if tag else "")
                     for n, b0, b1, tag in rows)


def departures(view: CoverageView, names) -> list:
    """A team's outgoing players as arrivals on the other team, starting at their minutes
    in this team's baseline (h7k)."""
    idx = view.index
    return [(n, view.credit[idx[n]], float(view.base[idx[n]]), view.groups[idx[n]])
            for n in names if n in idx]
