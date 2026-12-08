"""Minutes a night for a rotation, before and after a trade (h7i). Rules, not a model.

Used for trade scenarios only: package cards, the "If this trade happens" tab and the
package check. The thin spots on the Team page and the target rankings keep the needs
step's minutes (``src.coverage.team_minutes``) until the January freeze, so the h7c
backtest stays as it was run (ChatGPT review, 2026-12-08: "leave H7C untouched").

**Baseline** (the team as it is, always 240 minutes when it can be):

* Each player's expected minutes (``src.needs.expected_minutes`` x availability now),
  capped at ``MAX_MPG``.
* More than 240: the top ``CORE_N`` keep theirs and everyone else is scaled down
  together. (The needs step instead zeroes whoever is last; that left Clint Capela at 0
  behind Steven Adams. This is the queued January fix, used here first.)
* Fewer than 240 (injuries): the rotation players pick up the rest, most minutes first,
  each up to ``MAX_RISE`` above his own minutes and ``MAX_MPG``.

**After a trade**, starting from the baseline:

1. Players leaving (traded or waived) drop to 0; their minutes go back in the pool.
2. Each player arriving gets his likely minutes (capped at ``MAX_MPG``).
3. Too many minutes: bench players (under ``BENCH_MPG``) give them up first, lowest
   minutes first, starting with the new player's position group (a new big takes
   backup-big minutes); anything left comes off the rest in proportion to their minutes;
   the new player gives some up last.
4. Too few: the players who stay pick them up, starting with the departed players'
   position group, most minutes first, each within ``MAX_RISE`` and ``MAX_MPG``.

Positions (guard / wing / big) are a preference, not a rule. A trade that moves only
players who don't play, or picks, changes nothing.
"""
from __future__ import annotations

import numpy as np

TEAM_MINUTES = 240.0
MAX_MPG = 34.0      # nobody is projected above this
MAX_RISE = 8.0      # nobody gains more than this over his own minutes in a reshuffle
CORE_N = 5          # in the baseline trim, these keep their minutes
BENCH_MPG = 20.0    # under this, a player gives minutes up whole before the starters do
EPS = 1e-9


def caps(raw: np.ndarray) -> np.ndarray:
    """Most minutes each player can be given in a reshuffle."""
    return np.minimum(MAX_MPG, np.maximum(raw, 0) + MAX_RISE)


def _order(m: np.ndarray, groups: np.ndarray, prefer: set, ascending: bool,
           allowed: np.ndarray) -> list[int]:
    """Indices: preferred groups first, then the rest; inside each, by minutes."""
    idx = [i for i in range(len(m)) if allowed[i]]
    key = (lambda i: m[i]) if ascending else (lambda i: -m[i])
    first = sorted((i for i in idx if groups[i] in prefer), key=key)
    rest = sorted((i for i in idx if groups[i] not in prefer), key=key)
    return first + rest


def take(m: np.ndarray, amount: float, groups: np.ndarray, prefer: set,
         protect: np.ndarray) -> float:
    """Remove ``amount`` minutes. Bench players (under ``BENCH_MPG``) give theirs up first,
    lowest minutes first, preferred groups first; anything left comes off everyone else in
    proportion to their minutes (a 30-mpg arrival trims the starters a little each rather
    than benching one). Changes ``m`` in place; returns what couldn't be removed."""
    bench = (m > EPS) & ~protect & (m < BENCH_MPG)
    for i in _order(m, groups, prefer, ascending=True, allowed=bench):
        if amount <= EPS:
            break
        cut = min(m[i], amount)
        m[i] -= cut
        amount -= cut
    rest = (m > EPS) & ~protect
    if amount > EPS and m[rest].sum() > EPS:
        share = min(amount, m[rest].sum())
        m[rest] -= m[rest] * (share / m[rest].sum())
        amount -= share
    return max(amount, 0.0)


def fill(m: np.ndarray, amount: float, cap: np.ndarray, groups: np.ndarray, prefer: set,
         blocked: np.ndarray) -> float:
    """Add ``amount`` minutes to players already in the rotation, most minutes first
    (preferred groups first), each up to his cap. Changes ``m`` in place; returns what
    couldn't be placed."""
    allowed = (m > EPS) & ~blocked
    for i in _order(m, groups, prefer, ascending=False, allowed=allowed):
        if amount <= EPS:
            break
        add = min(max(cap[i] - m[i], 0.0), amount)
        m[i] += add
        amount -= add
    return max(amount, 0.0)


def baseline(raw: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """The team as it is, at 240 minutes (see the module docstring)."""
    m = np.clip(np.nan_to_num(raw.astype(float)), 0, MAX_MPG)
    total = m.sum()
    if total > TEAM_MINUTES + EPS:
        order = np.argsort(-m, kind="mergesort")
        top, rest = order[:CORE_N], order[CORE_N:]
        if m[top].sum() >= TEAM_MINUTES:
            m[top] *= TEAM_MINUTES / m[top].sum()
            m[rest] = 0.0
        elif m[rest].sum() > 0:
            m[rest] *= (TEAM_MINUTES - m[top].sum()) / m[rest].sum()
    elif total < TEAM_MINUTES - EPS:
        fill(m, TEAM_MINUTES - total, caps(m), groups, set(), np.zeros(len(m), bool))
    return m


def after_trade(base: np.ndarray, cap: np.ndarray, groups: np.ndarray, leaving: list[int],
                incoming: list[tuple[float, str]]) -> tuple[np.ndarray, np.ndarray]:
    """(minutes of the players already on the team, minutes of each arrival)."""
    m = base.copy()
    gone = np.zeros(len(m), bool)
    gone[list(leaving)] = True
    freed_groups = {groups[i] for i in leaving if base[i] > EPS}
    m[gone] = 0.0
    m_in = np.array([min(max(float(x), 0.0), MAX_MPG) for x, _ in incoming], dtype=float)
    in_groups = {g for (x, g) in incoming if x > EPS}
    total = m.sum() + m_in.sum()
    target = min(TEAM_MINUTES, max(base.sum(), 0.0))     # never more than the team had
    if total > target + EPS:
        left = take(m, total - target, groups, in_groups, gone)
        if left > EPS and m_in.sum() > 0:                 # the new players give some up
            m_in *= max(m_in.sum() - left, 0.0) / m_in.sum()
    elif total < target - EPS:
        fill(m, target - total, cap, groups, freed_groups, gone)
    return m, m_in
