"""Minutes a night for a rotation, before and after a trade (h7i, h7k). Rules, not a
model. **The one source of minutes for the whole app** since h7k (ChatGPT review,
2026-12-08: "use src.rotation as the single source of truth"): the thin spots
(``src.coverage``), the target rankings that read them, the package check, the cards and
the trade tab all start from ``baseline``. The h7c backtest alone keeps the trim it was
run with (``src.coverage.team_minutes_h7c``), so its published result stays as run.

**Baseline** (the team as it is, 240 minutes when it can be):

* Each player's expected minutes (``src.needs.expected_minutes`` x availability).
* More than 240: the top ``CORE_N`` keep theirs and everyone else is scaled down together
  (the old trim zeroed whoever was last: Clint Capela behind Steven Adams).
* Fewer than 240 (injuries): the rotation players pick up the rest, most minutes first.

**After a trade**, starting from the baseline:

1. Players leaving (traded or waived) drop to 0; their minutes go back in the pool.
2. Each arrival starts at his minutes in his old team's baseline (h7k: Kenrich Williams
   arrives at the 13 he plays in OKC's 240, not his 22 per game before OKC's fit).
3. Too many minutes: bench players (under ``BENCH_MPG``) give them up first, lowest
   minutes first, starting with the arrival's position group; anything left comes off the
   rest in proportion; arrivals give some up last.
4. Too few: the departed players' position group picks them up first, arrivals included,
   most minutes first.

**Limits** (``caps``): in a reshuffle nobody gains more than ``MAX_RISE`` over his own
minutes or goes past ``MAX_MPG``, but nobody is cut *to* the limit either: a starter
averaging 37 keeps 37 (h7k). Arrivals that gain ``EXPANDED_ROLE`` or more get a note
(a display convention, not a tested threshold). Positions are a preference, not a rule.
A trade that moves only players who don't play, or picks, changes nothing.
"""
from __future__ import annotations

import numpy as np

TEAM_MINUTES = 240.0
MAX_MPG = 34.0      # nobody is raised above this in a reshuffle (his own minutes stay)
EXPANDED_ROLE = 5.0  # an arrival gaining this much over his old role gets a note
MAX_RISE = 8.0      # nobody gains more than this over his own minutes in a reshuffle
CORE_N = 5          # in the baseline trim, these keep their minutes
BENCH_MPG = 20.0    # under this, a player gives minutes up whole before the starters do
EPS = 1e-9


def caps(raw: np.ndarray) -> np.ndarray:
    """Most minutes each player can have after a reshuffle: up to ``MAX_RISE`` more, not
    past ``MAX_MPG``, and never less than his own minutes (a 37-mpg starter keeps 37)."""
    raw = np.maximum(np.asarray(raw, dtype=float), 0)
    return np.maximum(raw, np.minimum(MAX_MPG, raw + MAX_RISE))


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


def equal_cut(bench: np.ndarray, excess: float) -> np.ndarray:
    """Every bench player gives up the same number of minutes (players who play less than
    that drop out), so the bench keeps its order and nobody in the rotation is zeroed
    at the margin. h7k check on the league files: scaling the bench in proportion cut
    6th men to ~11 mpg (Orlando's Kevin Porter Jr., 31 per game); the old trim zeroed
    Clint Capela behind Steven Adams. This sits between them (Porter 19, Capela 8)."""
    if excess >= bench.sum():
        return np.zeros_like(bench)
    lo, hi = 0.0, float(bench.max())
    for _ in range(60):                       # find x with sum(min(bench, x)) == excess
        x = (lo + hi) / 2
        if np.minimum(bench, x).sum() > excess:
            hi = x
        else:
            lo = x
    return np.maximum(bench - (lo + hi) / 2, 0.0)


def baseline(raw: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """The team as it is, at 240 minutes (see the module docstring)."""
    m = np.clip(np.nan_to_num(np.asarray(raw, dtype=float)), 0, 48.0)
    total = m.sum()
    if total > TEAM_MINUTES + EPS:
        order = np.argsort(-m, kind="mergesort")
        top, rest = order[:CORE_N], order[CORE_N:]
        if m[top].sum() >= TEAM_MINUTES:
            m[top] *= TEAM_MINUTES / m[top].sum()
            m[rest] = 0.0
        else:
            m[rest] = equal_cut(m[rest], total - TEAM_MINUTES)
    elif total < TEAM_MINUTES - EPS:
        fill(m, TEAM_MINUTES - total, caps(m), groups, set(), np.zeros(len(m), bool))
    return m


def after_trade(base: np.ndarray, cap: np.ndarray, groups: np.ndarray, leaving: list[int],
                incoming: list[tuple[float, str]]) -> tuple[np.ndarray, np.ndarray]:
    """(minutes of the players already on the team, minutes of each arrival). Arrivals
    start at their minutes (their old team's baseline) and may pick up minutes like
    anyone else, within ``caps``."""
    m = base.copy()
    gone = np.zeros(len(m), bool)
    gone[list(leaving)] = True
    freed_groups = {groups[i] for i in leaving if base[i] > EPS}
    m[gone] = 0.0
    start = np.array([max(float(x), 0.0) for x, _ in incoming], dtype=float)
    in_groups = {g for (x, g) in incoming if x > EPS}
    total = m.sum() + start.sum()
    target = min(TEAM_MINUTES, max(base.sum(), 0.0))     # never more than the team had
    m_in = start.copy()
    if total > target + EPS:
        left = take(m, total - target, groups, in_groups, gone)
        if left > EPS and m_in.sum() > 0:                 # the new players give some up
            m_in *= max(m_in.sum() - left, 0.0) / m_in.sum()
    elif total < target - EPS:
        n = len(m)
        allm = np.concatenate([m, m_in])
        allg = np.concatenate([groups, np.array([g for _, g in incoming], dtype=object)])
        allcap = np.concatenate([cap, caps(start)])
        blocked = np.concatenate([gone, np.zeros(len(m_in), bool)])
        fill(allm, target - total, allcap, allg, freed_groups, blocked)
        m, m_in = allm[:n], allm[n:]
    return m, m_in
