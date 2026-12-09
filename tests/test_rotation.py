"""h7i: minutes before and after a trade (src/rotation.py). Pure numbers, no network."""
import numpy as np

from src import rotation as rot


def g(*xs):
    return np.array(xs, dtype=object)


def test_baseline_keeps_the_top_five_and_cuts_the_bench_equally():
    raw = np.array([34, 33, 33, 32, 30, 24, 22, 20, 13.0])         # 241
    m = rot.baseline(raw, g(*["big"] * 9))
    assert round(m.sum(), 9) == 240
    assert list(m[:5]) == [34, 33, 33, 32, 30]
    assert np.allclose(raw[5:] - m[5:], 0.25)                     # 1 minute over, 4 share
    raw = np.array([36, 35, 34, 33, 32, 31, 30, 29, 18, 15, 15.0])  # Orlando-like, 308
    m = rot.baseline(raw, g(*["wing"] * 11))
    assert round(m.sum(), 6) == 240 and list(m[:5]) == [36, 35, 34, 33, 32]
    assert m[5] > m[6] > m[7] > 10                                # order kept, not zeroed
    assert np.allclose(raw[5:8] - m[5:8], raw[5] - m[5])          # same cut each


def test_baseline_fills_a_short_rotation_within_limits():
    raw = np.array([30, 30, 30, 30, 30, 20, 20, 10.0])             # 200: injuries
    m = rot.baseline(raw, g(*["wing"] * 8))
    assert round(m.sum(), 9) == 240
    assert (m <= np.minimum(34, raw + 8) + 1e-9).all()
    m = rot.baseline(np.array([20.0, 20.0]), g("big", "big"))      # can't reach 240
    assert list(m) == [28, 28]


def test_after_trade_fills_the_departed_position_first():
    base = np.array([34, 34, 30, 30, 30, 30, 20, 12.0])            # 220 (two hurt)
    groups = g("guard", "guard", "wing", "wing", "big", "big", "big", "wing")
    m, m_in = rot.after_trade(base, rot.caps(base), groups, [5], [])
    assert m_in.size == 0 and m[5] == 0
    assert m[4] == 34 and m[6] == 28                              # bigs pick up first
    assert m[0] == 34 and list(m[2:4]) == [34, 34] and m[7] == 20    # then the rest
    assert round(m.sum(), 9) == 218                # 2 short: everyone at his limit


def test_new_player_takes_bench_minutes_then_a_little_from_everyone():
    base = np.array([34.0] * 6 + [26.0, 10.0])                     # 240
    groups = g(*["wing"] * 8)
    m, m_in = rot.after_trade(base, rot.caps(base), groups, [], [(30.0, "wing")])
    assert m_in[0] == 30 and m[7] == 0                            # bench man first
    assert round(m.sum() + m_in.sum(), 9) == 240
    assert (m[:7] < base[:7]).all() and (base[:7] - m[:7] < 4).all()   # nobody benched


def test_zero_minute_moves_change_nothing():
    base = np.array([34, 34, 33, 33, 33, 34, 13, 13, 13, 0.0])
    groups = g("guard", "guard", "wing", "wing", "big", "wing", "big", "big", "wing", "wing")
    m, m_in = rot.after_trade(base, rot.caps(base), groups, [9], [(0.0, "big")])
    assert np.allclose(m, base) and m_in[0] == 0
