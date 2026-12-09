"""Role coverage and needs (src/coverage.py, h7b) on synthetic teams. Offline."""
import numpy as np
import pandas as pd
import pytest

from src import coverage as cv
from src.role_scores import ROLES


def rs_row(pid, pos="wing", **kw):
    base = {"player_id": pid, "pos_group": pos, "off_evidence": "Established",
            "def_evidence": "Established"}
    base.update({k: np.nan for k in ROLES})
    base.update(kw)
    return base


def table(rows):
    """rows: (pid, name, expected_mpg, status)"""
    return pd.DataFrame([{"nba_player_id": p, "player_name": n, "expected_mpg": m,
                          "status": s} for p, n, m, s in rows])


def test_credit_ramp():
    c = cv.credit(pd.Series([30, 45, 55, 65, 90, np.nan]))
    assert list(c[:5]) == [0, 0, 0.5, 1, 1] and np.isnan(c.iloc[5])


def test_h7c_trim_availability_and_bench_trim():
    """The trim the backtest was run with, kept exactly (h7k)."""
    t = table([(1, "A", 34, "available"), (2, "B", 30, "out_short"), (3, "C", 20, "out_long")])
    m = cv.team_minutes_h7c(t, "now")
    assert list(m) == [34, 22.5, 0]
    big = table([(i, str(i), 30, "available") for i in range(9)])       # 270 minutes
    m = cv.team_minutes_h7c(big, "full_health")
    assert m.sum() == pytest.approx(240) and m.iloc[-1] == 0 and m.iloc[0] == 30


def test_team_minutes_is_the_rotation_baseline():
    """h7k: one baseline for the whole app (src.rotation)."""
    big = table([(i, str(i), 30, "available") for i in range(9)])       # 270 minutes
    m = cv.team_minutes(big, "full_health")
    assert m.sum() == pytest.approx(240)
    assert list(m.iloc[:5]) == [30] * 5 and (m.iloc[5:] > 0).all()     # bench scaled
    short = table([(i, str(i), 30, "available") for i in range(7)] +  # 210, one out
                  [(9, "Hurt", 30, "out_long")])
    m = cv.team_minutes(short, "now")
    assert m.sum() == pytest.approx(238) and m.iloc[-1] == 0          # 34 cap each


def test_family_score_is_best_role_so_minutes_count_once():
    fs = cv.family_scores(pd.DataFrame([rs_row(1, spot_up=80.0, movement=75.0)]))
    assert fs.loc[1, "shooting"] == 80.0
    t = table([(1, "A", 30, "available")])
    cov = cv.team_coverage(t, fs, "now", cv.team_minutes_h7c).set_index("family")
    assert cov.loc["shooting", "coverage"] == 30.0           # not 60
    assert "Spot-up 30 · Movement 30" in cov.loc["shooting", "breakdown"]


def test_size_counts_bigs_and_positionless_roles_are_zero_not_missing():
    fs = cv.family_scores(pd.DataFrame([rs_row(1, "big", rim_protection=70.0),
                                        rs_row(2, "guard", point_of_attack=70.0)]))
    t = table([(1, "Big", 20, "available"), (2, "Guard", 30, "available")])
    cov = cv.team_coverage(t, fs, "now", cv.team_minutes_h7c).set_index("family")
    assert cov.loc["size", "coverage"] == 20.0
    assert cov.loc["rim_protection", "coverage"] == 20.0
    assert cov.loc["rim_protection", "thin_share"] == 0      # the guard isn't "missing"


def test_unknown_players_and_insufficient_samples_are_thin():
    fs = cv.family_scores(pd.DataFrame([rs_row(1, "guard", point_of_attack=70.0,
                                               def_evidence="Insufficient")]))
    t = table([(1, "A", 30, "available"), (99, "Unknown", 10, "available")])
    cov = cv.team_coverage(t, fs, "now").set_index("family")
    assert cov.loc["point_of_attack", "thin_share"] == 1.0


def _league(values, adequate=1.0, thin=None):
    """One family across teams with the given coverage values."""
    thin = thin or [0.0] * len(values)
    return pd.DataFrame({"team_slug": [f"t{i}" for i in range(len(values))],
                         "horizon": "now", "family": "rim_protection",
                         "coverage": values, "adequate_mpg": adequate * 48 * 0.5,
                         "thin_share": thin})


def test_need_requires_bottom_quarter_and_below_adequacy():
    vals = [0, 2, 4, 30, 40, 50, 60, 70, 80, 90, 100, 110]
    g = cv.assign_tiers(_league(vals)).set_index("team_slug")
    assert list(g.loc[["t0", "t1", "t2"], "tier"]) == ["need"] * 3
    assert g.loc["t0", "gap_mpg"] == 24 and g.loc["t0", "league_rank"] == 12
    assert g.loc["t11", "tier"] == "ok"
    # bottom quarter but adequate: not a need
    g = cv.assign_tiers(_league([v + 30 for v in vals])).set_index("team_slug")
    assert "need" not in set(g["tier"]) and g.loc["t0", "tier"] == "moderate"


def test_ties_land_in_the_same_tier():
    vals = [5, 5, 5, 5, 5, 5, 30, 40, 50, 60, 70, 80]          # half the league tied
    g = cv.assign_tiers(_league(vals))
    assert g.loc[g["coverage"] == 5, "tier"].nunique() == 1


def test_thin_data_is_not_a_need():
    vals = [0, 2, 4, 30, 40, 50, 60, 70, 80, 90, 100, 110]
    g = cv.assign_tiers(_league(vals, thin=[0.9] + [0.0] * 11)).set_index("team_slug")
    assert g.loc["t0", "tier"] == "not enough data" and g.loc["t1", "tier"] == "need"


def test_needs_rows_short_term_and_columns():
    cov = pd.DataFrame([
        {"team_slug": "a", "horizon": "now", "family": "rim_protection",
         "label": "Rim protection", "tier": "need", "gap_mpg": 10.0, "coverage": 14.0,
         "adequate_mpg": 24.0, "league_rank": 30, "teams": 30, "avg_score": 50.0,
         "thin_share": 0.0, "contributors": "X 14 (60)", "breakdown": "",
         "specialist_note": ""},
        {"team_slug": "a", "horizon": "full_health", "family": "rim_protection",
         "label": "Rim protection", "tier": "ok", "gap_mpg": 0.0, "coverage": 40.0,
         "adequate_mpg": 24.0, "league_rank": 5, "teams": 30, "avg_score": 70.0,
         "thin_share": 0.0, "contributors": "Y 30 (90)", "breakdown": "",
         "specialist_note": ""}])
    n = cv.needs_rows(cov)
    assert len(n) == 1 and bool(n.loc[0, "short_term_only"])
    assert n.loc[0, "minutes"] == 10.0 and n.loc[0, "need"] == "Rim protection"
    assert n.loc[0, "reason"].startswith("30th of 30, 14 mpg covered (adequate: 24)")


def test_specialist_note_flags_a_thin_kind_inside_a_healthy_family():
    fs = cv.family_scores(pd.DataFrame([rs_row(1, spot_up=90.0), rs_row(2, spot_up=90.0),
                                        rs_row(3, spot_up=90.0)]))
    t = table([(1, "A", 34, "available"), (2, "B", 34, "available"),
               (3, "C", 34, "available")])
    cov = cv.team_coverage(t, fs, "now").set_index("family")
    assert cov.loc["shooting", "coverage"] == 102
    assert cov.loc["shooting", "specialist_note"] == "limited: Movement, Stretch big"
    assert cov.loc["creation", "specialist_note"] == "limited: Primary creation (80+)"


def test_families_and_labels_consistent():
    for fam, (_, side, cols, floor) in cv.FAMILIES.items():
        assert side in ("off", "def") and floor > 0
        assert set(cols) <= set(ROLES)
    assert set(cv.LABEL_FAMILY.values()) <= set(cv.FAMILIES)
    for fam, specs in cv.SPECIALISTS.items():
        assert fam in cv.FAMILIES and all(col in ROLES for _, col, _, _ in specs)


def test_functional_big_counts_for_size():
    fs = cv.family_scores(pd.DataFrame([rs_row(1, "wing", functional_big=True),
                                        rs_row(2, "wing", functional_big=False)]))
    assert fs.loc[1, "size"] == 100 and fs.loc[2, "size"] == 0


def test_situation_and_confidence():
    vals = [0, 2, 4, 30, 40, 50, 60, 70, 80, 90, 100, 110]
    g = cv.assign_tiers(_league(vals, thin=[0.0, 0.0, 0.9] + [0.0] * 9)).set_index("team_slug")
    assert g.loc["t0", "situation"] == "nobody" and g.loc["t1", "situation"] == "short"
    assert g.loc["t2", "situation"] == "thin" and g.loc["t11", "situation"] == ""
    assert set(g["confidence"]) == {""}                       # rim protection
    c = _league(vals).assign(family="perimeter_d")
    assert set(cv.assign_tiers(c)["confidence"]) == {"lower"}
    r = g.loc["t0"].to_dict() | {"contributors": "", "teams": 12}
    assert "no rotation player does this job" in cv.reason(r)


def test_lower_confidence_families_carry_a_reason():
    """h7e: finishing and creation join point-of-attack and perimeter D (h7d agreement
    check); a label only."""
    assert set(cv.LOWER_CONFIDENCE) == {"point_of_attack", "perimeter_d", "finishing",
                                        "creation"}
    assert all(isinstance(v, str) and v for v in cv.LOWER_CONFIDENCE.values())
