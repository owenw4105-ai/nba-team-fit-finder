"""Budget rules (src/cap_rules.py). Pure arithmetic, no data files."""
from datetime import date

import pytest

from src.cap_config import cap_year
from src.cap_rules import (OVER_CAP, OVER_FIRST_APRON, OVER_SECOND_APRON, OVER_TAX,
                           UNDER_CAP, TeamCap, TradeException, cap_position, check_trade,
                           expanded_max_incoming, luxury_tax)

CY = cap_year("2026-27")

# OKC as Spotrac showed it on 2026-12-06 (after the Clifford trade and Terry waiver).
OKC_TAX, OKC_APRON, OKC_CAP = 217_648_521, 218_148_521, 219_833_637
SPOTRAC_TAX_BILL = 31_467_824
CLIFFORD = 3_263_400
# Before the trade: same books minus Clifford, roster 15 (Terry still on it).
OKC_BEFORE = TeamCap("OKC", OKC_CAP - CLIFFORD, OKC_TAX - CLIFFORD, OKC_APRON - CLIFFORD,
                     standard_roster=15)
SUMMER_TPE = TradeException(5_000_000, date(2026, 7, 10), "hypothetical summer TPE")
OLD_TPE = TradeException(5_000_000, date(2026, 2, 5), "hypothetical pre-offseason TPE")


# --- luxury tax -------------------------------------------------------------------------

def test_tax_matches_spotrac_okc_bill_to_the_dollar():
    assert round(luxury_tax(OKC_TAX, CY)) == SPOTRAC_TAX_BILL


def test_tax_zero_at_or_below_line():
    assert luxury_tax(CY.tax_line, CY) == 0
    assert luxury_tax(CY.tax_line - 1, CY) == 0


def test_tax_bracket_edges_standard():
    w = CY.tax_bracket_width
    assert luxury_tax(CY.tax_line + w, CY) == pytest.approx(w * 1.00)
    assert luxury_tax(CY.tax_line + 2 * w, CY) == pytest.approx(w * (1.00 + 1.25))
    assert luxury_tax(CY.tax_line + 4 * w, CY) == pytest.approx(w * (1.00 + 1.25 + 3.50 + 4.75))
    # brackets after the fourth add $0.50 each: 5.25, 5.75
    assert luxury_tax(CY.tax_line + 6 * w, CY) == pytest.approx(w * (10.5 + 5.25 + 5.75))


def test_tax_repeater_rates():
    w = CY.tax_bracket_width
    assert luxury_tax(CY.tax_line + w, CY, repeater=True) == pytest.approx(w * 3.00)
    assert luxury_tax(CY.tax_line + 5 * w, CY, repeater=True) == pytest.approx(
        w * (3.00 + 3.25 + 5.50 + 6.75 + 7.25))


# --- position ---------------------------------------------------------------------------

@pytest.mark.parametrize("cap,tax,apron,want", [
    (150_000_000, 150_000_000, 150_000_000, UNDER_CAP),
    (170_000_000, 170_000_000, 170_000_000, OVER_CAP),
    (205_000_000, 205_000_000, 205_000_000, OVER_TAX),
    (OKC_CAP, OKC_TAX, OKC_APRON, OVER_FIRST_APRON),
    (230_000_000, 230_000_000, 230_000_000, OVER_SECOND_APRON),
])
def test_cap_position(cap, tax, apron, want):
    assert cap_position(cap, tax, apron, CY) == want


def test_exactly_at_first_apron_is_not_over_it():
    assert cap_position(CY.first_apron, CY.first_apron, CY.first_apron, CY) == OVER_TAX


# --- matching bands -----------------------------------------------------------------------

def test_expanded_band_small_salary():
    assert expanded_max_incoming(1_000_000, CY) == 2_250_000          # 200% + 250K


def test_expanded_band_switch_points():
    # 200% + 250K meets outgoing + 9.096M at outgoing = 8.846M
    assert expanded_max_incoming(8_846_000, CY) == 17_942_000
    assert expanded_max_incoming(20_000_000, CY) == 29_096_000         # outgoing + 9.096M
    # outgoing + 9.096M meets 125% + 250K at outgoing = 35.384M
    assert expanded_max_incoming(35_384_000, CY) == 44_480_000
    assert expanded_max_incoming(40_000_000, CY) == 50_250_000         # 125% + 250K


# --- the real case: Clifford into OKC -------------------------------------------------------

def test_okc_was_already_over_first_apron_before_clifford():
    assert cap_position(OKC_BEFORE.cap_salary, OKC_BEFORE.tax_salary,
                        OKC_BEFORE.apron_salary, CY) == OVER_FIRST_APRON


def test_clifford_into_summer_tpe_is_legal_and_needs_a_roster_spot():
    r = check_trade(OKC_BEFORE, outgoing=[], incoming=[CLIFFORD], cy=CY, tpe=SUMMER_TPE)
    assert r.legal, r.reasons
    assert r.method == "trade_exception"
    assert r.roster_spots_needed == 1                        # OKC waived Dalen Terry
    assert r.position_after == OVER_FIRST_APRON
    assert round(r.tax_after) == SPOTRAC_TAX_BILL
    assert r.tax_change == pytest.approx(11_421_900, abs=1)  # reported: about +$11.8M


def test_clifford_without_a_tpe_is_illegal():
    r = check_trade(OKC_BEFORE, outgoing=[], incoming=[CLIFFORD], cy=CY)
    assert not r.legal
    assert "no trade exception" in r.reasons[-1]


def test_clifford_with_a_pre_offseason_tpe_is_illegal_for_okc():
    r = check_trade(OKC_BEFORE, outgoing=[], incoming=[CLIFFORD], cy=CY, tpe=OLD_TPE)
    assert not r.legal
    assert "trade exception created before the offseason" in r.hard_caps


def test_tpe_too_small():
    r = check_trade(OKC_BEFORE, [], [6_000_000], CY, tpe=SUMMER_TPE)
    assert not r.legal and r.max_incoming == 5_000_000


# --- salary matching ---------------------------------------------------------------------

def test_over_first_apron_must_match_100_percent():
    ok = check_trade(OKC_BEFORE, [5_000_000], [5_000_000], CY)
    assert ok.legal
    bad = check_trade(OKC_BEFORE, [5_000_000], [5_000_001], CY)
    assert not bad.legal and bad.max_incoming == 5_000_000


def test_below_first_apron_gets_expanded_band_and_hard_cap():
    t = TeamCap("X", 185_000_000, 185_000_000, 185_000_000, standard_roster=14)
    r = check_trade(t, [4_000_000], [8_250_000], CY)
    assert r.legal and r.max_incoming == 8_250_000
    assert r.hard_caps == {"expanded salary matching": CY.first_apron}


def test_expanded_band_refused_if_it_would_cross_first_apron():
    t = TeamCap("X", 205_000_000, 205_000_000, 205_000_000, standard_roster=14)
    assert check_trade(t, [4_000_000], [8_000_000], CY).legal        # finishes 209.000M
    assert not check_trade(t, [4_000_000], [8_250_000], CY).legal    # finishes 209.250M


def test_aggregation_hard_caps_at_second_apron():
    t = TeamCap("X", 219_000_000, 219_000_000, 219_000_000, standard_roster=15)
    r = check_trade(t, [3_000_000, 3_000_000], [6_000_000], CY)
    assert r.legal and r.hard_caps["aggregating salaries"] == CY.second_apron
    t2 = TeamCap("X", 223_000_000, 223_000_000, 223_000_000, standard_roster=15)
    assert not check_trade(t2, [3_000_000, 3_000_000], [6_000_000], CY).legal


def test_sending_cash_hard_caps_at_second_apron():
    t = TeamCap("X", 223_000_000, 223_000_000, 223_000_000, standard_roster=15)
    assert check_trade(t, [5_000_000], [5_000_000], CY).legal
    assert not check_trade(t, [5_000_000], [5_000_000], CY, cash_sent=1_000_000).legal


def test_cap_room_absorbs():
    t = TeamCap("X", 150_000_000, 150_000_000, 150_000_000, standard_roster=13)
    r = check_trade(t, [], [10_000_000], CY)
    assert r.legal and r.method == "cap_room"
    assert not check_trade(t, [], [20_000_000], CY).legal


def test_sending_out_more_is_always_legal_for_matching():
    r = check_trade(OKC_BEFORE, [7_000_000], [2_000_000], CY)
    assert r.legal and r.tax_change < 0
