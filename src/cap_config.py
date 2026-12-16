"""League salary-cap figures used by ``src/cap_rules.py``.

Numbers only, one entry per season, each with its source. No team or player data here.
Verified 2026-12-05; see the project doc ``claude/cap-rules-2026-27.md``.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date


@dataclass(frozen=True)
class CapYear:
    season: str
    salary_cap: int
    tax_line: int
    first_apron: int
    second_apron: int
    minimum_team_salary: int
    # Salary matching for a team that finishes a trade below the first apron
    # ("expanded traded player exception"): the middle band adds this amount.
    expanded_tpe_amount: int
    tpe_allowance: int                    # the flat $250,000 (not indexed)
    # Luxury tax
    tax_bracket_width: int
    tax_rates_standard: tuple[float, ...]  # first brackets; then +tax_rate_step each
    tax_rates_repeater: tuple[float, ...]
    tax_rate_step: float
    # A trade exception created before this date hard-caps the team at the first apron.
    offseason_start: date
    max_standard_roster: int
    sources: tuple[str, ...]
    # h7z4: the season's trade deadline (the no-aggregation rule's Dec 16 proviso is tied
    # to it: CBA Art. VII, Sec. 6(j)(4)(i))
    trade_deadline: date | None = None


CAP_YEARS: dict[str, CapYear] = {
    "2026-27": CapYear(
        season="2026-27",
        salary_cap=164_961_000,
        tax_line=200_428_000,
        first_apron=209_015_000,
        second_apron=221_686_000,
        minimum_team_salary=148_465_000,
        expanded_tpe_amount=9_096_000,
        tpe_allowance=250_000,
        tax_bracket_width=6_064_000,
        tax_rates_standard=(1.00, 1.25, 3.50, 4.75),
        tax_rates_repeater=(3.00, 3.25, 5.50, 6.75),
        tax_rate_step=0.50,
        # ASSUMPTION: "the start of the 2026 offseason" = start of the 2026-27 league
        # year (July 1, 2026). Exceptions dated before this are treated as old.
        offseason_start=date(2026, 7, 1),
        max_standard_roster=15,
        sources=(
            "https://www.nba.com/news/nba-salary-cap-2026-27-season",
            "https://www.hoopsrumors.com/2026/06/salary-cap-tax-line-set-for-2026-27-nba-season.html",
            "https://www.hoopsrumors.com/2026/08/hoops-rumors-glossary-luxury-tax-penalties-5.html",
            "https://www.salaryswish.com/luxury-tax",
        ),
        trade_deadline=date(2027, 2, 11),
    ),
}


def cap_year(season: str) -> CapYear:
    try:
        return CAP_YEARS[season]
    except KeyError:
        raise KeyError(f"No cap figures for {season}; add them to CAP_YEARS.") from None
