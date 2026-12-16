"""Budget rules: luxury tax, apron position and trade legality for ONE team's side of a
trade. Pure functions, no data loading, no network.

Scope (deliberately small, see ``claude/redesign-budget-need-fit.md``):

* luxury tax by bracket (standard or repeater rates);
* where a team sits: under cap / over cap / over tax / over first apron / over second apron;
* incoming salary allowed by salary matching (expanded bands below the first apron,
  100% above it);
* absorbing players into a trade exception (TPE), including the rule that an exception
  created before the current offseason hard-caps the team at the first apron;
* hard caps triggered by the trade (first apron: expanded matching, old TPE;
  second apron: aggregating salaries, sending cash);
* roster spots needed (reported, not a legality failure: teams waive players).

Not modelled: Bird rights, cap holds, trade kickers, sign-and-trades, base-year
compensation, poison pills, the cap-room cushion, partial TPE use alongside matching,
and hard caps triggered by earlier moves unless passed in as ``hard_cap``.
Each team in a trade is checked on its own; call once per team.
"""
from __future__ import annotations

import calendar
from dataclasses import dataclass, field
from datetime import date, timedelta

from src.cap_config import CapYear

UNDER_CAP = "under_cap"
OVER_CAP = "over_cap"
OVER_TAX = "over_tax"
OVER_FIRST_APRON = "over_first_apron"
OVER_SECOND_APRON = "over_second_apron"


@dataclass(frozen=True)
class TeamCap:
    """A team's current salary totals (as the cap source reports them)."""
    team: str
    cap_salary: int        # total cap allocations (includes cap holds, dead cap)
    tax_salary: int
    apron_salary: int
    standard_roster: int
    repeater: bool = False
    hard_cap: int | None = None   # already hard-capped by an earlier move, if known


@dataclass(frozen=True)
class TradeException:
    amount: int
    created: date
    label: str = ""


@dataclass
class TradeCheck:
    legal: bool
    method: str                       # cap_room / trade_exception / salary_matching / none
    incoming: int
    outgoing: int
    max_incoming: int | None
    position_before: str
    position_after: str
    hard_caps: dict[str, int] = field(default_factory=dict)   # trigger -> level
    reasons: list[str] = field(default_factory=list)
    roster_spots_needed: int = 0
    tax_before: float = 0.0
    tax_after: float = 0.0

    @property
    def tax_change(self) -> float:
        return self.tax_after - self.tax_before


def _rate(rates: tuple[float, ...], step: float, i: int) -> float:
    return rates[i] if i < len(rates) else rates[-1] + step * (i - len(rates) + 1)


def luxury_tax(tax_salary: float, cy: CapYear, repeater: bool = False) -> float:
    """Tax owed on salary above the tax line, bracket by bracket."""
    over = max(0.0, float(tax_salary) - cy.tax_line)
    rates = cy.tax_rates_repeater if repeater else cy.tax_rates_standard
    total, i = 0.0, 0
    while over > 0:
        slice_ = min(over, cy.tax_bracket_width)
        total += slice_ * _rate(rates, cy.tax_rate_step, i)
        over -= slice_
        i += 1
    return total


def cap_position(cap_salary: int, tax_salary: int, apron_salary: int, cy: CapYear) -> str:
    if apron_salary > cy.second_apron:
        return OVER_SECOND_APRON
    if apron_salary > cy.first_apron:
        return OVER_FIRST_APRON
    if tax_salary > cy.tax_line:
        return OVER_TAX
    if cap_salary > cy.salary_cap:
        return OVER_CAP
    return UNDER_CAP


def expanded_max_incoming(outgoing: int, cy: CapYear) -> int:
    """Most salary a team finishing below the first apron may take back."""
    a = min(2 * outgoing + cy.tpe_allowance, outgoing + cy.expanded_tpe_amount)
    b = int(1.25 * outgoing) + cy.tpe_allowance
    return max(a, b)


def check_trade(team: TeamCap, outgoing: list[int], incoming: list[int], cy: CapYear,
                tpe: TradeException | None = None, cash_sent: int = 0) -> TradeCheck:
    """Is this side of a trade legal for ``team``? Salaries are current-season cap hits."""
    out_sum, in_sum = int(sum(outgoing)), int(sum(incoming))
    delta = in_sum - out_sum
    post_cap, post_tax, post_apron = (team.cap_salary + delta, team.tax_salary + delta,
                                      team.apron_salary + delta)
    res = TradeCheck(
        legal=False, method="none", incoming=in_sum, outgoing=out_sum, max_incoming=None,
        position_before=cap_position(team.cap_salary, team.tax_salary, team.apron_salary, cy),
        position_after=cap_position(post_cap, post_tax, post_apron, cy),
        tax_before=luxury_tax(team.tax_salary, cy, team.repeater),
        tax_after=luxury_tax(post_tax, cy, team.repeater),
    )
    res.roster_spots_needed = max(0, team.standard_roster + len(incoming) - len(outgoing)
                                  - cy.max_standard_roster)
    if res.roster_spots_needed:
        res.reasons.append(f"Roster is full: must waive or trade {res.roster_spots_needed} "
                           "more player(s).")
    if cash_sent > 0:
        res.hard_caps["sending cash"] = cy.second_apron
    if team.hard_cap is not None:
        res.hard_caps["existing hard cap"] = team.hard_cap

    if in_sum <= out_sum:
        res.legal, res.method, res.max_incoming = True, "salary_matching", out_sum
        if len(outgoing) > 1 and in_sum > 0:
            res.hard_caps["aggregating salaries"] = cy.second_apron
    elif post_cap <= cy.salary_cap:
        res.legal, res.method = True, "cap_room"
        res.max_incoming = cy.salary_cap - team.cap_salary + out_sum
    elif tpe is not None and out_sum == 0:
        res.method, res.max_incoming = "trade_exception", tpe.amount
        if in_sum <= tpe.amount:
            res.legal = True
            if tpe.created < cy.offseason_start:
                res.hard_caps["trade exception created before the offseason"] = cy.first_apron
        else:
            res.reasons.append(f"Incoming ${in_sum:,} is more than the trade exception "
                               f"(${tpe.amount:,}).")
    elif out_sum == 0:
        res.reasons.append("Over the cap with no salary going out and no trade exception: "
                           "can't take in salary.")
    else:
        res.method = "salary_matching"
        expanded = expanded_max_incoming(out_sum, cy)
        if in_sum <= expanded and post_apron <= cy.first_apron:
            res.legal, res.max_incoming = True, expanded
            res.hard_caps["expanded salary matching"] = cy.first_apron
        else:
            res.max_incoming = out_sum   # above the first apron after the trade: 100%
            res.reasons.append(
                f"Finishes above the first apron, so it may take back at most 100% of "
                f"outgoing salary (${out_sum:,}); incoming is ${in_sum:,}.")
        if len(outgoing) > 1:
            res.hard_caps["aggregating salaries"] = cy.second_apron

    for trigger, level in res.hard_caps.items():
        if post_apron > level:
            res.legal = False
            res.reasons.append(f"{trigger} hard-caps the team at ${level:,}, but it would "
                               f"finish at ${post_apron:,}.")
    return res


# --- h7z4: the two-month no-aggregation rule --------------------------------------------------
# CBA (2023), Article VII, Section 6(j)(4)(i): "No player whose Player Contract was acquired
# pursuant to an Exception in the two (2) month period preceding the trade may be among the
# Traded Players whose Contracts are being aggregated ... (for example, if a player were
# traded to a Team pursuant to an Exception on November 20, 2023, then the player's Contract
# could not be aggregated with any other Contract for purposes of a trade until January 20,
# 2024); provided, however, that if a Team acquires a Player Contract pursuant to an
# Exception on or before December 16 of a Salary Cap Year, then the foregoing restriction
# shall not apply in the event the player is subsequently traded on or after the day prior
# to the NBA trade deadline of such Salary Cap Year."
# A player absorbed into cap room was not acquired "pursuant to an Exception": no restriction.

ACQUIRED_VIA = ("matching", "exception", "cap_room")


def add_months(d: date, months: int) -> date:
    """Same day ``months`` later, clamped to the month's last day (Dec 31 + 2 -> Feb 28)."""
    m = d.month - 1 + months
    y, m = d.year + m // 12, m % 12 + 1
    return date(y, m, min(d.day, calendar.monthrange(y, m)[1]))


def dec16_of_cap_year(d: date) -> date:
    """December 16 of the Salary Cap Year containing ``d`` (cap years start July 1)."""
    return date(d.year if d.month >= 7 else d.year - 1, 12, 16)


def no_aggregate_until(acquired: date, via: str, deadline: date) -> date | None:
    """First day the player's salary may be aggregated in a trade, or None (no restriction).

    Two months after ``acquired`` (the CBA example: Nov 20 -> Jan 20). Acquired on or before
    Dec 16 of the cap year: also allowed from the day before ``deadline``, so the earlier of
    the two. ``via`` = 'cap_room' carries no restriction."""
    if via not in ACQUIRED_VIA:
        raise ValueError(f"via must be one of {ACQUIRED_VIA}, got {via!r}")
    if via == "cap_room":
        return None
    until = add_months(acquired, 2)
    if acquired <= dec16_of_cap_year(acquired):
        until = min(until, deadline - timedelta(days=1))
    return until


def aggregation_relied_on(team: TeamCap, outgoing: list[int], restricted: list[int],
                          incoming: list[int], cy: CapYear) -> bool:
    """Does this side of a trade need a restricted player's salary combined with others?

    The rule limits *aggregating* salaries, not sending several players (Hoops Rumors: the
    player can go in a multi-player deal, his salary just can't be relied on for matching).
    ``outgoing`` = every outgoing salary; ``restricted`` = the restricted ones among them.
    Not relied on when: only one player goes out; the team ends the trade under the cap
    (cap room, no exception); or the trade is legal for this team with the restricted
    salaries left out of the matching."""
    if len(outgoing) <= 1 or not restricted:
        return False
    if team.cap_salary + sum(incoming) - sum(outgoing) <= cy.salary_cap:
        return False
    rest = list(outgoing)
    for s in restricted:
        rest.remove(s)
    return not check_trade(team, rest, incoming, cy).legal
