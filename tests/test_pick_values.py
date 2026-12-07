"""Future draft picks (src/draft_picks.py) and pick values (src/pick_values.py).
Small made-up pages and tables; real-data checks when the files exist. No network."""
import numpy as np
import pandas as pd
import pytest

from src import draft_picks as dp
from src import pick_values as pv
from src.data_ingestion import PROCESSED_DIR

SEASON = "2026-27"


# --- page parser ---------------------------------------------------------------------------
def token(cls, tip, note=None):
    n = f' data-dt-tip-note="{note}"' if note is not None else ""
    return f'<button type="button" class="fp-token {cls}" data-dt-tip="{tip}"{n}>x</button>'


def team_row(abbr, cells):
    tds = "".join(f'<td class="fp-c"><div class="fp-cell fp-r1">{c1}</div>'
                  f'<div class="fp-cell fp-r2">{c2}</div></td>' for c1, c2 in cells)
    return f'<tr><th scope="row" class="fp-team"><a><span>{abbr}</span></a></th>{tds}</tr>'


def page(rows):
    head = ('<table class="fp-table" data-round="1"><thead><tr><th>Team</th>'
            '<th scope="col" class="fp-c">2027</th><th scope="col" class="fp-c">2028</th>'
            '</tr></thead><tbody>')
    return head + "".join(rows) + "</tbody></table>"


def full_page(extra_okc=""):
    rows = []
    for abbr in pv.TEAMS:
        c27 = (token("is-owned is-own", f"2027 {abbr} 1st", "Owned"),
               token("is-owned is-own", f"2027 {abbr} 2nd", "Owned"))
        c28 = (token("is-owned is-own", f"2028 {abbr} 1st", "Owned"), "")
        if abbr == "OKC":
            c27 = (token("is-elsewhere is-own", "2027 OKC 1st", "Owed to LAC")
                   + token("is-conditional", "2027 DEN 1st",
                           "Conditional\nRights: DEN, OKC\nIf 1-5\nIf 6-30"), c27[1] + extra_okc)
        rows.append(team_row(abbr, [c27, c28]))
    return page(rows)


def test_parse_reads_status_owner_and_note():
    df = dp.parse(full_page())
    okc = df[df["holder"] == "OKC"].set_index(["year", "round", "original"])
    assert okc.loc[(2027, 1, "OKC"), "status"] == "owed"
    assert okc.loc[(2027, 1, "OKC"), "owed_to"] == "LAC"
    assert okc.loc[(2027, 1, "DEN"), "status"] == "conditional"
    assert okc.loc[(2027, 1, "DEN"), "note"] == "Conditional | Rights: DEN, OKC | If 1-5 | If 6-30"
    assert okc.loc[(2027, 2, "OKC"), "status"] == "owned"
    assert not okc.loc[(2027, 1, "DEN"), "own"]                # 'is-owned' is not 'is-own'
    assert df["holder"].nunique() == 30


def test_parse_status_for_swaps_and_forfeits():
    extra = (token("is-conditional", "2027 BKN 2nd", "Swap rights\nRights: BKN, OKC")
             + token("is-conditional", "2027 LAC 2nd", "Conditional\nFORFEIT"))
    df = dp.parse(full_page(extra)).set_index(["holder", "year", "round", "original"])
    assert df.loc[("OKC", 2027, 2, "BKN"), "status"] == "swap"
    assert df.loc[("OKC", 2027, 2, "LAC"), "status"] == "forfeit"


def test_parse_rejects_other_pages():
    with pytest.raises(ValueError, match="No future-picks table"):
        dp.parse("<html>nope</html>")
    with pytest.raises(ValueError, match="column"):
        dp.parse(page([team_row("OKC", [(token("is-owned", "2028 OKC 1st", "Owned"), "")])]))


# --- value curve and simulated drafts ------------------------------------------------------
def test_value_curve_falls_with_slot_and_seconds_are_small():
    v = pv.slot_value(np.arange(1, 61))
    assert v[0] == 100 and np.all(np.diff(v) <= 0)
    assert v[4] == 60 and v[14] == 30 and v[29] == 15
    assert v[30] == 5 and v[59] == 2.5
    assert pv.slot_value([np.nan])[0] == 0
    assert pv.year_discount(2027) == 1 and pv.year_discount(2029) == pytest.approx(0.93 ** 2)


def standings(wins=None):
    slugs = list(pv.ABBR)
    w = wins or {s: 10 for s in slugs}
    return pd.DataFrame({"team_slug": slugs, "wins": [w[s] for s in slugs],
                         "losses": [20 - w[s] for s in slugs]})


def test_draft_order_is_a_permutation_with_a_14_team_lottery():
    rng = np.random.default_rng(1)
    wins = np.tile(np.arange(30), (2000, 1))                   # team i has i wins
    first, second = pv.draft_order(wins, rng)
    assert (np.sort(first, axis=1) == np.arange(1, 31)).all()
    assert (second == np.arange(31, 61)).all()                 # reverse record, no lottery
    assert (first[:, 14:] == np.arange(15, 31)).all()          # playoff teams by record
    assert first[:, :14].max() == 14
    p_top = (first[:, 0] == 1).mean()                          # worst team: 14% for #1
    assert 0.11 < p_top < 0.17
    assert (first[:, 0] <= 5).all()                            # worst team drops at most to 5


def test_simulate_current_record_drives_2027_but_not_2031():
    wins = {s: 10 for s in pv.ABBR}
    wins["oklahoma-city-thunder"], wins["utah-jazz"] = 19, 1
    sims = pv.simulate(standings(wins), [2027, 2031], n=2000)
    assert sims[(2027, 1)]["OKC"].mean() > 25 and sims[(2027, 1)]["UTA"].mean() < 5
    assert 12 < sims[(2031, 1)]["OKC"].mean() < 19


# --- rules ---------------------------------------------------------------------------------
class Row:
    def __init__(self, holder, original, note, status="conditional", year=2027, rnd=1):
        self.holder, self.original, self.note, self.status = holder, original, note, status
        self.year, self.round = year, rnd


def ctx_with(slots: dict, picks=None, year=2027):
    n = len(next(iter(slots.values())))
    full = {t: np.full(n, 20.0) for t in pv.TEAMS}
    full.update({t: np.asarray(v, float) for t, v in slots.items()})
    sec = {t: v + 30 for t, v in full.items()}
    sims = {(y, r): (full if r == 1 else sec) for y in (year, year + 1) for r in (1, 2)}
    return pv.Context(sims, picks if picks is not None else pd.DataFrame(
        columns=["holder", "year", "round", "original", "status", "note"]))


def test_protected_pick_goes_by_range_and_later_years_check_if_settled():
    note = "Conditional | Rights: DEN, OKC | If 1-5 | If 6-30"
    ctx = ctx_with({"DEN": [3, 12]})
    okc = pv.evaluate(Row("OKC", "DEN", note), ctx)
    den = pv.evaluate(Row("DEN", "DEN", note), ctx)
    assert okc["p_pick"] == 0.5 and okc["exp_slot"] == 12
    assert den["p_pick"] == 0.5 and den["exp_slot"] == 3
    later = ("Conditional | Rights: DEN, OKC | If 1-5 if not already settled with OKC | "
             "If 6-30 if not already settled")
    ctx.sims[(2028, 1)] = {**ctx.sims[(2028, 1)], "DEN": np.array([12.0, 12.0])}
    nxt = pv.evaluate(Row("OKC", "DEN", later, year=2028), ctx)
    assert nxt["p_pick"] == 0.5                                    # only where 2027 stayed home
    den28 = pv.evaluate(Row("DEN", "DEN", later, year=2028), ctx)
    assert den28["p_pick"] == 0.5                                  # settled: DEN keeps it


def test_swap_gives_the_better_pick_to_the_team_with_the_right():
    note = "Swap rights | Rights: OKC, DAL | Or swap with DAL (via OKC swap for DAL)"
    picks = pd.DataFrame([{"holder": "OKC", "year": 2027, "round": 1, "original": "OKC",
                           "status": "swap", "note": note}])
    ctx = ctx_with({"OKC": [28, 10], "DAL": [8, 25]}, picks)
    okc = pv.evaluate(Row("OKC", "OKC", note, status="swap"), ctx)
    dal = pv.evaluate(Row("DAL", "DAL", "Swap rights | Rights: DAL, OKC | Or swap with OKC",
                          status="swap"), ctx)
    dup = pv.evaluate(Row("OKC", "DAL", note, status="swap"), ctx)
    assert okc["exp_slot"] == 9                                   # better of 28/8 and 10/25
    assert dal["exp_slot"] == 26.5                                # swapper read from OKC's note
    assert dup["value"] == 0                                      # counted on OKC's own pick


def test_pool_ranks_and_leftovers():
    note = "Conditional | Most favorable of MIL and NOP then other to ATL"
    ctx = ctx_with({"MIL": [4, 20], "NOP": [10, 6]})
    nop = pv.evaluate(Row("NOP", "NOP", note), ctx)
    atl = pv.evaluate(Row("ATL", "MIL", "Conditional | Least favorable of MIL and NOP then other "
                                        "to NOP (via NOP)"), ctx)
    assert nop["exp_slot"] == 5 and atl["exp_slot"] == 15
    two = "Conditional | Two most favorable of DEN 6-30, LAC and OKC (via OKC swap for LAC)"
    ctx = ctx_with({"DEN": [3, 12], "LAC": [5, 5], "OKC": [25, 25]})
    lac = pv.evaluate(Row("LAC", "OKC", two), ctx)
    assert lac["exp_slot"] == 25                                  # LAC keeps the leftover


def test_condition_on_an_earlier_conveyance():
    picks = pd.DataFrame(columns=["holder", "year", "round", "original", "status", "note"])
    ctx = ctx_with({"MIA": [10, 20]}, picks)
    pv.evaluate(Row("CHA", "MIA", "Conditional | Rights: MIA, CHA | If 1-14 | If 15-30"), ctx)
    later = "Conditional | Rights: MIA, CHA | If MIA does not convey 1st to CHA in 2027"
    cha = pv.evaluate(Row("CHA", "MIA", later, year=2028), ctx)
    mia = pv.evaluate(Row("MIA", "MIA", later, year=2028), ctx)
    assert cha["p_pick"] == 0.5 and mia["p_pick"] == 0.5


def test_unreadable_note_is_split_and_flagged():
    picks = pd.DataFrame([
        {"holder": "PHI", "year": 2027, "round": 1, "original": "PHI", "status": "conditional",
         "note": "Conditional | PHI pick if something odd"},
        {"holder": "BKN", "year": 2027, "round": 1, "original": "PHI", "status": "conditional",
         "note": "Conditional | PHI pick if something odd"}])
    ctx = ctx_with({"PHI": [10, 10]}, picks)
    out = pv.evaluate(Row("BKN", "PHI", "Conditional | PHI pick if something odd"), ctx)
    assert out["method"] == "fallback" and out["approx"] and out["p_pick"] == 0.5


def test_stepien_blocks_trading_a_first_next_to_an_empty_year():
    rows = []
    for y in range(2027, 2034):
        rows.append({"holder": "OKC", "year": y, "round": 1, "original": "OKC",
                     "method": "owned" if y != 2029 else "owed",
                     "p_pick": 1.0 if y != 2029 else 0.0})
    rows.append({"holder": "OKC", "year": 2027, "round": 2, "original": "OKC",
                 "method": "owned", "p_pick": 1.0})
    v = pv.stepien(pd.DataFrame(rows)).set_index(["year", "round"])
    assert not v.loc[(2028, 1), "tradable"] and not v.loc[(2030, 1), "tradable"]
    assert v.loc[(2027, 1), "tradable"] and v.loc[(2031, 1), "tradable"]
    assert v.loc[(2033, 1), "tradable"]                           # 2034 assumed owned
    assert v.loc[(2027, 2), "tradable"]
    assert not v.loc[(2029, 1), "tradable"]


# --- real data -----------------------------------------------------------------------------
VALUES = PROCESSED_DIR / f"pick_values_{SEASON}.csv"
PICKS = PROCESSED_DIR / f"draft_picks_{SEASON}.csv"


@pytest.mark.skipif(not PICKS.exists(), reason="draft picks not built")
def test_real_picks_match_okc_hand_entered_file():
    d = pd.read_csv(PICKS)
    okc = d[(d["holder"] == "OKC") & (d["status"] != "owed")]
    manual = pd.read_csv(PROCESSED_DIR.parent / "manual" / "okc_draft_picks.csv")
    manual = manual[manual["status"] != "owned_elsewhere"]
    got = set(zip(okc["year"], okc["round"], okc["original"]))
    want = set(zip(manual["year"], manual["round"], manual["original_team"]))
    assert want <= got


@pytest.mark.skipif(not VALUES.exists(), reason="pick values not built")
def test_real_values_each_pick_is_handed_out_about_once():
    v = pd.read_csv(VALUES)
    h = v[~v["status"].isin(["owed", "forfeit"]) & (v["method"] != "swap right")]
    total = h.groupby(["year", "round", "original"])["p_pick"].sum()
    assert (total.between(0.95, 1.05)).mean() > 0.97             # a few Spotrac oddities
    assert (v["method"] == "fallback").sum() <= 20
    okc = v[v["holder"] == "OKC"].set_index(["year", "round", "original"])
    assert okc.loc[(2027, 1, "OKC"), "p_pick"] == 0               # owed to LAC
    assert okc.loc[(2029, 1, "OKC"), "p_pick"] == 1
