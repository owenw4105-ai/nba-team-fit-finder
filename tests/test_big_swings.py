"""h7g: sellers' core players as big swings for buyers (src/big_swings.py). Synthetic, no
network."""
import pandas as pd

from src import big_swings as bs
from src import league_budgets as lb
from src import ui
from src.availability import KEEP_AVAILABLE, KEEP_PREFER
from src.cap_config import cap_year

CY = cap_year("2026-27")


def test_seller_core_flags_26_and_older_only():
    big = 0.25 * CY.salary_cap
    base = {"cap_hit": big, "minutes_rank": 1, "posture": "seller", "age": 33,
            "trade_restriction": ""}
    assert lb.seller_core(pd.Series(base), CY)
    assert lb.seller_core(pd.Series({**base, "age": 27}), CY)
    assert not lb.seller_core(pd.Series({**base, "age": 24}), CY)        # young core
    assert not lb.seller_core(pd.Series({**base, "posture": "middle"}), CY)
    assert not lb.seller_core(pd.Series({**base, "cap_hit": 2e6, "minutes_rank": 9}), CY)
    assert not lb.seller_core(pd.Series({**base, "trade_restriction": "Poison pill"}), CY)


def tiers():
    return pd.DataFrame({
        "team_slug": ["was", "was", "was", "uta"],
        "player_name": ["Anthony Davis", "Trae Young", "Bench Guy", "Lauri Markkanen"],
        "nba_player_id": [1, 2, 3, 4], "cap_hit": [58e6, 49e6, 2e6, 46e6],
        "mpg_now": [34.4, 34.1, 8.0, 30.9], "tier": [KEEP_AVAILABLE, KEEP_PREFER,
                                                       KEEP_AVAILABLE, KEEP_PREFER],
        "reason": ["core contract, but 33 on a seller", "core contract on a seller, age 28",
                   "", "core contract on a seller, age 29"],
        "age": [33, 28, 24, 29], "seller_core": [True, True, False, True]})


def test_star_pool_reads_the_flag():
    p = bs.star_pool(tiers())
    assert list(p["player_name"]) == ["Anthony Davis", "Trae Young", "Lauri Markkanen"]
    assert bs.star_pool(tiers().drop(columns="seller_core")).empty


def test_could_sell_lists_buyers_and_status():
    sw = pd.DataFrame({"team_slug": ["was", "was", "was"],
                       "player_name": ["Anthony Davis", "Anthony Davis", "Trae Young"],
                       "buyer": ["houston-rockets", "san-antonio-spurs", "miami-heat"],
                       "score": [0.5, 0.7, 0.4]})
    c = bs.could_sell("was", tiers(), sw).set_index("player_name")
    assert c.at["Anthony Davis", "status"] == "Could be moved"
    assert c.at["Anthony Davis", "fits"] == 2
    assert c.at["Anthony Davis", "buyers"] == ["san-antonio-spurs", "houston-rockets"]
    assert c.at["Trae Young", "status"] == "Hard to pry loose"
    assert list(c.index) == ["Anthony Davis", "Trae Young"]          # available first
    assert bs.could_sell("bos", tiers(), sw).empty


def test_sellers_dont_get_big_swings():
    assert bs.swings("was", "seller", pd.DataFrame({"x": [1]}), None, bs.star_pool(tiers()),
                     pd.DataFrame(), {}, None).empty


def test_star_row_on_cards():
    r = {"star_tier": "Could be moved", "star_price": bs.STAR_PRICE}
    h = ui.star_row(r)
    assert ">Could be moved</b> · price: real asset: firsts or young players</div>" in h
    assert "not reported availability" in h and "30+ could be moved" in h     # tooltip
    assert ui.star_row({}) == ""


def test_firsts_text_lists_tradable_firsts_likely_to_convey():
    pv = pd.DataFrame({"holder": ["HOU", "HOU", "HOU", "HOU", "MIN"],
                       "year": [2029, 2027, 2028, 2030, 2029], "round": [1, 1, 1, 2, 1],
                       "original": ["HOU", "PHX", "DEN", "HOU", "MIN"],
                       "status": ["owned", "owned", "owned", "owned", "owned"],
                       "method": ["owned"] * 5, "p_pick": [1.0, 1.0, 0.02, 1.0, 0.1],
                       "tradable": [True, True, True, True, True]})
    assert bs.firsts_text("houston-rockets", pv) == "; can trade 2027 PHX, 2029 1sts"
    assert bs.firsts_text("minnesota-timberwolves", pv) == \
        "; no tradable firsts (young players only)"
    assert bs.firsts_text("houston-rockets", None) == ""


def test_other_roster_lines_on_cards():
    r = {"team_slug": "utah-jazz", "other_note": "they'd waive Camp Guy to make room"}
    assert ui.other_roster_line(r) == ' <span class="keep">(UTA would waive Camp Guy to make room)</span>'
    assert ui.other_roster_warning(r) == ""
    r = {"team_slug": "utah-jazz",
         "other_note": "they'd have to cut a rotation player to fit the extra players"}
    assert ui.other_roster_warning(r).startswith("UTA: they'd have to cut")
    assert ui.other_roster_line(r) == ""


# --- h7j: two-way star deals ------------------------------------------------------------------

import dataclasses  # noqa: E402

from src import availability as av  # noqa: E402
from src import package_fit as pf  # noqa: E402
from src.cap_rules import TeamCap  # noqa: E402

APRON_LINE = CY.second_apron


def seller_data(extra_tiers=None):
    """A full seller (15) with a star and a few players who could come back."""
    rows = [("sel", "Star", 30_000_000, 34.0, av.KEEP_AVAILABLE, ""),
            ("sel", "Bench A", 2_000_000, 3.0, av.KEEP_AVAILABLE, ""),
            ("sel", "Bench B", 2_200_000, 5.0, av.KEEP_AVAILABLE, ""),
            ("sel", "Young Core", 2_100_000, 1.0, av.KEEP_UNTOUCHABLE, ""),
            ("sel", "Keeper", 2_100_000, 2.0, av.KEEP_PREFER, ""),
            ("sel", "Pill", 2_000_000, 0.5, av.KEEP_AVAILABLE, "Poison pill until Jul 1")]
    rows += extra_tiers or []
    tiers = pd.DataFrame(rows, columns=["team_slug", "player_name", "cap_hit", "mpg_now",
                                        "tier", "trade_restriction"])
    salaries = pd.DataFrame({"team_slug": ["sel"], "section": ["active"],
                             "season": ["2027-28"], "player_name": ["Bench B"],
                             "cap_hit": [2_300_000]})
    tc = pd.DataFrame({"team_slug": ["sel"], "cap_allocations": [CY.salary_cap + 10_000_000],
                       "tax_salaries": [CY.salary_cap + 10_000_000],
                       "apron_salaries": [CY.salary_cap + 10_000_000],
                       "standard_players": [15]})
    return {"tiers": tiers, "salaries": salaries, "team_cap": tc}


def buyer_budget(outgoing, room=(0, ()), cap_room=40_000_000, roster=15):
    cap = TeamCap("buy", CY.salary_cap + 5_000_000, CY.salary_cap + 5_000_000,
                  APRON_LINE - cap_room, roster)
    b = av.Budget("buy", cap, (), tuple((n, c, None) for n, c in outgoing), APRON_LINE, 0,
                  {}, {}, {n: 20.0 for n, _ in outgoing})
    return dataclasses.replace(b, other_rooms={"sel": room})


def star_row(send):
    return pd.Series({"team_slug": "sel", "player_name": "Star", "cap_hit": 30_000_000,
                      "send_out": send, "nba_player_id": None, "mpg_now": 34.0,
                      "mpg_last": 34.0, "other_note": "they'd have to cut a rotation player"})


def test_filler_pool_leaves_out_core_keepers_and_poison_pills():
    names = [p[0] for p in bs.filler_pool("sel", "Star", seller_data(), "2026-27")]
    assert names == ["Bench A", "Bench B"]


def test_one_player_comes_back_when_one_is_needed():
    out = [("P1", 12_000_000), ("P2", 10_000_000), ("P3", 9_000_000)]
    up = bs.expand(star_row("P1 + P2 + P3"), buyer_budget(out), seller_data(), "2026-27",
                   CY)
    # 3-for-1 into a full seller: 2 extra bodies, no room -> 2 must come back
    assert up["returns"] == "Bench A + Bench B"
    assert up["expanded_note"] == bs.EXPANDED_LABEL
    up = bs.expand(star_row("P1 + P2 + P3"), buyer_budget(out, room=(1, ())),
                   seller_data(), "2026-27", CY)
    assert up["returns"] == "Bench A"                       # the minimum necessary


def test_too_few_players_to_send_back_stays_flagged():
    out = [("P1", 8_000_000), ("P2", 8_000_000), ("P3", 8_000_000), ("P4", 8_000_000)]
    up = bs.expand(star_row("P1 + P2 + P3 + P4"), buyer_budget(out), seller_data(),
                   "2026-27", CY)
    assert "returns" not in up and "too few" in up["expand_fail"]


def test_expanded_package_that_breaks_salary_rules_stays_flagged():
    out = [("P1", 15_000_000), ("P2", 15_000_000)]          # exact match, no slack
    tight = buyer_budget(out, cap_room=0)                    # at the apron line
    up = bs.expand(star_row("P1 + P2"), tight, seller_data(), "2026-27", CY)
    assert "returns" not in up and up["expand_fail"] == "buyer salary"


def test_only_flagged_packages_are_touched():
    a = pd.DataFrame({"other_note": ["", "they'd waive X to make room",
                                     "they'd have to cut a rotation player to fit", None]})
    assert bs.needs_expanding(a).tolist() == [False, False, True, False]


def test_expanded_package_reruns_the_rotation_checks():
    from tests.test_package_fit import team, HOU_BENCH
    buyer_view = team(HOU_BENCH)
    seller_view = team({"Bench A": (3, "big", {"finishing": 1}),
                        "Bench B": (5, "wing", {"shooting": 1}),
                        "Star": (34, "big", {"rim_protection": 1, "size": 1})})
    out = [("Big Backup", 12_000_000), ("Rim Backup", 10_000_000),
           ("Wing Filler", 9_000_000)]
    b = dataclasses.replace(buyer_budget(out), coverage=buyer_view,
                            other_views={"sel": seller_view})
    up = bs.expand(star_row("Big Backup + Rim Backup + Wing Filler"), b, seller_data(),
                   "2026-27", CY)
    assert up["returns"] == "Bench A + Bench B"
    assert "Finishing" in up["leaves_thin"]                  # the backup finisher left
    assert "Bench A" in up["minutes_change"] and "(new)" in up["minutes_change"]
    assert "Star 34 -> 0 (leaves)" in up["seller_minutes"]
    assert pf.FAMILY_ORDER                                   # module used
