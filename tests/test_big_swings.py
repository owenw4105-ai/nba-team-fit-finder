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
