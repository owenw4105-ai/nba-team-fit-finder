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
    assert c.at["Anthony Davis", "status"] == "Available"
    assert c.at["Anthony Davis", "fits"] == 2
    assert c.at["Anthony Davis", "buyers"] == ["san-antonio-spurs", "houston-rockets"]
    assert c.at["Trae Young", "status"] == "Big offer only"
    assert list(c.index) == ["Anthony Davis", "Trae Young"]          # available first
    assert bs.could_sell("bos", tiers(), sw).empty


def test_sellers_dont_get_big_swings():
    assert bs.swings("was", "seller", pd.DataFrame({"x": [1]}), None, bs.star_pool(tiers()),
                     pd.DataFrame(), {}, None).empty


def test_star_row_on_cards():
    r = {"star_tier": "Available", "star_price": bs.STAR_PRICE}
    assert ui.star_row(r) == ('<div class="row loses"><b>Available</b> · price: '
                              'real asset: firsts or young players</div>')
    assert ui.star_row({}) == ""
