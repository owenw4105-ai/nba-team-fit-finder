"""App look and feel (src/ui.py): labels and HTML pieces. No network."""
import pytest
import pandas as pd

from src import ui


def test_every_team_has_colors():
    assert len(ui.TEAM_COLORS) == 30
    for abbr, prim, sec in ui.TEAM_COLORS.values():
        assert len(abbr) == 3 and prim.startswith("#") and sec.startswith("#")


def test_split_roles_handles_slashes_inside_names():
    assert ui.split_roles("Spot-up spacer / Movement shooter") == ["Spot-up shooter",
                                                                   "Movement shooter"]
    assert ui.split_roles("Connector / Slasher / cutter") == ["Connector", "Slasher"]
    assert ui.split_roles("Roll / lob big") == ["Roll-and-lob big"]
    assert ui.split_roles("Role player (no clear role)") == []


def test_small_helpers():
    assert ui.initials("Sviatoslav Mykhailiuk") == "SM"
    assert ui.short_name("Kenrich Williams") == "K. Williams"
    assert ui.money(3_537_479) == "$3.5M"
    assert ui.tint("#007AC1", 0.5) == "rgba(0,122,193,0.5)"


def test_how_line():
    assert ui.how_line({"route": "picks only (trade exception)"}) == \
        "Absorb into a trade exception"
    r = {"route": "salary matching", "send_out": "Kenrich Williams + Nikola Topic (from Dec 15)"}
    assert ui.how_line(r) == "Send K. Williams + N. Topic, from Dec 15"


def test_target_card_has_photo_logo_and_escapes_text():
    r = pd.Series({"player_name": "A <b>Player", "nba_player_id": 123, "team_slug": "utah-jazz",
                   "team_record": "5-18", "age": 29, "cap_hit": 3.9e6,
                   "role": "Spot-up spacer", "def_primary": "No standout activity",
                   "price_tier": "3 several second-round picks", "route": "salary matching",
                   "send_out": "Nikola Topic", "uses_keep": "", "quality_pct": 0.63,
                   "skill_text": "Spot-up spacer 92%", "fills": "Spot-up spacer",
                   "injury": ""})
    h = ui.target_card(r, 1, {"utah-jazz": 1610612762}, {"Spot-up shooter"})
    assert "headshots/nba/latest/260x190/123.png" in h and "1610612762" in h
    assert "A &lt;b&gt;Player" in h and "Several seconds" in h
    assert 'class="tag fit">Spot-up shooter' in h and "Quality 63%" in h


def test_coverage_needs_block():
    n = pd.DataFrame([
        {"horizon": "now", "need": "Rim protection", "family": "rim_protection",
         "tier": "need", "coverage": 6.0, "adequate_mpg": 24.0, "league_rank": 28,
         "teams": 30, "short_term_only": True, "from_players": "X 6 (55)",
         "specialist_note": ""},
        {"horizon": "now", "need": "Shooting", "family": "shooting", "tier": "moderate",
         "coverage": 100.0, "adequate_mpg": 96.0, "league_rank": 20, "teams": 30,
         "short_term_only": False, "from_players": "Y 30 (80)",
         "specialist_note": "limited: Movement"}])
    h = ui.needs_block(n)
    assert ">Need</span>" in h and ">Weaker</span>" in h
    assert "28th of 30, 6 / 24 mpg, until back" in h and "width:25%" in h
    assert "Y 30 (80) · limited: Movement" in h
    assert h.index("Rim protection") < h.index("Shooting")         # needs first
    assert ">No needs<" in h                                       # healthy column empty


def test_needs_block_dedupes_checklist_and_caps_rows():
    n = pd.DataFrame({
        "horizon": ["now"] * 3, "kind": ["vacated minutes", "checklist", "vacated minutes"],
        "need": ["Rim protector (blocks + 2PT contests)", "rim_protector", "Stretch big"],
        "minutes": [29.0, float("nan"), 29.0], "short_term_only": [True, False, True],
        "from_players": ["Chet", "", "Chet"], "reason": ["", "top 9 has 0 of 1", ""]})
    h = ui.needs_block(n, top=6)
    assert h.count("Rim protector") == 1 and "Stretch big" in h and "until back" in h


def test_package_pieces_on_cards():
    r = {"route": "salary matching", "send_out": "Nikola Topic (from Jan 8)",
         "send_picks": "2032 OKC 2nd", "sweetener": "1 second", "plausibility": "Conventional",
         "precedents": "6 of last deadline's 23 deals had a similar shape (e.g., Mason Plumlee "
                       "to OKC for Ousmane Dieng + 1 second; James Harden to CLE for X)",
         "picks_note": ""}
    assert ui.how_line(r) == "Send N. Topic + 2032 OKC 2nd, from Jan 8"
    assert ui.price_label(r) == "+ a 2nd"
    row = ui.deal_row(r)
    assert "Conventional" in row and "6 of 23 deals last deadline" in row
    assert "Mason Plumlee to OKC for Ousmane Dieng + 1 second" in row and "Harden" not in row
    tpe = {"route": "picks only (trade exception)", "send_picks": "2033 UTA 2nd"}
    assert ui.how_line(tpe) == "Absorb into a trade exception, send 2033 UTA 2nd"
    assert ui.price_label({"price_tier": "2 one or two second-round picks"}) == "1–2 seconds"
    short = ui.deal_row({"plausibility": "Stretch", "picks_note": "no tradable seconds; cash"})
    assert 'class="stretch"' in short and "No tradable seconds" in short


def test_upside_card_and_lighter_target_card():
    u = pd.Series({"player_name": "Noa Essengue", "nba_player_id": 1, "team_slug": "chicago-bulls",
                   "team_record": "8-13", "age": 20, "cap_hit": 5.7e6, "draft_number": 12,
                   "draft_year": 2025, "future_years_with_salary": 2, "upside_score": 0.7,
                   "why": "age 20; #12 pick (2025); 2 cheap year(s) after this one; PIE -9.5 "
                          "last season (0% of young players); out of the rotation (13 mpg); "
                          "team is 8-13",
                   "route": "salary matching", "send_out": "Nikola Topic", "sweetener": "none",
                   "plausibility": "Conventional"})
    c = ui.upside_card(u, 1, {})
    assert "#12 pick (2025)" in c and "2 cheap yrs left" in c and "Upside 70%" in c
    assert "Out of the rotation" not in c and "team is" not in c and "No pick" in c
    assert ui.upside_reasons(u["why"]) == ["PIE -9.5 last season (0% of young players)",
                                           "out of the rotation (13 mpg)"]
    t = u.copy()
    t["fills"], t["quality_pct"], t["skill_text"] = "Spot-up spacer", 0.6, "Spot-up spacer 90%"
    card = ui.target_card(t, 1, {}, set())
    assert "Fills" not in card and "deals last deadline" not in card
    assert 'title="Spot-up shooter 90%"' in card and "Conventional" in card


# --- team page (h1) -----------------------------------------------------------------------

def _st():
    return pd.DataFrame({
        "team_slug": ["oklahoma-city-thunder", "utah-jazz", "boston-celtics"],
        "team_id": [1610612760, 1610612762, 1610612738], "team_city": ["Oklahoma City", "Utah",
                                                                      "Boston"],
        "team_name": ["Thunder", "Jazz", "Celtics"], "conference": ["West", "West", "East"],
        "conference_rank": [1, 2, 1], "record": ["20-4", "5-18", "15-8"],
        "posture": ["buyer", "seller", "buyer"], "abbr": ["OKC", "UTA", "BOS"],
        "games_back": [0.0, 14.5, 0.0], "l10": [pd.NA] * 3, "streak": [pd.NA] * 3,
        "diff": [9.1, -8.0, 3.0]})


def test_team_picker_links_and_marks_current():
    h = ui.team_picker(_st(), "utah-jazz")
    assert h.count("<a ") == 3 and 'href="?team=utah-jazz" target="_self" class="on"' in h
    assert h.index(">East<") < h.index(">West<") and "<span>UTA</span>" in h
    assert ui.team_picker(pd.DataFrame(), "utah-jazz") == ""


def test_standings_tables_hide_missing_columns():
    h = ui.standings_tables(_st(), "oklahoma-city-thunder")
    assert ">L10<" not in h and ">Strk<" not in h and ">GB<" in h and ">Margin<" in h
    assert '<tr class="on">' in h and "+9.1" in h and "Seller" in h
    assert h.index("Oklahoma City") < h.index("Utah")      # conference rank order


def test_pick_grid():
    cells = {(2027, 1): [{"kind": "own", "label": "Own", "p": 1.0, "slot": 11.2, "value": 40.0,
                          "note": "", "conditional": False, "locked": True}],
             (2027, 2): [{"kind": "owed", "label": "Owed to MIA", "p": 0.0}],
             (2028, 1): [{"kind": "acquired", "label": "DEN", "p": 0.6, "slot": 18.0,
                          "value": 10.0, "note": "If 6-30", "conditional": True,
                          "locked": False}]}
    h = ui.pick_grid(cells, "oklahoma-city-thunder", {"denver-nuggets": 1610612743}, 2027, 2028)
    assert "~#11" in h and "LOCKED" in h and "chip owed" in h and "Owed to MIA" in h
    assert "chip acq cond" in h and "60% likely" in h and "1610612743" in h
    assert h.count(">none<") == 1                       # 2028 2nd: nothing


# --- player viewer (h2) -------------------------------------------------------------------

def test_pct_color_ends_and_middle():
    assert ui.pct_color(0) == "#3361A6" and ui.pct_color(100) == "#D22D49"
    assert ui.pct_color(50) == "#B4B4B4"


def test_percentile_bars():
    rows = [{"group": "Offense", "metric": "ast_pct", "label": "AST%", "value": "30%",
             "pct": 88, "n": 300},
            {"group": "Defense", "metric": "blk_per100", "label": "blk/100", "value": "4.2",
             "pct": 3, "n": 280}]
    h = ui.percentile_bars(rows)
    assert ">Offense<" in h and ">Defense<" in h and "left:88%" in h and ">3<" in h
    assert "better than 88% of 300 players" in h
    assert "No skill data" in ui.percentile_bars([])


def test_percentile_bars_small_sample_and_roles():
    rows = [{"group": "Offense", "metric": "cs3_pct", "label": "C&S 3P%", "value": "50.0%",
             "pct": None, "small": 4, "n": 200},
            {"group": "Offense", "metric": "ast_pct", "label": "AST%", "value": "30%",
             "pct": 88, "n": 300, "ref": "guards"}]
    h = ui.percentile_bars(rows)
    assert 'class="pr small"' in h and "4 att." in h and "too few to rank" in h
    assert "better than 88% of 300 guards" in h
    roles = [{"group": "Defense roles", "metric": "rim_protection", "label": "Rim protection",
              "value": "Strong", "pct": 88, "n": None, "ref": "bigs"}]
    h = ui.role_bars(roles, "offense: provisional")
    assert ">Defense roles<" in h and "Rim protection: 88 of 100 (Strong), vs bigs" in h
    assert "Sample: offense: provisional." in h
    assert "No role scores" in ui.role_bars([])


def test_trade_preview_html():
    p = {"apron": (200e6, 201e6), "tax_bill": (5e6, 5e6), "room_second_apron": (10e6, 9e6),
         "roster": (15, 14),
         "before": pd.DataFrame({"player_name": ["A", "B"], "pos": ["PG", "C"],
                                 "mpg": [30.0, 10.0], "cap_hit": [10e6, 5e6],
                                 "leaving": [False, True]}),
         "after": pd.DataFrame({"player_name": ["A", "N"], "pos": ["PG", None],
                                "mpg": [30.0, float("nan")], "cap_hit": [10e6, 6e6],
                                "new": [False, True]})}
    h = ui.trade_preview(p, "Oklahoma City Thunder", "Utah Jazz")
    assert '<tr class="leaving"><td>B</td>' in h and '<tr class="new"><td>N</td>' in h
    assert "no change" in h and "14/15" in h and "from 15/15" in h
    # h7m (B4): an unknown salary shows as unknown, not as a drop to $0
    p2 = {**p, "apron": (200e6, None), "tax_bill": (5e6, None),
          "room_second_apron": (10e6, None)}
    h2 = ui.trade_preview(p2, "Phoenix Suns", "Portland Trail Blazers")
    assert h2.count(">unknown<") == 3 and "$0" not in h2 and "listed)" in h2


def test_cards_can_be_links():
    t = pd.DataFrame({"player_name": ["A & B"]})
    assert ui.linked("<div>x</div>", "", "A") == "<div>x</div>"
    h = ui.linked("<div>x</div>", "?team=t&player=1", "A & B")
    assert h.startswith('<a class="cardlink" href="?team=t&amp;player=1" target="_self"')
    assert 'aria-label="Open A &amp; B"' in h


def test_roster_tile_and_panel():
    r = pd.Series({"player_name": "Shai Gilgeous-Alexander", "player_id": 1628983, "pos": "PG",
                   "mpg": 34.2, "pts": 32.0, "reb": 5.0, "ast": 6.4, "cap_hit": 40.8e6,
                   "keep": "Untouchable", "injury": "Out, back ~Mar 2"})
    h = ui.roster_tile(r, "?team=t&player=1", "thru '31 PO")
    assert 'href="?team=t&amp;player=1"' in h and "PG · 34.2 mpg" in h
    assert "<b>32.0</b> pts" in h and "$40.8M · thru &#x27;31 PO" in h
    assert 'class="tier untouchable"' in h and "Out, back ~Mar 2" in h
    groups = {"rotation": pd.DataFrame([r]), "bench": pd.DataFrame(), "out": pd.DataFrame(),
              "two_way": pd.DataFrame([r.copy()])}
    p = ui.roster_panel(groups, href=lambda x: "?p", through=lambda x: "",
                        picks_html="<table></table>", picks_note="9 firsts")
    assert ">Rotation <small>" in p and ">Two-way<" in p and ">Bench" not in p
    assert "9 firsts" in p and "<table></table>" in p
    assert 'class="ln roles"' not in h                  # no role line without scores
    h = ui.roster_tile(r.copy().to_dict() | {"roles_line": "Creation 97 · Connecting 76",
                                             "roles_note": "defense: provisional"},
                       "#", "")
    assert '>Creation 97 · Connecting 76<span class="thin"' in h
    assert "Strongest role scores (0-100); defense: provisional" in h


def test_standings_strip():
    w = _st().assign(games_back=[0.0, 1.5, 0.0])
    h = ui.standings_strip(w, "utah-jazz")
    assert h.count("<a ") == 3 and 'href="?team=utah-jazz" target="_self" class="on"' in h
    assert "1.5 GB" in h and "–" in h and ui.standings_strip(pd.DataFrame(), "x") == ""


def test_page_nav_with_switch():
    n = ui.page_nav("utah-jazz", "team", {"price": "2"})
    assert 'href="?team=utah-jazz&amp;price=2" target="_self">Targets' in n
    assert 'href="?team=utah-jazz&amp;page=team&amp;price=2" target="_self" class="on"' in n
    assert "<details" not in n
    n = ui.page_nav("utah-jazz", "targets", {}, switch="<nav>grid</nav>")
    assert n.endswith('<details class="switch"><summary>Switch team</summary>'
                      '<div class="drop"><nav>grid</nav></div></details></nav>')


def test_no_initials_behind_a_headshot():
    with_photo = pd.Series({"player_name": "Jay Huff", "nba_player_id": 1630643.0})
    without = pd.Series({"player_name": "Jay Huff", "nba_player_id": float("nan")})
    assert 'class="ini"' not in ui._shot(with_photo) and "1630643" in ui._shot(with_photo)
    assert '<span class="ini">JH</span>' in ui._shot(without)
    tile = ui.roster_tile(pd.Series({"player_name": "Jay Huff", "player_id": 1630643,
                                     "cap_hit": 1e6}), "#", "")
    assert "<span>JH</span>" not in tile
    tile = ui.roster_tile(pd.Series({"player_name": "Jay Huff", "player_id": None,
                                     "cap_hit": 1e6}), "#", "")
    assert "<span>JH</span>" in tile


def test_demand_line():
    assert ui.demand_line(pd.Series({"demand_other": 17})) == (
        '<div class="demand" title="How many other teams have him in their top 10 (default '
        'ranking)">Also a top-10 target for 17 other teams</div>')
    assert ui.demand_line(pd.Series({"demand_other": 2})) == ""
    assert ui.demand_line(pd.Series({})) == ""


def test_loses_line_and_thin_warning_on_cards():
    """h7e: what leaves with the package, and a warning when it opens a thin spot."""
    r = pd.Series({"player_name": "Isaiah Stewart", "nba_player_id": 1, "team_slug": "detroit-pistons",
                   "team_record": "14-8", "age": 25, "cap_hit": 15e6, "role": "Roll / lob big",
                   "def_primary": "No standout activity", "price_tier": "3 several",
                   "route": "salary matching", "send_out": "Steven Adams", "uses_keep": "",
                   "quality_pct": 0.7, "skill_text": "", "fills": "", "injury": "",
                   "loses": "Steven Adams (finishing, size; offensive rebounding 100)",
                   "leaves_thin": "Finishing",
                   "coverage_change": "Rim protection 0 -> 19 mpg (need -> ok); "
                                      "Finishing 39 -> 26 mpg (moderate -> need)"})
    h = ui.target_card(r, 1, {}, set())
    assert "<b>Loses:</b> Steven Adams (finishing, size; offensive rebounding 100)" in h
    assert "This package leaves Finishing a tier thinner" in h
    assert ui.coverage_change_lines(r) == ["Rim protection 0 → 19 mpg (need → ok)",
                                           "Finishing 39 → 26 mpg (moderate → need)"]
    quiet = r.drop(["loses", "leaves_thin", "coverage_change"])
    h = ui.target_card(quiet, 1, {}, set())
    assert "Loses:" not in h and "thinner" not in h
    assert ui.coverage_change_lines(quiet) == []


def test_lower_confidence_tag_uses_the_files_reason():
    n = pd.DataFrame([{"horizon": "now", "need": "Finishing", "family": "finishing",
                       "tier": "need", "coverage": 20.0, "adequate_mpg": 36.0,
                       "league_rank": 28, "teams": 30, "short_term_only": False,
                       "from_players": "", "specialist_note": "", "confidence": "lower",
                       "confidence_note": "Team stats don't back this family up"}])
    h = ui.needs_block(n)
    assert 'title="Team stats don&#x27;t back this family up"' in h or \
        "Team stats don" in h
    assert "lower confidence" in h


def test_how_line_and_card_show_the_waiver():
    r = {"route": "picks only (trade exception)", "send_picks": "2031 HOU 2nd",
         "waive": "Bruce Thornton"}
    assert ui.how_line(r) == ("Absorb into a trade exception, send 2031 HOU 2nd; "
                              "waive B. Thornton")
    r = {"route": "salary matching", "send_out": "Steven Adams",
         "waive": "Julian Phillips + Oscar Tshiebwe"}
    assert ui.how_line(r) == "Send S. Adams; waive J. Phillips + O. Tshiebwe"
    assert ui.roster_warning({"roster_note": "roster full: cut or trade a rotation player "
                                             "(no end-of-bench player to waive)"})
    assert ui.roster_warning({"roster_note": "roster full: waive X"}) == ""


# --- h7w presentation pass ----------------------------------------------------------------

def test_team_colors_are_readable_for_small_text():
    """White text on every team color (bands, need-filling tags, own picks) and every team
    color as text on white (rank numbers) reach WCAG AA for small text."""
    for slug, (_, prim, _) in ui.TEAM_COLORS.items():
        c = ui.readable(prim)
        assert ui.contrast(c, "#FFFFFF") >= 4.5, slug
        assert c == prim.upper() or ui.contrast(prim, "#FFFFFF") < 4.5, slug   # only fixes
    assert ui.readable("#E03A3E") != "#E03A3E"                       # Portland is darkened
    assert ui.readable("#0E2240") == "#0E2240"                       # Denver unchanged
    assert "--team:#0E2240" in ui.css("denver-nuggets")


def test_card_keeps_every_piece_of_information():
    r = pd.Series({"player_name": "A B", "nba_player_id": 1, "team_slug": "utah-jazz",
                   "team_record": "5-18", "age": 29, "cap_hit": 3.9e6, "role": "Spot-up spacer",
                   "route": "salary matching", "send_out": "Nikola Topic", "send_picks": "",
                   "sweetener": "1 second", "plausibility": "Aggressive", "quality_pct": 0.5,
                   "loses": "Kenrich Williams (shooting)", "demand_other": 9,
                   "other_note": "they'd have to cut a rotation player to fit the extra players",
                   "leaves_thin": "Size (bigs)", "uses_keep": "Alex Caruso"})
    c = ui.target_card(r, 3, {}, {"Spot-up shooter"})
    for piece in ("How:</b> Send N. Topic", "(costs A. Caruso, a keeper)",
                  "Loses:</b> Kenrich Williams (shooting)", "top-10 target for 9 other teams",
                  "UTA: they&#x27;d have to cut a rotation player to fit the extra players",
                  "leaves Size (bigs) a tier thinner", 'class="tag fit"', "Quality 50%"):
        assert piece in c, piece
    foot = c[c.index('<div class="foot">'):]
    assert '<span class="price">+ a 2nd</span>' in foot and "plaus aggr" in foot
    assert ">Full view<" in foot and "<a " not in foot                # one link: the card
    assert c.index('class="top"') < c.index('class="body"') < c.index('class="foot"')


# --- h7x: weights readouts, the role-family table ----------------------------------------

def _implied_shares(weights, skill, cost, move_known=True):
    """The weights score_targets really applies, read back from its output: score is
    linear in the components, so feeding unit components recovers each share."""
    import numpy as np
    from src.targets import score_targets
    base = {"need_score": 0.0, "skill_pct": 0.0, "pie_pct": 0.0, "price_score": 0.0,
            "tax_score": 0.0, "move_score": 0.0 if move_known else np.nan}
    def run(**one):
        row = pd.DataFrame([{**base, **one}])
        return score_targets(row, weights, {"skill": skill, "pie": 100 - skill}, cost).iloc[0]
    w = {"need": run(need_score=1.0)["score"]}
    q = run(skill_pct=1.0, pie_pct=0.0)["quality_pct"]
    c = {k: run(**{f"{k}_score": 1.0})["cost_score"] for k in ("price", "tax", "move")
         if move_known or k != "move"}
    return w, q, c


@pytest.mark.parametrize("weights,skill,cost,move_known", [
    ({"need": 60, "quality": 30, "cost": 10}, 70, {"price": 33, "tax": 33, "move": 33}, True),
    ({"need": 0, "quality": 0, "cost": 0}, 0, {"price": 0, "tax": 0, "move": 0}, True),
    ({"need": 5, "quality": 0, "cost": 95}, 100, {"price": 0, "tax": 0, "move": 0}, True),
    ({"need": 40, "quality": 40, "cost": 20}, 55, {"price": 10, "tax": 30, "move": 60}, False),
    ({"need": 40, "quality": 40, "cost": 20}, 55, {"price": 0, "tax": 0, "move": 60}, False),
])
def test_weight_readouts_match_the_ranking(weights, skill, cost, move_known):
    used = ui.ranking_shares(weights, skill, cost, move_known)
    w, q, c = _implied_shares(weights, skill, cost, move_known)
    assert used["main"]["need"] == pytest.approx(w["need"])
    assert used["quality"]["skill"] == pytest.approx(q)
    for k, v in c.items():
        assert used["cost"][k] == pytest.approx(v), k
    assert sum(used["main"].values()) == pytest.approx(1)
    if move_known:
        assert sum(used["cost"].values()) == pytest.approx(1)
    else:      # no move data: the readout says so instead of showing a share
        assert "likely to move not used" in ui.cost_readout(used["cost"], False)


def test_weight_bar_shows_every_share():
    bar = ui.weight_bar({"need": 0.6, "quality": 0.3, "cost": 0.1})
    assert 'width:60.00%' in bar and 'width:30.00%' in bar and 'width:10.00%' in bar
    assert "Need fit <b>60%</b>" in bar and "Cost & availability <b>10%</b>" in bar
    even = ui.ranking_shares({"need": 0, "quality": 0, "cost": 0}, 50, {"price": 1,
                             "tax": 1, "move": 1})["main"]
    assert ui.weight_bar(even).count("<b>33%</b>") == 3


def test_families_table_keeps_every_value_and_escapes():
    view = pd.DataFrame({
        "Family": ["Shooting", "Creation <b>", "Size (bigs)"],
        "Status": ["Need", "Weaker than most (lower confidence)", "Not enough data"],
        "Situation": ["Some coverage, not enough minutes", "", ""],
        "Rank": ["25 of 30", "23 of 30", "10 of 30"],
        "Covered": ["86 / 96 mpg", "69 / 48 mpg", "74 / 48 mpg"],
        "Inside the family": ["Spot-up 75 · Movement 42", "", ""],
        "Who covers it": ["Jared McCain 28 (71) & co", "", ""],
        "Team stat (league rank)": ["3-point attempt rate 35.9% (29th)", "", ""]})
    h = ui.families_table(view)
    for c in view.columns:
        assert ui.esc(c) in h
    for v in view.drop(columns="Status").to_numpy().ravel():
        assert ui.esc(v) in h, v
    assert "Creation <b>" not in h and "Creation &lt;b&gt;" in h
    assert "&amp; co" in h
    assert '<span class="st need">Need</span>' in h
    assert ('<span class="st moderate">Weaker than most</span>'
            '<span class="lowc">lower confidence</span>') in h
    assert '<span class="st nodata">Not enough data</span>' in h
    assert h.count('class="num"') == 2 + 2 * len(view)        # two headers + two per row
    assert h.count("<tr>") == len(view) + 1
    assert ui.families_table(pd.DataFrame()) == ""


def test_families_table_on_real_coverage_view():
    """Every value of the app's own table survives, for every team that has coverage."""
    from src import trade_finder as tf
    for team in ("oklahoma-city-thunder", "portland-trail-blazers", "memphis-grizzlies"):
        try:
            cov = tf.coverage_table(team)
        except Exception:
            pytest.skip("no processed coverage data")
        for horizon in ("now", "full_health"):
            v = tf.coverage_view(cov, horizon, tf.team_stats_row(team))
            h = ui.families_table(v)
            for col in v.columns:
                for x in v[col]:
                    x = str(x).replace(ui.LOWER_CONF, "")
                    assert ui.esc(x) in h, (team, col, x)
            assert h.count("lower confidence") == v["Status"].str.endswith(
                ui.LOWER_CONF).sum()


def test_full_view_label_only_on_linked_cards():
    css = ui.css("oklahoma-city-thunder")
    assert "display:none;" in css.split(".ff .card .open {")[1].split("}")[0]
    assert ".ff a.cardlink .card .open { display:inline; }" in css


# --- h7z: pop-up header, Overview panels, trade-tab tables, legends ----------------------

def test_overview_panels_show_every_field_once_in_its_group():
    d = {"team": "Charlotte Hornets (5-15, seller)", "contract": "$10.9M this season",
         "tradable": "yes", "minutes": "19.4 mpg this season",
         "minutes_last": "28.4 mpg last season", "price": "several seconds <b>",
         "deal": "", "status": "no sign he's off the table", "tax": "saves $8.2M",
         "route": "salary matching: send A + B", "packages": "8 package(s) passing ...",
         "roster": "", "offense": "Spot-up spacer", "defense": "No standout activity"}
    h = ui.overview_panels(d, "Oklahoma City Thunder")
    groups = h.split("<section>")[1:]
    assert [g.split("<h4>")[1].split("</h4>")[0] for g in groups] == [
        "Player", "Acquisition cost", "Trade mechanics", "Scouting"]
    for k, v in d.items():
        if v and k != "minutes_last":
            assert h.count(ui.esc(v)) == 1, k
    assert "19.4 mpg this season (28.4 mpg last season)" in h
    assert "<dt>This package</dt>" not in h and "<dt>Roster</dt>" not in h   # empty: left out
    assert "<dt>Estimated price</dt>" in h
    assert "<dt>How Oklahoma City Thunder gets him</dt>" in h
    assert "several seconds &lt;b&gt;" in h


@pytest.mark.parametrize("txt,rows", [
    ("Isaiah Stewart 0 -> 19 (new); Steven Adams 13 -> 0 (leaves); Clint Capela 8 -> 4",
     [("Isaiah Stewart", 0, 19, "new"), ("Steven Adams", 13, 0, "leaves"),
      ("Clint Capela", 8, 4, "")]),
    ("Saddiq Bey 0 -> 30 (new; expanded role, up from 22); Herb Jones 16 -> 34",
     [("Saddiq Bey", 0, 30, "new; expanded role, up from 22"), ("Herb Jones", 16, 34, "")]),
    ("D'Angelo Russell Jr. 5 -> 0 (leaves)", [("D'Angelo Russell Jr.", 5, 0, "leaves")]),
])
def test_parse_minutes(txt, rows):
    got = ui.parse_minutes(txt)
    assert [(r["name"], r["now"], r["after"], r["tag"]) for r in got] == rows


def test_parse_coverage_handles_parentheses_in_family_names():
    got = ui.parse_coverage("Size (bigs) 74 -> 64 mpg (ok); Shooting 86 -> 108 mpg "
                            "(need -> ok); Point-of-attack D 46 -> 42 mpg (moderate)")
    assert [(r["family"], r["now"], r["after"], r["tier_now"], r["tier_after"])
            for r in got] == [("Size (bigs)", 74, 64, "ok", "ok"),
                              ("Shooting", 86, 108, "need", "ok"),
                              ("Point-of-attack D", 46, 42, "moderate", "moderate")]


def test_unparseable_text_falls_back_to_the_original():
    odd = "Somebody 12 -> 3 ish; Another line we don't know"
    assert ui.parse_minutes(odd) is None and ui.parse_coverage(odd) is None
    for f in (ui.minutes_table, ui.coverage_table):
        h = f(odd)
        assert "<table" not in h and "Somebody 12 → 3 ish" in h and "Another line" in h
    assert ui.minutes_table("") == "" and ui.coverage_table(float("nan")) == ""


def test_minute_changes_are_neutral_coverage_changes_are_coloured():
    m = ui.minutes_table("A 0 -> 10 (new); B 12 -> 0 (leaves); C 29 -> 34; "
                         "D 0 -> 20 (new; expanded role, up from 9)")
    assert ' up"' not in m and ' down"' not in m                   # no green/red on players
    assert ">+10<" in m and ">−12<" in m and ">+5<" in m
    assert ">New<" in m and ">Leaves<" in m and ">Expanded role, up from 9<" in m
    c = ui.coverage_table("Shooting 86 -> 108 mpg (need -> ok); Size (bigs) 74 -> 64 mpg "
                          "(ok -> moderate); Finishing 115 -> 120 mpg (ok)")
    assert '<td class="n d up">+22</td>' in c and '<td class="n d down">−10</td>' in c
    assert "▲ Need → Fine" in c and "▼ Fine → Weaker" in c
    assert '<span class="ttag">Fine</span>' in c


def test_every_change_string_in_the_data_parses_and_round_trips():
    import glob
    def back_m(rows):
        return "; ".join(f"{r['name']} {r['now']} -> {r['after']}"
                         + (f" ({r['tag']})" if r["tag"] else "") for r in rows)
    def back_c(rows):
        return "; ".join(f"{r['family']} {r['now']} -> {r['after']} mpg ("
                         + (r["tier_now"] if r["tier_now"] == r["tier_after"]
                            else f"{r['tier_now']} -> {r['tier_after']}") + ")" for r in rows)
    seen = 0
    for f in glob.glob("data/processed/*_2026-27.csv"):
        d = pd.read_csv(f, low_memory=False)
        for col, parse, back in (("minutes_change", ui.parse_minutes, back_m),
                                 ("seller_minutes", ui.parse_minutes, back_m),
                                 ("coverage_change", ui.parse_coverage, back_c),
                                 ("seller_change", ui.parse_coverage, back_c)):
            for v in d.get(col, pd.Series(dtype=object)):
                if isinstance(v, str) and v.strip():
                    rows = parse(v)
                    assert rows is not None and back(rows) == v, (f, col, v)
                    seen += 1
    if not seen:
        pytest.skip("no processed targets")


def _target_row(**kw):
    base = {"player_name": "A B", "nba_player_id": 1, "team_slug": "charlotte-hornets",
            "team_record": "5-15", "age": 33, "position": "SF", "cap_hit": 10.9e6,
            "role": "Spot-up spacer", "route": "salary matching",
            "send_out": "Jaylin Williams + Nikola Topic", "sweetener": "1 second",
            "plausibility": "Aggressive", "quality_pct": 0.64, "uses_keep": "Jaylin Williams",
            "price_tier": "3 several second-round picks",
            "loses": "Jaylin Williams (shooting)", "demand_other": 7,
            "other_note": "they'd have to cut a rotation player to fit the extra players"}
    return pd.Series({**base, **kw})


def test_profile_header_keeps_every_card_line():
    r = _target_row()
    h = ui.profile_header(r, "targets", {}, {"Spot-up shooter"}, "Charlotte Hornets")
    assert ui.card_details(r) in h                       # every deal line the card has
    for piece in ("A B", "Charlotte Hornets 5-15", "age 33", "SF", 'class="tag fit"',
                  "Quality 64%", "<dt>Salary</dt><dd>$10.9M</dd>",
                  "<dt>Estimated price</dt><dd>Several seconds</dd>",
                  "<dt>Picks in this package</dt><dd>+ a 2nd</dd>",
                  '<dd class="plaus aggr">Aggressive</dd>'):
        assert piece in h, piece
    card = ui.target_card(r, 1, {}, {"Spot-up shooter"})
    assert ui.card_details(r) in card                     # the grid card uses the same lines


def test_upside_header_keeps_pick_tags_reasons_and_bar():
    r = _target_row(draft_number=14, draft_year=2024, future_years_with_salary=1,
                    why="PIE 7.2 last season (29% of young players); minutes down",
                    upside_score=0.68, quality_pct=float("nan"))
    h = ui.profile_header(r, "upside", {}, set(), "Charlotte Hornets")
    for piece in ("#14 pick (2024)", "1 cheap yr left", "PIE 7.2 last season", "Upside 68%"):
        assert piece in h, piece


def test_roster_header_shows_the_tile_information():
    r = pd.Series({"player_name": "Shai G", "player_id": 5, "pos": "PG", "mpg": 34.2,
                   "pts": 32.0, "reb": 4.1, "ast": 5.0, "cap_hit": 40.8e6,
                   "through": "2030-31 (player option)", "keep": "Untouchable",
                   "roles_line": "Creation 97 · Connecting 77", "roles_note": "",
                   "injury": "Out, back ~2027-03-02"})
    h = ui.roster_profile(r, "oklahoma-city-thunder", "Oklahoma City Thunder", {},
                          "thru '31 PO")
    for piece in ("Shai G", "PG", "thru &#x27;31 PO", "<dd>$40.8M</dd>",
                  "<dd>2030-31 (player option)</dd>", "<dd>Untouchable</dd>",
                  "<dd>34.2 mpg</dd>", "32.0 pts · 4.1 reb · 5.0 ast",
                  "Creation 97 · Connecting 77", "Out, back Mar 2"):
        assert piece in h, piece
    two_way = ui.roster_profile(r.drop("cap_hit"), "oklahoma-city-thunder", "OKC", {}, "")
    assert "<dd>two-way</dd>" in two_way


def test_pct_legend_uses_the_bar_colours():
    leg = ui.pct_legend()
    for p in (0, 50, 100):
        assert f"{ui.pct_color(p)} {p}%" in leg
    assert "too few attempts" in leg


@pytest.mark.parametrize("heading,anchor", [
    ("What this is", "what-this-is"),
    ("How a team's targets are picked", "how-a-teams-targets-are-picked"),
    ('Big swings and "Could sell"', "big-swings-and-could-sell"),
    ("Data", "data")])
def test_anchor_id_matches_streamlit_headings(heading, anchor):
    assert ui.anchor_id(heading) == anchor
