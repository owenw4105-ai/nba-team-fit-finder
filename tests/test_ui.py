"""App look and feel (src/ui.py): labels and HTML pieces. No network."""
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


def test_needs_block_dedupes_checklist_and_caps_rows():
    n = pd.DataFrame({
        "horizon": ["now"] * 3, "kind": ["vacated minutes", "checklist", "vacated minutes"],
        "need": ["Rim protector (blocks + 2PT contests)", "rim_protector", "Stretch big"],
        "minutes": [29.0, float("nan"), 29.0], "short_term_only": [True, False, True],
        "from_players": ["Chet", "", "Chet"], "reason": ["", "top 9 has 0 of 1", ""]})
    h = ui.needs_block(n, top=6)
    assert h.count("Rim protector") == 1 and "Stretch big" in h and "until back" in h
