"""Spotrac saved-page parser (src/spotrac_ingestion.py). Uses a small synthetic page with
the same structure as a real Spotrac "yearly" page; no network, no real page needed."""
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from src.cap_config import cap_year
from src.cap_rules import luxury_tax
from src.data_ingestion import PROCESSED_DIR
from src.spotrac_ingestion import (SpotracParseError, build, import_pages, match_nba_ids,
                                   parse_team_page, validate_team_page)


def _season_cell(export, text, cls="", tag=""):
    tag_html = f"<span class='yv-tag'>{tag}</span>" if tag else ""
    return (f'<td class="text-end contract yv-season {cls}" data-export="{export}">'
            f'<a href="javascript:void(0)"><span class="yv-v"><span class="yv-amt">{text}'
            f'</span>{tag_html}</span></a></td>')


def _player(name, pid, pos, age, restr, seasons):
    cells = "".join(_season_cell(*s) for s in seasons)
    return (f'<tr><td data-export="{name}"><a href="https://www.spotrac.com/nba/player/_/id/'
            f'{pid}/x" class="link cap-player-name">{name}</a></td>'
            f'<td>{pos}</td><td>{age}</td><td class="yv-restrict" data-export="{restr}">-</td>'
            f'<td class="yv-extcol" data-export="">-</td>{cells}</tr>')


HEAD = ("<tr><th>{label}</th><th>Pos</th><th>Age</th><th>Trade Restr.</th><th>Ext. Elig.</th>"
        "<th>2026-27</th><th>2027-28</th></tr>")


def page(active_total="$13,000,000", header="Player (3 + 1 TW)"):
    active = "".join([
        _player("Alpha One", 11, "SF", 25, "", [("10000000", "$10,000,000"),
                                               ("11000000", "$11,000,000", "is-status yv-st yv-st-club", "TO")]),
        _player("Beta Two", 22, "PG", 22, "Can&#x27;t trade until Dec 15, 2026",
                [("3000000", "$3,000,000"), ("", "UFA", "is-status yv-st yv-st-ufa")]),
        _player("Gamma Three", 33, "C", 20, "", [("", "Two-Way"), ("", "")]),
        _player("Eps Five", 55, "PF", 27, "", [("", "$0NG", "is-status yv-st yv-st-non-guaranteed"),
                                              ("", "")]),
    ])
    dead = _player("Delta Four", 44, "SG", "", "", [("500000", "$500,000"), ("", "")])
    totals = ("<table id=\"yearly_totals\">"
              "<tr><td>Salary Cap</td><td></td><td></td><td>2026-27</td><td>2027-28</td></tr>"
              f"<tr><td>Active Roster</td><td></td><td></td><td>{active_total}</td><td>$11,000,000</td></tr>"
              "<tr><td>Dead Cap</td><td></td><td></td><td>$500,000</td><td></td></tr>"
              "<tr><td>Total Cap Allocations</td><td></td><td></td><td>$13,500,000</td><td></td></tr>"
              "<tr><td>Luxury Tax</td><td></td><td></td><td>2026-27</td><td>2027-28</td></tr>"
              "<tr><td>Tax Salaries</td><td></td><td></td><td>$13,500,000</td><td></td></tr>"
              "<tr><td>Est. Tax Bill</td><td></td><td></td><td></td><td></td></tr>"
              "<tr><td>Aprons</td><td></td><td></td><td>2026-27</td><td>2027-28</td></tr>"
              "<tr><td>Apron Salaries</td><td></td><td></td><td>$13,500,000</td><td></td></tr>"
              "</table>")
    return ('<html><head><link rel="canonical" href="https://www.spotrac.com/nba/test-team/yearly" />'
            f'</head><body><table id="table_active">{HEAD.format(label=header)}{active}</table>'
            f'<table id="table_dead">{HEAD.format(label="Player (1)")}{dead}</table>'
            f'{totals}</body></html>')


def test_parse_rows_and_status():
    p = parse_team_page(page())
    assert p.team_slug == "test-team"
    assert p.seasons == ["2026-27", "2027-28"]
    assert p.header_counts == (3, 1)
    r = p.rows.set_index(["player_name", "season"])
    assert r.loc[("Alpha One", "2026-27"), "cap_hit"] == 10_000_000
    assert r.loc[("Alpha One", "2027-28"), "status"] == "team_option"
    assert r.loc[("Beta Two", "2027-28"), "status"] == "ufa"
    assert pd.isna(r.loc[("Beta Two", "2027-28"), "cap_hit"])
    assert r.loc[("Beta Two", "2026-27"), "trade_restriction"] == "Can't trade until Dec 15, 2026"
    assert r.loc[("Gamma Three", "2026-27"), "status"] == "two_way"
    assert r.loc[("Delta Four", "2026-27"), "section"] == "dead"
    assert int(r.loc[("Alpha One", "2026-27"), "spotrac_id"]) == 11
    # non-guaranteed $0 rows (Spotrac shows "$0NG") count as roster players with a $0 hit
    assert r.loc[("Eps Five", "2026-27"), "status"] == "non_guaranteed"
    assert r.loc[("Eps Five", "2026-27"), "cap_hit"] == 0


def test_totals_read_from_their_own_header_columns():
    t = parse_team_page(page()).totals
    assert t["active_roster"] == 13_000_000
    assert t["dead_cap"] == 500_000
    assert t["tax_salaries"] == 13_500_000
    assert t["est_tax_bill"] is None


def test_validate_passes_when_rows_add_up():
    assert validate_team_page(parse_team_page(page()), "2026-27") == []


def test_validate_catches_total_mismatch_and_bad_counts():
    probs = validate_team_page(parse_team_page(page(active_total="$14,000,000")), "2026-27")
    assert any("active rows add up to $13,000,000" in p for p in probs)
    probs = validate_team_page(parse_team_page(page(header="Player (4 + 1 TW)")), "2026-27")
    assert any("3 standard + 1 two-way" in p for p in probs)


def test_not_a_team_page():
    with pytest.raises(SpotracParseError):
        parse_team_page("<html><body>nothing</body></html>")


def test_page_without_tables_says_how_to_save():
    html = '<link rel="canonical" href="https://www.spotrac.com/nba/x/yearly" />'
    with pytest.raises(SpotracParseError, match="HTML Only"):
        parse_team_page(html)


def test_id_matching_never_guesses():
    rows = parse_team_page(page()).rows
    people = pd.DataFrame({"player_id": [1, 2, 3],
                           "player_name": ["Alpha One", "Beta Two", "Beta Two"]})
    ids, problems = match_nba_ids(rows, people)
    got = dict(zip(rows["player_name"], ids))
    assert got["Alpha One"] == 1
    assert pd.isna(got["Beta Two"])
    assert any("Beta Two" in p and "2 players" in p for p in problems)
    assert any("Gamma Three" in p and "no match" in p for p in problems)
    assert not any("Delta Four" in p for p in problems)   # dead money isn't reported
    idmap = pd.DataFrame({"spotrac_id": [22], "nba_player_id": [2]})
    ids, _ = match_nba_ids(rows, people, idmap)
    assert dict(zip(rows["player_name"], ids))["Beta Two"] == 2


def test_import_copies_bytes_and_build_writes_tables(tmp_path):
    src = tmp_path / "Saved Page.html"
    src.write_text(page(), encoding="utf-8")
    folder = import_pages([src], raw_root=tmp_path / "raw", today=date(2026, 12, 6))
    saved = folder / "test-team.html"
    assert saved.read_bytes() == src.read_bytes()
    assert (folder / "manifest.json").exists()
    people = pd.DataFrame({"player_id": [1], "player_name": ["Alpha One"]})
    salaries, team_cap, unmatched = build(folder, "2026-27", people)
    assert team_cap.loc[0, "standard_players"] == 3
    assert team_cap.loc[0, "two_way_players"] == 1
    assert team_cap.loc[0, "tax_salaries"] == 13_500_000
    assert len(unmatched) == 3


def test_build_stops_on_failed_check(tmp_path):
    src = tmp_path / "p.html"
    src.write_text(page(active_total="$1"), encoding="utf-8")
    folder = import_pages([src], raw_root=tmp_path / "raw", today=date(2026, 12, 6))
    with pytest.raises(SpotracParseError, match="failed checks"):
        build(folder, "2026-27", pd.DataFrame(columns=["player_id", "player_name"]))


# --- real data (only once Owen has run the build) --------------------------------------------

TEAM_CAP = PROCESSED_DIR / "team_cap_2026-27.csv"


@pytest.mark.skipif(not TEAM_CAP.exists(), reason="run: python -m src.spotrac_ingestion --build")
def test_real_tax_bills_match_spotrac():
    cy = cap_year("2026-27")
    tc = pd.read_csv(TEAM_CAP).dropna(subset=["est_tax_bill"])
    assert len(tc)
    for _, r in tc.iterrows():
        # The file doesn't say who is a repeater: accept either rate table.
        options = [luxury_tax(r["tax_salaries"], cy, repeater=rep) for rep in (False, True)]
        assert min(abs(o - r["est_tax_bill"]) for o in options) <= 1, r["team_slug"]


# --- name matching -------------------------------------------------------------------------

from src.spotrac_ingestion import match_key  # noqa: E402


@pytest.mark.parametrize("a,b", [
    ("C.J. McCollum", "CJ McCollum"), ("P.J. Washington", "PJ Washington"),
    ("G.G. Jackson", "GG Jackson"), ("Jae’Sean Tate", "Jae'Sean Tate"),
    ("Bogoljub Marković", "Bogoljub Markovic"),
])
def test_match_key_equivalent_spellings(a, b):
    assert match_key(a) == match_key(b)


def test_match_key_keeps_different_players_apart():
    assert match_key("Jalen Williams") != match_key("Jaylin Williams")
    assert match_key("A.J. Green") != match_key("AJ Johnson")


def test_aliases_resolve_nicknames():
    rows = pd.DataFrame({"player_name": ["Herb Jones"], "spotrac_id": pd.array([1], "Int64"),
                         "section": ["active"], "team_slug": ["nop"]})
    people = pd.DataFrame({"player_id": [1630529], "player_name": ["Herbert Jones"]})
    ids, probs = match_nba_ids(rows, people)
    assert pd.isna(ids.iloc[0]) and probs
    aliases = pd.DataFrame({"spotrac_name": ["Herb Jones"], "nba_name": ["Herbert Jones"]})
    ids, probs = match_nba_ids(rows, people, aliases=aliases)
    assert ids.iloc[0] == 1630529 and not probs
