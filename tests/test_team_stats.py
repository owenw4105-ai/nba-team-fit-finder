"""Team stats beside the needs (src/team_stats.py, h7d). Offline, synthetic payloads in
the shapes NBA.com sends."""
import numpy as np
import pandas as pd
import pytest

from src import team_stats as ts

ZONES = ["Restricted Area", "In The Paint (Non-RA)", "Mid-Range", "Left Corner 3",
         "Right Corner 3", "Above the Break 3", "Backcourt", "Corner 3"]


def shot_payload(rows, prefix=""):
    cols = ["TEAM_ID", "TEAM_NAME"] + [f"{prefix}{c}" for _ in ZONES
                                       for c in ("FGM", "FGA", "FG_PCT")]
    return {"resultSets": {"name": "ShotLocations", "headers": [
        {"name": "SHOT_CATEGORY", "columnsToSkip": 2, "columnSpan": 3, "columnNames": ZONES},
        {"name": "columns", "columnSpan": 1, "columnNames": cols}], "rowSet": rows}}


def shot_row(tid, name, rim=(20, 30), lc3=(5, 10), rc3=(5, 10), atb=(10, 30),
             other_fga=20):
    vals = {"Restricted Area": rim, "In The Paint (Non-RA)": (5, other_fga),
            "Mid-Range": (2, 5), "Left Corner 3": lc3, "Right Corner 3": rc3,
            "Above the Break 3": atb, "Backcourt": (0, 0),
            "Corner 3": (lc3[0] + rc3[0], lc3[1] + rc3[1])}
    row = [tid, name]
    for z in ZONES:
        m, a = vals[z]
        row += [m, a, m / a if a else None]
    return row


def dash(headers, rows):
    return {"resultSets": [{"name": "LeagueDashTeamStats", "headers": headers,
                            "rowSet": rows}]}


def test_parse_shot_locations_and_zone_stats():
    p = shot_payload([shot_row(1, "A"), shot_row(2, "B", rim=(15, 30), atb=(5, 10))])
    s = ts.parse_shot_locations(p)
    assert s.loc[0, "Restricted Area|FGA"] == 30 and s.loc[0, "Corner 3|FGM"] == 10
    z = ts.zone_stats(s).set_index("team_id")
    assert z.loc[1, "rim_fg_pct"] == pytest.approx(100 * 20 / 30)
    # FGA total leaves out the "Corner 3" summary zone: 30+20+5+10+10+30+0 = 105
    assert z.loc[1, "three_rate"] == pytest.approx(100 * 50 / 105)
    assert z.loc[1, "three_pct"] == pytest.approx(100 * 20 / 50)
    opp = ts.parse_shot_locations(shot_payload([shot_row(1, "A")], prefix="OPP_"))
    assert opp.loc[0, "Restricted Area|FGM"] == 20          # OPP_ prefix handled


def _raw():
    adv = dash(["TEAM_ID", "TEAM_NAME", "AST_PCT", "TM_TOV_PCT", "DREB_PCT"],
               [[1, "A", 0.65, 14.0, 0.72], [2, "B", 0.55, 12.0, 0.70]])
    ff = dash(["TEAM_ID", "TEAM_NAME", "OPP_TOV_PCT"], [[1, "A", 0.15], [2, "B", 0.13]])
    return {"advanced": adv, "four_factors": ff,
            "shots": shot_payload([shot_row(1, "A"), shot_row(2, "B", rim=(15, 30))]),
            "opp_shots": shot_payload([shot_row(1, "A", rim=(18, 30)),
                                       shot_row(2, "B", rim=(21, 30))], prefix="OPP_")}


def test_build_units_and_ranks():
    st = pd.DataFrame({"team_id": [1, 2], "team_slug": ["a", "b"]})
    t = ts.build(_raw(), st).set_index("team_slug")
    assert t.loc["a", "ast_pct"] == pytest.approx(65.0)        # fraction -> percent
    assert t.loc["a", "tov_pct"] == pytest.approx(14.0)        # already percent
    assert t.loc["a", "ast_pct_rank"] == 1 and t.loc["a", "tov_pct_rank"] == 2
    assert t.loc["a", "opp_rim_fg_pct"] == pytest.approx(60.0)
    assert t.loc["a", "opp_rim_fg_pct_rank"] == 1               # lower is better
    assert t.loc["b", "rim_fg_pct_rank"] == 2


def test_evidence_text_and_agreement():
    row = {"opp_rim_fg_pct": 68.12, "opp_rim_fg_pct_rank": 27}
    assert ts.evidence_text(row, "rim_protection") == "Opponents' FG% at the rim 68.1% (27th)"
    assert ts.evidence_text(row, "shooting") == "" and ts.evidence_text({}, "size") == ""
    teams = [f"t{i}" for i in range(10)]
    cov = pd.DataFrame({"team_slug": teams, "horizon": "now", "family": "rim_protection",
                        "coverage": np.arange(10.0),
                        "tier": ["need"] * 2 + ["ok"] * 8})
    stats = pd.DataFrame({"team_slug": teams, "opp_rim_fg_pct": 70 - np.arange(10.0),
                          "opp_rim_fg_pct_rank": np.arange(10, 0, -1)})
    ag = ts.agreement(cov, stats)
    r = ag[ag["family"] == "rim_protection"].iloc[0]
    assert r["agreement"] == 1.0 and r["needs"] == 2 and r["needs_avg_rank"] == 9.5


def test_every_family_has_evidence_and_stats_are_defined():
    from src.coverage import FAMILIES
    assert set(ts.EVIDENCE) == set(FAMILIES)
    assert all(s in ts.STATS for v in ts.EVIDENCE.values() for s in v)
    specs = ts.request_specs()
    assert set(specs) == set(ts.TABLES) and len(specs) == 4
    assert specs["opp_shots"][1]["measure_type_simple"] == "Opponent"


def test_from_raw_without_a_download_skips(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(ts, "RAW_DIR", tmp_path)
    ts.main(["--from-raw"])
    assert "skipped" in capsys.readouterr().out
