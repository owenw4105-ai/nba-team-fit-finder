"""Team stats beside each need (h7d): independent evidence, never an input to the needs.

The needs (``src.coverage``) come from players: role scores x expected minutes. This file
adds what the **team** actually produces or allows, so the app can show, next to
"Rim protection: need", that opponents shoot 68% at the rim against them (27th). The two
can disagree for good reasons (scheme, other players, schedule). A disagreement is
something to look at, not a reason to change a threshold. Team stats never feed into the
needs, and the 2025-26 backtest is not rerun with them (Owen + ChatGPT, 2026-12-07).

Four requests to NBA.com per season (approved by Owen 2026-12-07), this season only:

* ``advanced``: ``LeagueDashTeamStats`` (Advanced): assist rate, turnover rate, DRB%.
* ``four_factors``: ``LeagueDashTeamStats`` (Four Factors): opponents' turnover rate.
* ``shots``: ``LeagueDashTeamShotLocations`` (Base, by zone): FG% in the restricted area,
  3-point attempt rate and 3P%.
* ``opp_shots``: the same, Opponent: opponents' FG% in the restricted area and their
  3-point attempt rate.

Raw responses go in ``data/raw/<season>/team_stats/<date>/`` (never overwritten); the
processed file is ``data/processed/team_stats_<season>.csv``, one row per team with each
stat and its league rank (1 = best for the team).

Usage:  python -m src.team_stats             4 requests, then build
        python -m src.team_stats --from-raw  rebuild from the newest download (no network)
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import date, datetime, timezone
from importlib.metadata import version as _pkg_version
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_ingestion import PROCESSED_DIR, PROJECT_ROOT, RAW_DIR, SOURCE_LABEL, \
    _call_with_retries, to_percent_points

SEASON = "2026-27"
SEASON_TYPE = "Regular Season"
TABLES = ["advanced", "four_factors", "shots", "opp_shots"]
MANIFEST = "manifest.json"
THREE_ZONES = ("Left Corner 3", "Right Corner 3", "Above the Break 3")
RIM_ZONE = "Restricted Area"

# stat -> (label, format, higher is better for the team)
STATS = {
    "ast_pct": ("Assist rate", "{:.1f}%", True),
    "tov_pct": ("Turnover rate", "{:.1f}%", False),
    "dreb_pct": ("Defensive rebound %", "{:.1f}%", True),
    "opp_tov_pct": ("Turnovers forced", "{:.1f}%", True),
    "rim_fg_pct": ("FG% at the rim", "{:.1f}%", True),
    "three_rate": ("3-point attempt rate", "{:.1f}%", True),
    "three_pct": ("3P%", "{:.1f}%", True),
    "opp_rim_fg_pct": ("Opponents' FG% at the rim", "{:.1f}%", False),
    "opp_three_rate": ("Opponents' 3-point attempt rate", "{:.1f}%", False),
}
# role family -> the team stats shown beside it
EVIDENCE = {
    "creation": ["ast_pct", "tov_pct"],
    "shooting": ["three_rate", "three_pct"],
    "finishing": ["rim_fg_pct"],
    "point_of_attack": ["opp_tov_pct"],
    "perimeter_d": ["opp_three_rate", "opp_tov_pct"],
    "rim_protection": ["opp_rim_fg_pct"],
    "size": ["dreb_pct"],
}


# --- fetch (network) ------------------------------------------------------------------------

def request_specs(season: str = SEASON, timeout: int = 60) -> dict[str, tuple[type, dict]]:
    from nba_api.stats.endpoints import leaguedashteamshotlocations, leaguedashteamstats
    base = {"season": season, "season_type_all_star": SEASON_TYPE, "timeout": timeout}
    return {
        "advanced": (leaguedashteamstats.LeagueDashTeamStats,
                     {**base, "measure_type_detailed_defense": "Advanced",
                      "per_mode_detailed": "PerGame"}),
        "four_factors": (leaguedashteamstats.LeagueDashTeamStats,
                         {**base, "measure_type_detailed_defense": "Four Factors",
                          "per_mode_detailed": "PerGame"}),
        "shots": (leaguedashteamshotlocations.LeagueDashTeamShotLocations,
                  {**base, "measure_type_simple": "Base", "distance_range": "By Zone",
                   "per_mode_detailed": "Totals"}),
        "opp_shots": (leaguedashteamshotlocations.LeagueDashTeamShotLocations,
                      {**base, "measure_type_simple": "Opponent", "distance_range": "By Zone",
                       "per_mode_detailed": "Totals"}),
    }


def raw_folder(season: str, stamp: str) -> Path:
    return RAW_DIR / season / "team_stats" / stamp


def fetch_raw(season: str = SEASON, timeout: int = 60, pause: float = 1.0,
              today: str | None = None) -> Path:
    """Download all four; save the responses exactly as sent. Nothing is written unless
    all four arrive. Shot-location tables are parsed from the saved JSON (their two-row
    headers), so only the JSON is kept for them."""
    stamp = today or date.today().isoformat()
    retrieved_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    bodies, details = {}, {}
    for i, (name, (cls, kw)) in enumerate(request_specs(season, timeout).items()):
        if i:
            time.sleep(pause)
        print(f"Fetching team {name} ({season}, {SEASON_TYPE})...")
        ep = _call_with_retries(lambda cls=cls, kw=kw: cls(**kw), name)
        bodies[name] = ep.nba_response.get_response()
        details[name] = {"endpoint": ep.endpoint, "parameters": dict(ep.parameters)}
        print("  received")
    folder, n = raw_folder(season, stamp), 1
    while folder.exists():
        n += 1
        folder = raw_folder(season, f"{stamp}_{n}")
    folder.mkdir(parents=True)
    for name, body in bodies.items():
        (folder / f"{name}.response.json").write_text(body, encoding="utf-8")
    (folder / MANIFEST).write_text(json.dumps({
        "retrieved_at": retrieved_at, "retrieved_date": stamp, "season": season,
        "season_type": SEASON_TYPE, "source": SOURCE_LABEL,
        "nba_api_version": _pkg_version("nba_api"), "tables": details}, indent=2),
        encoding="utf-8")
    print(f"Saved raw download to {folder.relative_to(PROJECT_ROOT)}")
    return folder


def latest_raw_folder(season: str = SEASON) -> Path | None:
    base = RAW_DIR / season / "team_stats"
    done = sorted(p for p in base.glob("*") if (p / MANIFEST).exists()) if base.exists() else []
    return done[-1] if done else None


# --- parse ----------------------------------------------------------------------------------

def parse_dash(payload: dict) -> pd.DataFrame:
    """A LeagueDashTeamStats response -> its first table."""
    rs = payload["resultSets"]
    rs = rs[0] if isinstance(rs, list) else rs
    return pd.DataFrame(rs["rowSet"], columns=rs["headers"])


def parse_shot_locations(payload: dict) -> pd.DataFrame:
    """A LeagueDashTeamShotLocations response (two header rows: zones over
    FGM / FGA / FG_PCT) -> one row per team with ``<zone>|FGM`` and ``<zone>|FGA``."""
    rs = payload["resultSets"]
    rs = rs[0] if isinstance(rs, list) else rs
    zones_h, cols_h = rs["headers"][0], rs["headers"][-1]
    skip = int(zones_h.get("columnsToSkip", 2))
    span = int(zones_h.get("columnSpan", 3))
    cols = list(cols_h["columnNames"])
    rows = []
    for r in rs["rowSet"]:
        out = {"team_id": int(r[0]), "team_name": r[1]}
        for z, zone in enumerate(zones_h["columnNames"]):
            start = skip + z * span
            block = dict(zip(cols[start:start + span], r[start:start + span]))
            for key, val in block.items():
                k = key.replace("OPP_", "")
                if k in ("FGM", "FGA"):
                    out[f"{zone}|{k}"] = val
        rows.append(out)
    return pd.DataFrame(rows)


def zone_stats(shots: pd.DataFrame, prefix: str = "") -> pd.DataFrame:
    """Rim FG%, 3-point attempt rate and 3P% (percent points) from a parsed shot table."""
    num = lambda c: pd.to_numeric(shots.get(c), errors="coerce")  # noqa: E731
    zones = sorted({c.split("|")[0] for c in shots.columns if "|" in c})
    fga_all = sum(num(f"{z}|FGA").fillna(0) for z in zones if z != "Corner 3")
    fg3a = sum(num(f"{z}|FGA").fillna(0) for z in THREE_ZONES if z in zones)
    fg3m = sum(num(f"{z}|FGM").fillna(0) for z in THREE_ZONES if z in zones)
    out = pd.DataFrame({"team_id": shots["team_id"]})
    out[f"{prefix}rim_fg_pct"] = 100 * num(f"{RIM_ZONE}|FGM") / num(f"{RIM_ZONE}|FGA")
    out[f"{prefix}three_rate"] = 100 * fg3a / fga_all.where(fga_all > 0)
    out[f"{prefix}three_pct"] = 100 * fg3m / fg3a.where(fg3a > 0)
    return out


def build(raw: dict[str, dict], standings: pd.DataFrame) -> pd.DataFrame:
    """One row per team: each stat, its league rank (1 = best for the team) and slug."""
    adv, ff = parse_dash(raw["advanced"]), parse_dash(raw["four_factors"])
    t = pd.DataFrame({"team_id": adv["TEAM_ID"].astype(int),
                      "ast_pct": to_percent_points(adv["AST_PCT"]),
                      "tov_pct": to_percent_points(adv["TM_TOV_PCT"]),
                      "dreb_pct": to_percent_points(adv["DREB_PCT"])})
    t = t.merge(pd.DataFrame({"team_id": ff["TEAM_ID"].astype(int),
                              "opp_tov_pct": to_percent_points(ff["OPP_TOV_PCT"])}),
                on="team_id", how="left")
    own = zone_stats(parse_shot_locations(raw["shots"]))
    opp = zone_stats(parse_shot_locations(raw["opp_shots"]), "opp_")
    t = t.merge(own, on="team_id", how="left").merge(
        opp[["team_id", "opp_rim_fg_pct", "opp_three_rate"]], on="team_id", how="left")
    slugs = standings.drop_duplicates("team_id").set_index("team_id")["team_slug"]
    t.insert(0, "team_slug", t["team_id"].map(slugs))
    for s, (_, _, higher) in STATS.items():
        t[f"{s}_rank"] = t[s].rank(ascending=not higher, method="min")
    return t.sort_values("team_slug").reset_index(drop=True)


def output_path(season: str = SEASON) -> Path:
    return PROCESSED_DIR / f"team_stats_{season}.csv"


# --- evidence beside the needs, and the agreement check ------------------------------------

def _ordinal(n) -> str:
    n = int(n)
    suf = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suf}"


def evidence_text(row: pd.Series | dict, family: str) -> str:
    """'Opponents' FG% at the rim 66.1% (25th)' for one team and family."""
    parts = []
    for s in EVIDENCE.get(family, []):
        v, rk = row.get(s), row.get(f"{s}_rank")
        if v is None or pd.isna(v) or rk is None or pd.isna(rk):
            continue
        label, fmt, _ = STATS[s]
        parts.append(f"{label} {fmt.format(v)} ({_ordinal(rk)})")
    return "; ".join(parts)


def agreement(cov: pd.DataFrame, ts: pd.DataFrame, horizon: str = "now") -> pd.DataFrame:
    """Per family and stat: rank correlation across the 30 teams between coverage and the
    team stat, signed so that positive = they agree (more coverage, better team number),
    and the average league rank on that stat of the teams flagged as a need."""
    c = cov[cov["horizon"] == horizon]
    rows = []
    for fam, stats in EVIDENCE.items():
        g = c[c["family"] == fam].merge(ts, on="team_slug", how="inner")
        if len(g) < 5:
            continue
        for s in stats:
            higher = STATS[s][2]
            r = g["coverage"].rank().corr(g[s].rank())
            need = g[g["tier"] == "need"]
            rows.append({"family": fam, "stat": STATS[s][0], "teams": len(g),
                         "agreement": round(float(r if higher else -r), 2),
                         "needs": len(need),
                         "needs_avg_rank": (round(float(need[f"{s}_rank"].mean()), 1)
                                            if len(need) else np.nan)})
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--season", default=SEASON)
    ap.add_argument("--from-raw", action="store_true", help="no network: newest download")
    ap.add_argument("--timeout", type=int, default=60)
    args = ap.parse_args(argv)
    if args.from_raw:
        folder = latest_raw_folder(args.season)
        if folder is None:
            print("No team-stats download yet (python -m src.team_stats); skipped.")
            return
    else:
        try:
            folder = fetch_raw(args.season, args.timeout)
        except RuntimeError as err:
            raise SystemExit(f"\nDownload failed, nothing was saved: {err}")
    raw = {t: json.loads((folder / f"{t}.response.json").read_text()) for t in TABLES}
    standings = pd.read_csv(PROCESSED_DIR / f"standings_{args.season}.csv")
    ts = build(raw, standings)
    if ts["team_slug"].isna().any():
        raise SystemExit("Some team ids didn't match the standings file; nothing written.")
    ts.to_csv(output_path(args.season), index=False)
    print(f"Wrote {len(ts)} teams to {output_path(args.season).relative_to(PROJECT_ROOT)}")
    cov_path = PROCESSED_DIR / f"coverage_{args.season}.csv"
    if cov_path.exists():
        ag = agreement(pd.read_csv(cov_path), ts)
        print("\nDo team stats agree with role coverage? (rank correlation across teams, "
              "+1 = fully agree, 0 = unrelated; never used to change the needs)")
        print(ag.to_string(index=False))


if __name__ == "__main__":
    main()
