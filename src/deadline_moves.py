"""Who got traded at the 2025-26 deadline, and for what (analysis only, no network).

Joins the hand-checked deadline files (``data/manual/deadline_trades_2025-26.csv``, the
2025-26 salary files) to the NBA.com snapshot as of Feb 4, 2026 (``src.deadline_snapshot``)
and compares the players who moved with everyone who didn't. This is the evidence for the
"likelihood to be moved" and price rules: nothing here changes the app or the OKC model.

Outputs:

* ``data/processed/deadline_moves_2025-26.csv``: one row per player who had played by
  Feb 4, with his team's standing, age, minutes, salary, contract, and whether/where he
  was traded.
* ``data/processed/deadline_acquisitions_2025-26.csv``: one row per player a team actually
  received, with what that team gave up in the same deal.

Usage:  python -m src.deadline_moves
"""
from __future__ import annotations

import argparse

import pandas as pd

from src.data_ingestion import PROCESSED_DIR, PROJECT_ROOT
from src.spotrac_ingestion import match_key

SEASON = "2025-26"
MANUAL = PROJECT_ROOT / "data" / "manual"

# Team standing at the deadline. Same seller line as the upside list (<= .400).
CONTENDER_PCT = 0.600
SELLER_PCT = 0.400
# Minimum NBA cap hit in 2025-26 for players with 2+ years of service.
MINIMUM_CAP_HIT = 2_296_274
RECENT_DRAFTS = 4          # "recent high pick": drafted in the last 4 drafts ...
HIGH_PICK = 10             # ... in the top 10
REAL_ACQUISITION_MPG = 15  # a received player counts as a real acquisition at 15+ mpg


# --- labels (pure) --------------------------------------------------------------------------

def posture(win_pct: float) -> str:
    if win_pct >= CONTENDER_PCT:
        return "contender"
    if win_pct <= SELLER_PCT:
        return "seller"
    return "middle"


def age_band(age) -> str:
    if pd.isna(age):
        return "unknown"
    if age <= 23:
        return "23 and under"
    if age <= 27:
        return "24-27"
    if age <= 31:
        return "28-31"
    return "32+"


def minutes_band(mpg) -> str:
    if pd.isna(mpg) or mpg < 10:
        return "under 10 mpg"
    if mpg < 18:
        return "10-18 mpg"
    if mpg < 28:
        return "18-28 mpg"
    return "28+ mpg"


def salary_band(cap_hit) -> str:
    if pd.isna(cap_hit):
        return "two-way/unknown"
    if cap_hit <= MINIMUM_CAP_HIT:
        return "minimum"
    if cap_hit <= 10_000_000:
        return "up to $10M"
    if cap_hit <= 25_000_000:
        return "$10-25M"
    return "over $25M"


# --- loading --------------------------------------------------------------------------------

def _alias_map() -> dict[str, str]:
    path = MANUAL / "name_aliases.csv"
    if not path.exists():
        return {}
    al = pd.read_csv(path)
    return {match_key(a): match_key(b) for a, b in zip(al["spotrac_name"], al["nba_name"])}


def _key(names: pd.Series, alias: dict[str, str]) -> pd.Series:
    return names.map(match_key).map(lambda k: alias.get(k, k))


def load_inputs() -> dict[str, pd.DataFrame]:
    return {
        "trades": pd.read_csv(MANUAL / f"deadline_trades_{SEASON}.csv", dtype=str),
        "players": pd.read_csv(PROCESSED_DIR / f"deadline_players_{SEASON}.csv"),
        "teams": pd.read_csv(PROCESSED_DIR / f"deadline_teams_{SEASON}.csv"),
        "salaries": pd.read_csv(MANUAL / f"salaries_{SEASON}_spotrac.csv"),
        "supplement": pd.read_csv(MANUAL / f"salaries_{SEASON}_supplement.csv"),
        "next_salaries": pd.read_csv(PROCESSED_DIR / "salaries_2026-27.csv"),
        "index": pd.read_csv(PROCESSED_DIR / "player_index_2026-27.csv"),
    }


# --- build (pure, given frames) -------------------------------------------------------------

def first_moves(trades: pd.DataFrame) -> pd.DataFrame:
    """Each traded player's first trade in the window (Dieng moved three times)."""
    mv = trades[trades["asset_type"] == "player"].sort_values(["trade_date", "trade_id"])
    return mv.drop_duplicates("player_name", keep="first")


def player_table(f: dict[str, pd.DataFrame], alias: dict[str, str] | None = None
                 ) -> tuple[pd.DataFrame, list[str]]:
    alias = alias if alias is not None else {}
    p = f["players"].copy()
    p["_k"] = _key(p["player_name"], alias)

    moves = first_moves(f["trades"]).copy()
    moves["_k"] = _key(moves["player_name"], alias)
    no_stats = sorted(set(moves["_k"]) - set(p["_k"]))
    unmatched = moves.loc[moves["_k"].isin(no_stats), "player_name"].tolist()
    moves = moves[["_k", "trade_id", "trade_date", "from_team", "to_team",
                   "waived_after_trade"]]
    p = p.merge(moves, on="_k", how="left")
    p["traded"] = p["trade_id"].notna()
    # Team at the time of the decision: the team that traded him, else his listed team.
    p["deadline_team"] = p["from_team"].where(p["traded"], p["team"])

    teams = f["teams"].set_index("team")
    p["team_win_pct"] = p["deadline_team"].map(teams["win_pct"])
    p["team_posture"] = p["team_win_pct"].map(posture)

    sal = f["salaries"].assign(_k=lambda d: _key(d["player"], alias))
    sup = f["supplement"].assign(_k=lambda d: _key(d["player_name"], alias))
    cap = dict(zip(sal["_k"], sal["cap_hit_2025_26"]))
    cap.update({k: v for k, v in zip(sup["_k"], sup["cap_hit_2025_26"]) if pd.notna(v)})
    p["cap_hit_2025_26"] = p["_k"].map(cap)

    nxt = f["next_salaries"]
    nxt = nxt[(nxt["season"] == "2026-27") & (nxt["cap_hit"].fillna(0) > 0)
              & nxt["nba_player_id"].notna()]
    signed_next = set(nxt["nba_player_id"].astype("int64"))
    p["on_books_2026_27"] = p["player_id"].isin(signed_next)

    idx = f["index"].set_index("player_id")
    draft_year = p["player_id"].map(idx["draft_year"])
    draft_no = p["player_id"].map(idx["draft_number"])
    latest = int(SEASON[:4])        # 2025 draft is the most recent before 2025-26
    p["recent_high_pick"] = ((draft_year >= latest - RECENT_DRAFTS + 1)
                             & (draft_no <= HIGH_PICK)).fillna(False)

    p["team_minutes_rank"] = (p.groupby("deadline_team")["minutes"]
                              .rank(ascending=False, method="first").astype(int))
    p["age_band"] = p["age"].map(age_band)
    p["minutes_band"] = p["mpg"].map(minutes_band)
    p["salary_band"] = p["cap_hit_2025_26"].map(salary_band)
    cols = ["player_id", "player_name", "deadline_team", "team_posture", "team_win_pct",
            "age", "age_band", "games", "mpg", "minutes_band", "team_minutes_rank",
            "usg_pct", "ts_pct", "pie", "cap_hit_2025_26", "salary_band",
            "on_books_2026_27", "recent_high_pick", "traded", "trade_id", "trade_date",
            "to_team", "waived_after_trade"]
    return p[cols].sort_values(["traded", "mpg"], ascending=False).reset_index(drop=True), \
        unmatched


def acquisitions(trades: pd.DataFrame, table: pd.DataFrame) -> pd.DataFrame:
    """Every player a team received, with what that team sent out in the same deal."""
    t = trades.copy()
    stats = table.set_index("player_name")
    out = []
    for (tid, team), got in t[t["asset_type"] == "player"].groupby(["trade_id", "to_team"]):
        sent = t[(t["trade_id"] == tid) & (t["from_team"] == team)]
        sent_players = sent[sent["asset_type"] == "player"]["player_name"].tolist()
        for _, r in got.iterrows():
            name = r["player_name"]
            s = stats.loc[name] if name in stats.index else None
            out.append({
                "trade_id": tid, "trade_date": r["trade_date"], "acquiring_team": team,
                "from_team": r["from_team"], "player_name": name,
                "age": None if s is None else s["age"],
                "mpg": None if s is None else s["mpg"],
                "pie": None if s is None else s["pie"],
                "cap_hit_2025_26": None if s is None else s["cap_hit_2025_26"],
                "waived_after_trade": r["waived_after_trade"],
                "real_acquisition": (s is not None and r["waived_after_trade"] != "yes"
                                     and pd.notna(s["mpg"])
                                     and s["mpg"] >= REAL_ACQUISITION_MPG),
                "firsts_sent": int(((sent["asset_type"] == "pick")
                                    & (sent["pick_round"] == "1")).sum()),
                "seconds_sent": int(((sent["asset_type"] == "pick")
                                     & (sent["pick_round"] == "2")).sum()),
                "swaps_sent": int((sent["asset_type"] == "swap_rights").sum()),
                "cash_sent": bool((sent["asset_type"] == "cash").any()),
                "players_sent": "; ".join(sent_players),
                "n_players_received": len(got),
            })
    return pd.DataFrame(out)


def rate_table(table: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    g = table.groupby(by, observed=True)["traded"].agg(players="size", traded="sum")
    g["traded_pct"] = (100 * g["traded"] / g["players"]).round(1)
    return g.reset_index()


def build(f: dict[str, pd.DataFrame], alias: dict[str, str] | None = None
          ) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    table, unmatched = player_table(f, alias)
    acq = acquisitions(f["trades"], table)
    return table, acq, unmatched


def main(argv: list[str] | None = None) -> None:
    argparse.ArgumentParser(description=__doc__.split("\n")[0]).parse_args(argv)
    table, acq, unmatched = build(load_inputs(), _alias_map())
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(PROCESSED_DIR / f"deadline_moves_{SEASON}.csv", index=False)
    acq.to_csv(PROCESSED_DIR / f"deadline_acquisitions_{SEASON}.csv", index=False)
    print(f"Players with stats: {len(table)}   traded: {int(table['traded'].sum())}")
    if unmatched:
        print(f"Traded but no games by Feb 4 (left out): {', '.join(unmatched)}")
    for by in (["team_posture"], ["age_band"], ["minutes_band"], ["salary_band"],
               ["on_books_2026_27"], ["team_posture", "age_band"]):
        print()
        print(rate_table(table, by).to_string(index=False))
    real = acq[acq["real_acquisition"]]
    print(f"\nReal acquisitions (15+ mpg, kept): {len(real)}")
    print(real[["trade_id", "acquiring_team", "player_name", "age", "mpg", "firsts_sent",
                "seconds_sent", "players_sent"]].to_string(index=False))


if __name__ == "__main__":
    main()
