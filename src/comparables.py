"""Trade packages shaped like real deadline deals, and the pricing test behind that choice.

Inputs (no network): ``data/manual/deadline_trades_<last>.csv`` (every asset in every
2025-26 deadline trade), ``deadline_moves_<last>.csv`` (traded players' age, minutes,
salary, PIE, team posture on Feb 4) and ``pick_values_<season>.csv`` (every team's picks).

**What we tried first and dropped as the price engine (step g1).** Pricing a target from
the most similar players traded last deadline ("comparables"): each past acquisition's
price in pick points (the 0-100 scale of ``src.pick_values``) and a nearest-neighbour
estimate. Leave-one-trade-out backtest (``python -m src.comparables``): rank correlation
about 0.25, and a bigger average miss than guessing the typical price every time. Most
deals cost almost nothing beyond salary matching; a few cost firsts; stats didn't tell
them apart. ``past_prices`` / ``price_targets`` / ``backtest`` stay here as the record.

**What packages use instead.** Deal *shapes* from last deadline (side that paid):
nothing or cash 43%, one second 30%, two or more seconds 13%, a first 13%.

1. The salary-matching players come from ``src.availability`` (now preferring
   lower-minute, shorter-contract players when several packages are legal).
2. The sweetener follows the player's price tier and whether players go back
   (``sweetener_for``): nothing, one second or a first; often nothing at all.
3. It's filled with the buyer's own picks: its cheapest tradable seconds (far-future ones
   first) or its cheapest tradable first; picks it may not get (< 50%) and firsts the
   Stepien rule blocks are never used. If it doesn't have them, the package says so.
4. Each package gets its shape ("1 player + 1 second"), how many of last deadline's deals
   had that shape with examples (structure, not a claim the players are worth the same),
   and a plausibility label: Conventional / Aggressive / Stretch (a rule of thumb, not a
   probability).
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from src.availability import TIER_ASSET, TIER_FIRST, TIER_MINIMUM, TIER_SECONDS, TIER_SEVERAL
from src.pick_values import DISCOUNT, slot_value
from src.ui import TEAM_COLORS

DEADLINE_YEAR = 2026                    # last deadline's draft year (Feb 2026)
FIRST_AVG = float(np.mean(slot_value(np.arange(1, 31))))      # ~33: an average first
SECOND_AVG = float(np.mean(slot_value(np.arange(31, 61))))     # ~3.8: an average second
PROTECTED = 0.6                         # a protected first keeps this share of its value
SWAP = 0.25                             # swap rights, as a share of a first
CASH_POINTS = 0.5
DRAFT_RIGHTS = 1.0
K = 10                                  # comparables used for the price (best in the backtest)
WEIGHTS = {"mpg": 1.0, "pie": 1.0, "cap": 1.0, "age": 0.5}
POSTURE_GAP = 0.5                       # added distance when the seller's spot differs
POSTURE_NAMES = {"contender": "buyer"}  # last deadline's word for this season's "buyer"
QUALITY = [(0.8, "good"), (1.4, "fair")]   # mean distance of the top 3; above -> rough
# how much the comparables count against the tier's usual price (step c6), by how close
# they are; the rest is the tier price. Thin evidence -> lean on the tier.
# The backtest (``python -m src.comparables``) found comparables alone predict last
# deadline's prices only loosely, so they never get more than half the say.
TRUST = {"good": 0.5, "fair": 0.35, "rough": 0.2}
TIER_POINTS = {TIER_MINIMUM: 0.5, TIER_SECONDS: 5.0, TIER_SEVERAL: 11.0, TIER_FIRST: 25.0,
               TIER_ASSET: 45.0}
ABBR = {slug: v[0] for slug, v in TEAM_COLORS.items()}


# --- past prices ---------------------------------------------------------------------------
def first_value(original, years_out: int, ranks: dict[str, int]) -> float:
    """A past first, before protections and the yearly discount. The original team's
    league rank at the deadline sets the slot for that June's pick; the next year is half
    way to an average first; later years are an average first."""
    rank = ranks.get(original) if isinstance(original, str) else None
    if rank is None or years_out > 1:
        return FIRST_AVG
    by_record = float(slot_value(31 - rank))
    return by_record if years_out == 0 else (by_record + FIRST_AVG) / 2


def asset_points(r: pd.Series, ranks: dict[str, int] | None = None) -> float:
    """Pick points for one row of the trades file (not players)."""
    kind = r["asset_type"]
    if kind == "cash":
        return CASH_POINTS
    if kind == "draft_rights":
        return DRAFT_RIGHTS
    if kind not in ("pick", "swap_rights"):
        return 0.0
    year = r.get("pick_year")
    years_out = max(0, int(year) - DEADLINE_YEAR) if pd.notna(year) else 2
    disc = DISCOUNT ** years_out
    note = str(r.get("pick_protections") or "").lower()
    if kind == "swap_rights" or "swap" in note:
        return SWAP * FIRST_AVG * disc
    if r.get("pick_round") == 1:
        base = first_value(r.get("pick_original_team"), years_out, ranks or {})
        return base * disc * (PROTECTED if "protected" in note else 1.0)
    return SECOND_AVG * disc


def pick_label(r: pd.Series) -> str:
    if r["asset_type"] == "cash":
        return "cash"
    if r["asset_type"] == "draft_rights":
        return "draft rights"
    if r["asset_type"] == "swap_rights" or "swap" in str(r.get("pick_protections") or ""):
        return "swap"
    rnd = "1st" if r.get("pick_round") == 1 else "2nd"
    year = int(r["pick_year"]) if pd.notna(r.get("pick_year")) else ""
    return f"{year} {rnd}".strip()


def past_prices(trades: pd.DataFrame, moves: pd.DataFrame,
                deadline_teams: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per player acquired at last deadline (with stats): what it cost in points.

    A team's net points in a trade are split across the players it received by
    minutes x sqrt(salary in $M + 1), so the main piece carries most of the price (Jaren
    Jackson Jr., not Jock Landale). Players who only came back as the other half of a deal
    (the team that received them was selling a priced player in the same trade) are dropped:
    Kyle Anderson was what Memphis took back for Jackson, not something Memphis bought."""
    ranks = ({} if deadline_teams is None else
             dict(zip(deadline_teams["team"], deadline_teams["league_rank"].astype(int))))
    t = trades.copy()
    t["points"] = t.apply(lambda r: asset_points(r, ranks), axis=1)
    stats = moves[moves["traded"]].drop_duplicates("player_name").set_index("player_name")
    rows = []
    for tid, g in t.groupby("trade_id"):
        for team in g["to_team"].unique():
            got = g[(g["to_team"] == team) & (g["asset_type"] == "player")]
            got = got[got["player_name"].isin(stats.index)]
            if got.empty:
                continue
            sent = g[g["from_team"] == team]
            back = g[(g["to_team"] == team) & (g["asset_type"] != "player")]
            net = sent["points"].sum() - back["points"].sum()
            s = stats.loc[got["player_name"]]
            weight = (s["mpg"].clip(lower=1.0)
                      * np.sqrt(s["cap_hit_2025_26"].fillna(0).clip(lower=0) / 1e6 + 1)).to_numpy()
            players_sent = sent.loc[sent["asset_type"] == "player", "player_name"].tolist()
            picks_sent = [pick_label(r) for _, r in sent.iterrows() if r["asset_type"] != "player"]
            for (_, r), w in zip(got.iterrows(), weight):
                p = stats.loc[r["player_name"]]
                rows.append({
                    "trade_id": tid, "player_name": r["player_name"], "buyer": team,
                    "seller": r["from_team"], "seller_posture": p["team_posture"],
                    "age": p["age"], "mpg": p["mpg"], "pie": p["pie"] * 100,   # as %
                    "cap_hit": p["cap_hit_2025_26"],
                    "price_points": round(float(net * w / weight.sum()), 2),
                    "trade_points": round(float(net), 2),
                    "players_sent": "; ".join(players_sent),
                    "picks_sent": " + ".join(picks_sent)})
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    # drop the take-back half: received by a team that sold a positively priced player in it
    main = out.loc[out.groupby(["trade_id", "buyer"])["price_points"].idxmax()]
    out["main_piece"] = out.set_index(["trade_id", "buyer"]).index.map(
        dict(zip(zip(main["trade_id"], main["buyer"]), main["player_name"])))
    sold = {(r.trade_id, r.seller) for r in out.itertuples() if r.price_points > 0}
    takeback = [(r.trade_id, r.buyer) in sold and r.price_points < 0 for r in out.itertuples()]
    return out[~pd.Series(takeback, index=out.index)].reset_index(drop=True)


def _picks_summary(picks: str) -> str:
    """'2026 1st + 2027 2nd + 2028 2nd' -> '1 first + 2 seconds'"""
    if not picks:
        return ""
    parts = picks.split(" + ")
    n1 = sum(p.endswith("1st") for p in parts)
    n2 = sum(p.endswith("2nd") for p in parts)
    other = [p for p in parts if not p.endswith(("1st", "2nd"))]
    out = []
    if n1:
        out.append(f"{n1} first" + ("s" if n1 > 1 else ""))
    if n2:
        out.append(f"{n2} second" + ("s" if n2 > 1 else ""))
    return " + ".join(out + sorted(set(other)))


def deal_text(r: pd.Series) -> str:
    """'Jose Alvarado to NYK for Dalen Terry + 2 seconds + cash'; a side piece in a bigger
    deal says so: 'Jock Landale to UTA (part of the Jaren Jackson Jr. deal)'."""
    if r.get("main_piece") and r["main_piece"] != r["player_name"] and r["trade_points"] > 0:
        return f"{r['player_name']} to {r['buyer']} (part of the {r['main_piece']} deal)"
    players = [p for p in r["players_sent"].split("; ") if p]
    who = " + ".join(players) if len(players) <= 2 else f"{len(players)} players"
    what = " + ".join(x for x in [who, _picks_summary(r["picks_sent"])] if x) or "nothing"
    return f"{r['player_name']} to {r['buyer']} for {what}"


# --- comparables ---------------------------------------------------------------------------
def _features(df: pd.DataFrame, mpg: str, pie: str, cap: str) -> pd.DataFrame:
    return pd.DataFrame({"mpg": df[mpg].astype(float), "pie": df[pie].astype(float),
                         "cap": np.log1p(df[cap].astype(float).clip(lower=0) / 1e6),
                         "age": df["age"].astype(float)}, index=df.index)


def target_features(a: pd.DataFrame) -> pd.DataFrame:
    """Minutes this season once he has 8+ games, else last season's."""
    mpg = a["mpg_now"].where(a["games_now"].fillna(0) >= 8, a["mpg_last"])
    df = a.assign(_mpg=mpg.fillna(a["mpg_now"]).fillna(0))
    return _features(df, "_mpg", "pie_last", "cap_hit")


def price_targets(a: pd.DataFrame, pool: pd.DataFrame, k: int = K) -> pd.DataFrame:
    """Adds comp_points (what the closest past deals cost), price_points (that, pulled toward
    the tier's usual price when the comparables are loose), comp_quality and comps (the
    three closest deals) to an availability table."""
    a = a.copy()
    if pool.empty or a.empty:
        a["price_points"], a["comp_points"], a["comp_quality"], a["comps"] = np.nan, np.nan, "", ""
        return a
    pf = _features(pool, "mpg", "pie", "cap_hit")
    tf = target_features(a)
    med = pf.median()
    sd = pf.std().replace(0, 1.0)
    pz = ((pf.fillna(med) - med) / sd).to_numpy()
    tz = ((tf.fillna(med) - med) / sd).to_numpy()
    w = np.array([WEIGHTS[c] for c in pf.columns])
    dist = np.sqrt((((tz[:, None, :] - pz[None, :, :]) ** 2) * w).sum(axis=2))
    spot = a["posture"].replace(POSTURE_NAMES).to_numpy()
    gap = spot[:, None] != pool["seller_posture"].replace(POSTURE_NAMES).to_numpy()[None, :]
    dist = dist + POSTURE_GAP * gap
    prices = pool["price_points"].clip(lower=0).to_numpy()   # a dump counts as free
    texts = pool.apply(deal_text, axis=1).to_numpy()
    tier_pts = a["price_tier"].map(TIER_POINTS).to_numpy(dtype=float)
    out_p, out_c_pts, out_q, out_c = [], [], [], []
    for d, tier in zip(dist, tier_pts):
        idx = np.argsort(d)[:k]
        w = 1 / (d[idx] + 0.25)
        comp = float((prices[idx] * w).sum() / w.sum())
        top = d[idx[:3]].mean()
        q = next((label for cut, label in QUALITY if top <= cut), "rough")
        trust = TRUST[q] if not np.isnan(tier) else 1.0
        out_c_pts.append(comp)
        out_p.append(trust * comp + (1 - trust) * (0 if np.isnan(tier) else tier))
        out_q.append(q)
        out_c.append(" | ".join(texts[idx[:3]]))
    a["comp_points"] = np.round(out_c_pts, 1)
    a["price_points"] = np.round(out_p, 1)
    a["comp_quality"] = out_q
    a["comps"] = out_c
    return a


# --- packages: real deal shapes ------------------------------------------------------------
NONE, CASH, ONE_SECOND, TWO_SECONDS, FIRST = "none", "cash", "1 second", "2+ seconds", "first"
SWEETENERS = (NONE, CASH, ONE_SECOND, TWO_SECONDS, FIRST)
CONVENTIONAL, AGGRESSIVE, STRETCH = "Conventional", "Aggressive", "Stretch"


def deal_sides(trades: pd.DataFrame) -> pd.DataFrame:
    """Last deadline's deals from the side that paid: one row per team that received players
    and no picks, with how many players it sent and what it added (its 'sweetener')."""
    rows = []
    for tid, g in trades.groupby("trade_id"):
        for team in g["to_team"].unique():
            got = g[(g["to_team"] == team) & (g["asset_type"] == "player")]
            got_picks = (g["to_team"] == team) & g["asset_type"].isin(["pick", "swap_rights"])
            if got.empty or got_picks.any():
                continue
            sent = g[g["from_team"] == team]
            n1 = int(((sent["asset_type"] == "pick") & (sent["pick_round"] == 1)).sum())
            n2 = int(((sent["asset_type"] == "pick") & (sent["pick_round"] == 2)).sum())
            cash = bool((sent["asset_type"] == "cash").any())
            kind = (FIRST if n1 else TWO_SECONDS if n2 >= 2 else ONE_SECOND if n2 else
                    CASH if cash else NONE)
            out_players = sent.loc[sent["asset_type"] == "player", "player_name"].tolist()
            got_names = got["player_name"].tolist()
            text = (f"{' + '.join(got_names[:2])}{' + more' if len(got_names) > 2 else ''} "
                    f"to {team} for "
                    + (" + ".join(out_players[:2]) + (" + more" if len(out_players) > 2 else "")
                       if out_players else "")
                    + ("" if kind == NONE else (" + " if out_players else "") + kind))
            rows.append({"trade_id": tid, "team": team, "players_in": len(got_names),
                         "players_out": len(out_players), "sweetener": kind,
                         "text": text.replace(" for  + ", " for ").strip()})
    return pd.DataFrame(rows)


def sweetener_for(price_tier: str, sends_players: bool) -> str:
    """What the buyer adds on top of salary matching.

    Last deadline (30 deals, side that paid): nothing or cash 43%, one second 30%, two or
    more seconds 13%, a first 13%. Deals with no player going back (a trade exception)
    came with a second, cash or a first, never two seconds; deals with players going back
    were often player-for-player with nothing added. So: a minimum player costs nothing; a
    1-2 seconds player costs nothing when a player goes back, one second when absorbed; a
    several-seconds player costs one second; a protected-first player costs a first."""
    if price_tier == TIER_MINIMUM:
        return NONE
    if price_tier == TIER_SECONDS:
        return NONE if sends_players else ONE_SECOND
    if price_tier == TIER_SEVERAL:
        return ONE_SECOND
    if price_tier in (TIER_FIRST, TIER_ASSET):
        return FIRST
    return NONE


def buyer_picks(values: pd.DataFrame | None, buyer_slug: str) -> pd.DataFrame:
    """Picks the buyer can actually offer: likely to convey (>= 50%) and tradable."""
    cols = ["year", "round", "original", "value"]
    if values is None or not len(values):
        return pd.DataFrame(columns=cols)
    v = values[(values["holder"] == ABBR.get(buyer_slug)) & values["tradable"]
               & (values["p_pick"] >= 0.5) & (values["method"] != "swap right")]
    return v[cols].sort_values("value").reset_index(drop=True)


def pick_text(p: pd.DataFrame) -> str:
    return " + ".join(f"{int(r.year)} {r.original} {'1st' if r['round'] == 1 else '2nd'}"
                      for _, r in p.sort_values(["round", "year"]).iterrows())


def choose_picks(kind: str, picks: pd.DataFrame) -> tuple[str, str]:
    """(picks text, note) for a sweetener: the buyer's cheapest seconds (far-future ones
    first), or its cheapest tradable first. Says so when the buyer doesn't have them."""
    seconds = picks[picks["round"] == 2].sort_values("value")
    firsts = picks[picks["round"] == 1].sort_values("value")
    if kind in (NONE, CASH):
        return "", ""
    if kind == FIRST:
        if len(firsts):
            return pick_text(firsts.iloc[:1]), "a first, likely with protections"
        if len(seconds) >= 3:
            return pick_text(seconds.iloc[:3]), "no tradable first; three seconds instead"
        return pick_text(seconds), "no tradable first and few seconds: hard to pay this price"
    need = 1 if kind == ONE_SECOND else 2
    if len(seconds) >= need:
        return pick_text(seconds.iloc[:need]), ""
    if len(seconds):
        return pick_text(seconds), "only one tradable second; cash for the rest"
    return "", "no tradable seconds; cash instead"


def shape_text(players_out: int, kind: str) -> str:
    who = ("no players (trade exception)" if players_out == 0 else
           f"{players_out} player" + ("s" if players_out > 1 else ""))
    return who + ("" if kind == NONE else f" + {kind}")


def precedent(sides: pd.DataFrame, players_out: int, kind: str) -> tuple[int, str]:
    """(how many of last deadline's deals had this shape, up to two examples)."""
    if sides is None or not len(sides):
        return 0, ""
    bucket = min(players_out, 2)
    same = sides[(sides["players_out"].clip(upper=2) == bucket)
                 & (sides["sweetener"].replace({CASH: NONE}) == (NONE if kind == CASH else kind))]
    # simplest examples first: one player received, then the fewest players sent
    same = same.sort_values(["players_in", "players_out"]).drop_duplicates("trade_id")
    return len(same), "; ".join(same["text"].head(2))


def plausibility(kind: str, players_out: int, uses_keep: str, note: str) -> str:
    """Conventional / Aggressive / Stretch: a rule of thumb, not a probability."""
    if note and ("hard to pay" in note or "no tradable" in note and kind == FIRST):
        return STRETCH
    if players_out >= 3:
        return STRETCH
    if kind == FIRST or (isinstance(uses_keep, str) and uses_keep):
        return AGGRESSIVE
    return CONVENTIONAL


def add_packages(a: pd.DataFrame, values: pd.DataFrame | None, buyer_slug: str,
                 sides: pd.DataFrame | None = None) -> pd.DataFrame:
    """Adds sweetener, send_picks, picks_note, deal_shape, precedents, n_precedents and
    plausibility to an availability table (one buyer)."""
    a = a.copy()
    picks = buyer_picks(values, buyer_slug)
    n_sides = 0 if sides is None or not len(sides) else sides["trade_id"].nunique()
    out = {c: [] for c in ("sweetener", "send_picks", "picks_note", "deal_shape",
                           "n_precedents", "precedents", "plausibility")}
    for _, r in a.iterrows():
        send = re.sub(r"\s*\(from .*\)$", "", str(r.get("send_out") or ""))
        n_out = len([x for x in send.split(" + ") if x]) if send and send != "nan" else 0
        kind = sweetener_for(r.get("price_tier"), n_out > 0)
        text, note = choose_picks(kind, picks)
        if kind in (ONE_SECOND, TWO_SECONDS) and not text:
            kind = CASH
        count, examples = precedent(sides, n_out, kind)
        out["sweetener"].append(kind)
        out["send_picks"].append(text)
        out["picks_note"].append(note)
        out["deal_shape"].append(shape_text(n_out, kind))
        out["n_precedents"].append(count)
        out["precedents"].append(
            "" if not n_sides else
            "no deal at last deadline had this shape" if not count else
            f"{count} of last deadline's {n_sides} deals had a similar shape (e.g., {examples})")
        out["plausibility"].append(plausibility(kind, n_out, r.get("uses_keep", ""), note))
    for c, v in out.items():
        a[c] = v
    return a


# --- backtest ------------------------------------------------------------------------------
def backtest(pool: pd.DataFrame, k: int = K) -> pd.DataFrame:
    """Price every past deal from the other trades and compare with what was paid."""
    as_target = pool.rename(columns={"seller_posture": "posture", "pie": "pie_last",
                                     "mpg": "mpg_now"}).assign(
        games_now=40, mpg_last=np.nan, price_tier=np.nan)
    preds = []
    for i in range(len(pool)):
        others = pool[pool["trade_id"] != pool["trade_id"].iloc[i]]
        preds.append(float(price_targets(as_target.iloc[[i]], others, k=k)["comp_points"].iloc[0]))
    out = pool[["trade_id", "player_name", "buyer", "price_points"]].copy()
    out["actual"] = out["price_points"].clip(lower=0)
    out["predicted"] = preds
    return out


def backtest_summary(bt: pd.DataFrame) -> dict:
    err = (bt["predicted"] - bt["actual"]).abs()
    base = (bt["actual"] - bt["actual"].median()).abs()
    return {"deals": len(bt), "mean_miss": round(float(err.mean()), 1),
            "mean_miss_typical_price": round(float(base.mean()), 1),
            "median_miss": round(float(err.median()), 1),
            "rank_corr": round(float(bt["predicted"].rank().corr(bt["actual"].rank())), 2)}


def main(argv: list[str] | None = None) -> None:
    import argparse
    from src.data_ingestion import PROCESSED_DIR
    ap = argparse.ArgumentParser(description="Backtest comparable-deal prices")
    ap.add_argument("--last-season", default="2025-26")
    args = ap.parse_args(argv)
    last = args.last_season
    pool = past_prices(pd.read_csv(PROCESSED_DIR.parent / "manual" / f"deadline_trades_{last}.csv"),
                       pd.read_csv(PROCESSED_DIR / f"deadline_moves_{last}.csv"),
                       pd.read_csv(PROCESSED_DIR / f"deadline_teams_{last}.csv"))
    bt = backtest(pool)
    s = backtest_summary(bt)
    print(f"{s['deals']} past acquisitions. Average miss {s['mean_miss']} points "
          f"(guessing the typical price every time: {s['mean_miss_typical_price']}); "
          f"median miss {s['median_miss']}; rank correlation {s['rank_corr']}.")
    show = bt.assign(miss=(bt["predicted"] - bt["actual"]).round(1)).sort_values("actual",
                                                                               ascending=False)
    print(show[["player_name", "buyer", "actual", "predicted", "miss"]].round(1).to_string(
        index=False))


if __name__ == "__main__":
    main()
