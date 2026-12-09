"""What each team's future draft picks are worth: projected draft slot, chance the pick
actually conveys, a value on a 0-100 scale, and whether it can be traded.

Reads ``draft_picks_<season>.csv`` (``src.draft_picks``) and ``standings_<season>.csv``
(``src.current_season``). No network. Writes ``pick_values_<season>.csv``.

How it works
------------
1. **Draft order, simulated** ``N_SIMS`` times per draft year.
   * 2027: each team plays out its remaining games at a win rate drawn around its current
     record, pulled toward .500 (``PRIOR_GAMES`` games of .500 added).
   * Later years: the team's current strength fades toward .500 (``CARRY``) with more spread
     (``SPREAD``). From 2030 on every team is a coin flip.
   * The 14 non-playoff teams go through the lottery (four picks drawn, current odds);
     everyone else picks in reverse order of record. Second round: reverse record, picks 31-60.
2. **Each pick's rule** is read from Spotrac's note and applied to every simulated draft:
   protections ("If 1-5 | If 6-30"), swaps (the team with swap rights gets the better pick),
   pools ("two most favorable of BKN, PHI 9-30 and PHX") and a few one-off conditions
   ("if MIA does not convey its 1st to CHA in 2027").
3. **Value**: a draft-value curve (pick 1 = 100, #5 = 60, #15 = 30, #30 = 15, seconds 5 down
   to 2.5), discounted ``DISCOUNT`` per year out. This curve is an assumption, not fitted.
4. **Tradable**: the Stepien rule (no team may be left without a first in back-to-back
   future drafts) decides which firsts a team can offer. Seconds are always tradable.

Notes the reader can't turn into a rule get the fallback: the pick is split evenly between
the teams that list it. Those rows have ``approx = True`` and a ``method`` of "fallback";
pools where the holder shares the leftover picks with other teams are approximate too.

Usage:  python -m src.pick_values            (all teams)
        python -m src.pick_values --team OKC (print one team)
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_ingestion import PROCESSED_DIR, PROJECT_ROOT
from src.ui import TEAM_COLORS

N_SIMS = 5000
SEED = 7
GAMES = 82
FIRST_YEAR = 2027                      # next draft
PRIOR_GAMES = 15                       # games of .500 added to the current record
NOW_SPREAD = 0.06                      # spread of true strength around the shrunk record
CARRY = {2028: 0.5, 2029: 0.25}        # share of current strength left in later years
SPREAD = {2028: 0.12, 2029: 0.14}      # strength spread in later years
FAR_SPREAD = 0.15                      # 2030 and later
LOTTERY_ODDS = [140, 140, 140, 125, 105, 90, 75, 60, 45, 30, 20, 15, 10, 5]  # per 1000, #1
VALUE_CURVE = {1: 100, 2: 85, 3: 75, 5: 60, 10: 42, 15: 30, 20: 23, 30: 15}
SECOND_VALUE = (5.0, 2.5)              # pick 31 -> pick 60
DISCOUNT = 0.93                        # per year after FIRST_YEAR
LAST_TRACKED = 2033                    # Spotrac's last column; later years assumed owned

ABBR = {slug: v[0] for slug, v in TEAM_COLORS.items()}
TEAMS = sorted(ABBR.values())
ALIASES = {"GOS": "GSW", "PHL": "PHI", "UTH": "UTA", "SAN": "SAS", "BRK": "BKN"}
TEAM_RE = r"\b([A-Z]{3})\b"
COLUMNS = ["holder", "year", "round", "original", "status", "method", "approx", "p_pick",
           "exp_slot", "value", "tradable", "trade_note", "stepien", "note"]


# --- draft value ---------------------------------------------------------------------------
def slot_value(slot) -> np.ndarray:
    """Value of a pick by slot (1-60). NaN slot -> 0."""
    s = np.asarray(slot, dtype=float)
    xs, ys = zip(*sorted(VALUE_CURVE.items()))
    first = np.interp(s, xs, ys)
    lo, hi = SECOND_VALUE
    second = lo + (hi - lo) * (np.clip(s, 31, 60) - 31) / 29
    out = np.where(s <= 30, first, second)
    return np.where(np.isnan(s), 0.0, out)


def year_discount(year: int) -> float:
    return DISCOUNT ** max(0, year - FIRST_YEAR)


# --- simulated drafts ----------------------------------------------------------------------
def strengths(standings: pd.DataFrame) -> pd.DataFrame:
    """Per team: wins, games and current strength (record pulled toward .500)."""
    s = standings.copy()
    s["team"] = s["team_slug"].map(ABBR)
    if s["team"].isna().any():
        raise ValueError(f"Unknown team slugs: {s.loc[s['team'].isna(), 'team_slug'].tolist()}")
    s["games"] = s["wins"] + s["losses"]
    s["strength"] = (s["wins"] + PRIOR_GAMES * 0.5) / (s["games"] + PRIOR_GAMES)
    return s.set_index("team").loc[TEAMS, ["wins", "games", "strength"]]


def season_wins(st: pd.DataFrame, year: int, rng: np.random.Generator, n: int) -> np.ndarray:
    """Simulated final wins, shape (n, 30), columns in TEAMS order."""
    base = st["strength"].to_numpy()
    if year == FIRST_YEAR:
        p = np.clip(rng.normal(base, NOW_SPREAD, (n, len(base))), 0.05, 0.95)
        left = np.maximum(GAMES - st["games"].to_numpy(), 0)
        return st["wins"].to_numpy() + rng.binomial(left, p)
    carry = CARRY.get(year, 0.0)
    spread = SPREAD.get(year, FAR_SPREAD)
    p = np.clip(rng.normal(0.5 + carry * (base - 0.5), spread, (n, len(base))), 0.05, 0.95)
    return rng.binomial(GAMES, p)


def draft_order(wins: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """First- and second-round slots, each shape (n, 30), columns in TEAMS order."""
    n, t = wins.shape
    rows = np.arange(n)[:, None]
    worst_first = np.argsort(wins + rng.random(wins.shape) * 0.5, axis=1)  # ties random
    second = np.empty_like(worst_first)
    second[rows, worst_first] = np.arange(31, 31 + t)
    # Lottery: four picks drawn by weight without replacement (Gumbel trick), then the rest
    # of the 14 by record, then playoff teams by record.
    lot = len(LOTTERY_ODDS)
    keys = np.log(np.array(LOTTERY_ODDS, float)) + rng.gumbel(size=(n, lot))
    drawn = np.argsort(-keys, axis=1)[:, :4]                   # lottery positions 0-13
    order = np.empty((n, lot), dtype=int)
    for i in range(n):
        rest = [k for k in range(lot) if k not in drawn[i]]
        order[i] = list(drawn[i]) + rest
    first = np.empty_like(worst_first)
    first[rows, np.take_along_axis(worst_first[:, :lot], order, axis=1)] = np.arange(1, lot + 1)
    first[rows, worst_first[:, lot:]] = np.arange(lot + 1, t + 1)
    return first, second


def simulate(standings: pd.DataFrame, years: list[int], n: int = N_SIMS,
             seed: int = SEED) -> dict:
    """{(year, round): {team: slots array}}"""
    rng = np.random.default_rng(seed)
    st = strengths(standings)
    out = {}
    for y in years:
        first, second = draft_order(season_wins(st, y, rng, n), rng)
        out[(y, 1)] = {t: first[:, i].astype(float) for i, t in enumerate(TEAMS)}
        out[(y, 2)] = {t: second[:, i].astype(float) for i, t in enumerate(TEAMS)}
    return out


# --- reading the notes ---------------------------------------------------------------------
def team(code: str) -> str:
    return ALIASES.get(code, code)


def rights(note: str) -> list[str]:
    m = re.search(r"Rights: ([A-Z, ]+)", note)
    return [team(t) for t in re.findall(TEAM_RE, m.group(1))] if m else []


def ranges(note: str) -> list[tuple[int, int, str | None]]:
    """'... | If 1-5 | If 6-30' -> [(1, 5, None), (6, 30, None)] (one per segment, in order).
    'If ORL 1-2 in 2029' -> (1, 2, 'ORL'): the range applies to ORL's first-round slot."""
    out = []
    for part in note.split(" | ")[1:]:
        m = re.match(r"(?:If )?(?:([A-Z]{3}) )?(\d+)-(\d+)", part.strip())
        if m:
            out.append((int(m.group(2)), int(m.group(3)), team(m.group(1)) if m.group(1)
                        else None))
    return out


def swapper(note: str) -> str | None:
    m = (re.search(r"via ([A-Z]{3}) swap (?:for|with|of)", note)
         or re.search(r"([A-Z]{3}) right to swap", note))
    return team(m.group(1)) if m else None


POOL = re.compile(
    r"(Most and least|Two most|Two least|Second most|Third most|Most|Least|More|Less)"
    r" favorable(?: picks?)? of (.+?)(?: to ([A-Z]{3}))?"
    r"(?:;? then (?:others?|the other) to (.+?))?(?=\s*\(via|\s+[Oo]r swap|$)", re.I)


def pool_members(text: str) -> list[tuple[str, int, int]]:
    """'DEN 6-30, LAC and OKC' -> [('DEN', 6, 30), ('LAC', 1, 60), ('OKC', 1, 60)]"""
    text = re.sub(r"\(.*?\)", "", text)
    out = []
    for code, lo, hi in re.findall(r"\b([A-Z]{3})(?: (\d+)-(\d+))?", text):
        out.append((team(code), int(lo) if lo else 1, int(hi) if hi else 60))
    return out


def lead_ranks(kind: str, n: int) -> list[int]:
    k = kind.lower()
    return {"most": [1], "more": [1], "least": [n], "less": [n], "second most": [2],
            "third most": [3], "two most": [1, 2], "two least": [n - 1, n],
            "most and least": [1, n]}[k]


# --- applying a rule to the simulated drafts -----------------------------------------------
class Context:
    def __init__(self, sims: dict, picks: pd.DataFrame):
        self.sims = sims
        self.picks = picks
        self.conveyed: dict[tuple, np.ndarray] = {}     # (orig, to, year) -> bool per sim
        n = len(next(iter(next(iter(sims.values())).values())))
        self.nan = np.full(n, np.nan)

    def slots(self, year: int, rnd: int, code: str) -> np.ndarray:
        return self.sims[(year, rnd)][code]

    def settled(self, orig: str, to: str, before: int) -> np.ndarray:
        out = np.zeros_like(self.nan, dtype=bool)
        for (o, t, y), v in self.conveyed.items():
            if o == orig and t == to and y < before:
                out |= v
        return out


def rule_range(r, ctx: Context):
    who, rng_ = rights(r.note), ranges(r.note)
    if len(who) < 2 or len(rng_) != len(who) or r.holder not in who:
        return None
    s = ctx.slots(r.year, r.round, r.original)
    lo, hi, ref = rng_[who.index(r.holder)]
    test = ctx.slots(r.year, 1, ref) if ref else s
    got = (test >= lo) & (test <= hi)
    other = [t for t in who if t != r.original]
    if other and re.search(r"already settled|conveys 1st to [A-Z]{3} by", r.note):
        done = ctx.settled(r.original, other[0], r.year)
        got = np.where(done, r.holder == r.original, got)
    if r.holder != r.original:
        key = (r.original, r.holder, r.year)
        ctx.conveyed[key] = ctx.conveyed.get(key, np.zeros_like(got)) | got
    return np.where(got, s, np.nan), "range", False


def rule_not_convey(r, ctx: Context):
    m = re.search(r"If ([A-Z]{3}) does not convey 1st to ([A-Z]{3}) in (\d{4})", r.note)
    if not m:
        return None
    orig, to, y = team(m.group(1)), team(m.group(2)), int(m.group(3))
    sent = ctx.conveyed.get((orig, to, y))
    if sent is None:
        return None
    s = ctx.slots(r.year, r.round, r.original)
    got = ~sent if r.holder == to else sent
    return np.where(got, s, np.nan), "condition", False


def rule_other_slot(r, ctx: Context):
    """'OKC If SAS is 1-16, SAC If SAS is 17-30' (depends on another team's first)."""
    m = re.findall(r"([A-Z]{3}) If ([A-Z]{3}) is (\d+)-(\d+)", r.note)
    mine = [x for x in m if team(x[0]) == r.holder]
    if not mine:
        return None
    _, other, lo, hi = mine[0]
    ref = ctx.slots(r.year, 1, team(other))
    got = (ref >= int(lo)) & (ref <= int(hi))
    return np.where(got, ctx.slots(r.year, r.round, r.original), np.nan), "condition", False


def has_own_swap_row(r, ctx: Context) -> bool:
    p = ctx.picks
    return bool(((p["holder"] == r.holder) & (p["year"] == r.year) & (p["round"] == r.round)
                 & (p["original"] == r.holder) & (p["status"] != "owed")).any())


def sibling_swapper(r, who: list[str], ctx: Context) -> str | None:
    """The other team's row for the same swap often names who holds the swap right."""
    p = ctx.picks
    same = p[(p["year"] == r.year) & (p["round"] == r.round) & (p["status"] != "owed")]
    for note in same["note"].unique():
        if set(rights(note)) == set(who) and swapper(note):
            return swapper(note)
    return None


def rule_pair_swap(r, ctx: Context):
    who = rights(r.note)
    if "favorable" in r.note.lower() or len(who) != 2 or r.holder not in who:
        return None
    sw = swapper(r.note) or sibling_swapper(r, who, ctx)
    if sw is None:
        return None
    partner = [t for t in who if t != r.original]
    if not partner:
        return None
    a = ctx.slots(r.year, r.round, r.original)
    b = ctx.slots(r.year, r.round, partner[0])
    approx = bool(re.search(r"\d+-\d+|If \d+\b", r.note))     # protected swaps: ignored
    if r.holder == r.original:
        return (np.fmin(a, b) if r.holder == sw else np.fmax(a, b)), "swap", approx
    if r.holder == sw and not has_own_swap_row(r, ctx):
        return "upside", (a, r.holder), approx                 # swap right on a pick it owes
    return np.copy(ctx.nan), "swap (counted on own pick)", approx


def pool_rows(r, ctx: Context) -> int:
    p = ctx.picks
    return int(((p["holder"] == r.holder) & (p["year"] == r.year) & (p["round"] == r.round)
                & (p["note"] == r.note) & (p["status"] != "owed")).sum())


def rule_pool(r, ctx: Context):
    if re.search(r"\(i\)|\(ii\)", r.note):
        return None                                            # nested pools: fallback
    m = POOL.search(r.note)
    if not m:
        return None
    kind, members_txt, to, others_txt = m.groups()
    members = pool_members(members_txt)
    if len(members) < 2:
        return None
    cols = []
    for code, lo, hi in members:
        s = ctx.slots(r.year, r.round, code)
        if r.round == 2 and hi <= 30:                          # ranges written as 1-30 slots
            lo, hi = lo + 30, hi + 30
        cols.append(np.where((s >= lo) & (s <= hi), s, np.nan))
    mat = np.sort(np.column_stack(cols), axis=1)               # NaN sorts last
    n_avail = (~np.isnan(mat)).sum(axis=1)
    n = len(members)
    lead = lead_ranks(kind, n)
    others = [team(t) for t in re.findall(TEAM_RE, others_txt or "")]
    sw = swapper(r.note)
    to = team(to) if to else None
    if others:
        holder_leads = r.holder not in others and to in (None, r.holder)
    else:
        holder_leads = to == r.holder or (to is None and (sw is None or sw == r.holder))
    if holder_leads:
        ranks, shared = lead, 1
    else:
        ranks = [k for k in range(1, n + 1) if k not in lead]
        shared = max(1, len(others)) if r.holder in others else 1
    ranks = ranks[:max(1, pool_rows(r, ctx))]
    idx = np.arange(len(mat))

    def at(rank: int) -> np.ndarray:
        # ranks counted from the bottom ("least") use the number of picks actually in the pool
        k = rank - 1 if rank < n or kind.lower() in ("most", "more", "two most", "second most",
                                                      "third most") else n_avail - 1
        k = np.clip(k, 0, n - 1)
        return np.where(k < n_avail, mat[idx, k], np.nan)

    picks = [at(k) for k in ranks]
    approx = (shared > 1 or len(ranks) > 1 or bool(rights(r.note))
              or "favorable" in members_txt.lower())                # nested pool
    return ("pool", picks, shared), "pool", approx


RULES = [rule_range, rule_not_convey, rule_other_slot, rule_pair_swap, rule_pool]


def holders_listing(r, picks: pd.DataFrame) -> int:
    m = ((picks["year"] == r.year) & (picks["round"] == r.round)
         & (picks["original"] == r.original) & (picks["status"] != "owed"))
    return max(1, picks.loc[m, "holder"].nunique())


def evaluate(r, ctx: Context) -> dict:
    """p_pick, exp_slot, value (before discount), method, approx for one holder row."""
    base = {"p_pick": 0.0, "exp_slot": np.nan, "value": 0.0, "approx": False}
    if r.status in ("owed", "forfeit"):
        return {**base, "method": r.status}
    if r.status == "owned":
        s = ctx.slots(r.year, r.round, r.original)
        return {**base, "method": "owned", "p_pick": 1.0, "exp_slot": float(np.mean(s)),
                "value": float(np.mean(slot_value(s)))}
    for rule in RULES:
        res = rule(r, ctx)
        if res is None:
            continue
        got, method, approx = res
        if isinstance(got, str):                                   # (partner slots, holder)
            partner, holder = method
            mine = ctx.slots(r.year, r.round, holder)
            gain = np.maximum(slot_value(partner) - slot_value(mine), 0)
            return {**base, "method": "swap right", "approx": approx,
                    "p_pick": float(np.mean(gain > 0)), "value": float(np.mean(gain))}
        if isinstance(got, tuple) and got[0] == "pool":
            _, picks, shared = got
            rows = max(1, pool_rows(r, ctx))                   # value split over its rows
            vals = sum(slot_value(p) for p in picks) / shared / rows
            got_any = np.any([~np.isnan(p) for p in picks], axis=0)
            stack = np.column_stack(picks)
            slots = np.where(got_any, np.min(np.where(np.isnan(stack), np.inf, stack), axis=1),
                             np.nan)
            return {**base, "method": method, "approx": approx,
                    "p_pick": float(np.mean(got_any)) / shared * min(1, len(picks) / rows),
                    "exp_slot": float(np.nanmean(slots)) if got_any.any() else np.nan,
                    "value": float(np.mean(vals))}
        ok = ~np.isnan(got)
        return {**base, "method": method, "approx": approx, "p_pick": float(ok.mean()),
                "exp_slot": float(np.nanmean(got)) if ok.any() else np.nan,
                "value": float(np.mean(slot_value(got)))}
    share = 1 / holders_listing(r, ctx.picks)
    s = ctx.slots(r.year, r.round, r.original)
    return {**base, "method": "fallback", "approx": True, "p_pick": share,
            "exp_slot": float(np.mean(s)), "value": float(np.mean(slot_value(s))) * share}


# --- Stepien rule --------------------------------------------------------------------------
def stepien(values: pd.DataFrame) -> pd.DataFrame:
    """Which firsts each team can trade under the Stepien rule (a team may not be left
    without a first-round pick in back-to-back future drafts).

    h7l (QA B2, ChatGPT review 2026-12-08): every first is checked, including ones that may
    not convey, and protections are read as outcomes, not probabilities (conveyance
    probabilities stay a valuation input only). With this pick traded, a draft year is
    **sure** if the team holds a first it gets in every outcome (p_pick = 1), **empty** if it
    holds none it could get, and **uncertain** otherwise (only protected or conditional
    firsts). Trading the pick is:

    * ``ok`` when no two neighbouring years around it could both be empty;
    * ``blocked`` when two neighbouring years would be empty for sure;
    * ``verify`` when it depends on how protections fall: not offered in packages, and
      noted for a check by hand (the Clippers' 2027 OKC first and the Heat's 2028 first
      were offered before h7l).

    Seconds are always tradable."""
    v = values.copy()
    v["tradable"] = False
    v["trade_note"] = ""
    v["stepien"] = ""
    gets = v["method"].isin(["owned", "range", "condition", "swap", "swap right", "pool",
                             "fallback"]) & (v["p_pick"] > 0)
    v.loc[gets & (v["round"] == 2), "tradable"] = True
    firsts = v[gets & (v["round"] == 1)]
    for holder, g in firsts.groupby("holder"):
        for i, r in g.iterrows():
            others = g.drop(index=i)

            def state(y: int) -> str:
                if y > LAST_TRACKED or y < FIRST_YEAR:
                    return "sure"
                mine = others[others["year"] == y]
                if (mine["p_pick"] >= 0.999).any():
                    return "sure"
                return "uncertain" if len(mine) else "empty"

            y = int(r["year"])
            pairs = [(y - 1, y), (y, y + 1)]
            worst = []
            for a, b in pairs:
                sa, sb = state(a), state(b)
                if sa == "sure" or sb == "sure":
                    worst.append("ok")
                elif sa == "empty" and sb == "empty":
                    worst.append("blocked")
                else:
                    worst.append("verify")
            result = ("blocked" if "blocked" in worst else
                      "verify" if "verify" in worst else "ok")
            v.at[i, "stepien"] = result
            v.at[i, "tradable"] = result == "ok"
            if result == "blocked":
                v.at[i, "trade_note"] = "Stepien rule: no first in back-to-back drafts if traded"
            elif result == "verify":
                v.at[i, "trade_note"] = ("Stepien rule: depends on how protections fall; "
                                         "verify by hand")
    return v


# --- build ---------------------------------------------------------------------------------
def build(picks: pd.DataFrame, standings: pd.DataFrame, n: int = N_SIMS,
          seed: int = SEED) -> pd.DataFrame:
    picks = picks.copy()
    picks["note"] = picks["note"].fillna("")
    years = sorted(picks["year"].unique())
    ctx = Context(simulate(standings, years, n, seed), picks)
    rows = []
    # ranges first within each year, so later conditions can see what conveyed
    picks["_order"] = picks["note"].str.contains("Rights:").map({True: 0, False: 1})
    for r in picks.sort_values(["year", "_order", "round"]).itertuples():
        out = evaluate(r, ctx)
        rows.append({"holder": r.holder, "year": r.year, "round": r.round,
                     "original": r.original, "status": r.status, "note": r.note,
                     **out, "value": out["value"] * year_discount(r.year)})
    v = stepien(pd.DataFrame(rows))
    v["value"] = v["value"].round(2)
    v["p_pick"] = v["p_pick"].round(3)
    v["exp_slot"] = v["exp_slot"].round(1)
    return v[COLUMNS].sort_values(["holder", "year", "round", "original"]).reset_index(drop=True)


def team_summary(values: pd.DataFrame) -> pd.DataFrame:
    v = values[values["p_pick"] > 0]
    g = v.groupby("holder")
    return pd.DataFrame({
        "firsts_value": g.apply(lambda x: x.loc[x["round"] == 1, "value"].sum()),
        "seconds_value": g.apply(lambda x: x.loc[x["round"] == 2, "value"].sum()),
        "likely_firsts": g.apply(lambda x: int(((x["round"] == 1) & (x["p_pick"] >= 0.5)).sum())),
        "tradable_firsts": g.apply(lambda x: int(((x["round"] == 1) & x["tradable"]
                                                   & (x["p_pick"] >= 0.5)).sum())),
        "seconds": g.apply(lambda x: int((x["round"] == 2).sum())),
    }).round(1).sort_values("firsts_value", ascending=False)


def picks_path(season: str) -> Path:
    return PROCESSED_DIR / f"draft_picks_{season}.csv"


def output_path(season: str) -> Path:
    return PROCESSED_DIR / f"pick_values_{season}.csv"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--season", default="2026-27")
    ap.add_argument("--team", help="print one team's picks (e.g. OKC)")
    args = ap.parse_args(argv)
    picks = pd.read_csv(picks_path(args.season))
    standings = pd.read_csv(PROCESSED_DIR / f"standings_{args.season}.csv")
    v = build(picks, standings)
    v.to_csv(output_path(args.season), index=False)
    held = v[v["p_pick"] > 0]
    print(f"{len(held)} picks held across {held['holder'].nunique()} teams; "
          f"{int(held['approx'].sum())} approximate ({int((held['method'] == 'fallback').sum())} "
          f"fallback)")
    print(f"Wrote {output_path(args.season).relative_to(PROJECT_ROOT)}")
    if args.team:
        cols = ["year", "round", "original", "method", "p_pick", "exp_slot", "value", "tradable"]
        print(v.loc[(v["holder"] == args.team.upper()) & (v["p_pick"] > 0), cols].to_string(
            index=False))


if __name__ == "__main__":
    main()
