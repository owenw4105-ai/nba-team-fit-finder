"""Independent QA audit of the built files (h7l). Read-only: changes nothing.

``python -m src.qa`` writes ``data/processed/qa_report.md`` and prints a summary. The trade
checks are re-derived from the rule text (project doc ``cap-rules-2026-27.md``) and the raw
files (salaries, team cap, trade exceptions, pick values); they don't call
``src.cap_rules`` or the package builder that approved the packages (ChatGPT review,
2026-12-08: "avoid relying exclusively on the same validation functions").

A **violation** is a confirmed rule break in a package the app presents as passing.
Packages the app already flags (unverified roster count, a roster it can't fit) are
counted separately as **flagged**, not as violations. Acceptance target before the
January freeze: zero violations.

Sections: data integrity, trade rules (both teams), draft picks (including an independent
Stepien check), rotation minutes, rankings sanity.
"""
from __future__ import annotations

import argparse
import re
from collections import Counter, defaultdict
from datetime import date, datetime

import numpy as np
import pandas as pd

from src.data_ingestion import PROCESSED_DIR

SEASON = "2026-27"
DEADLINE = date(2027, 2, 11)
# 2026-27 figures from the NBA announcement (cap-rules-2026-27.md), typed in again here on
# purpose rather than imported from src.cap_config
CAP, TAX, APRON1, APRON2 = 164_961_000, 200_428_000, 209_015_000, 221_686_000
EXPANDED, ALLOWANCE = 9_096_000, 250_000
OFFSEASON = date(2026, 7, 1)
MAX_ROSTER = 15
FIRST_YEAR, LAST_YEAR = 2027, 2033


def names(text) -> list[str]:
    if not isinstance(text, str) or not text.strip():
        return []
    text = re.sub(r"\s*\((?:from|after|until)[^)]*\)\s*$", "", text)
    return [x.strip() for x in text.split(" + ") if x.strip()]


def _restriction(text) -> date | None:
    m = re.search(r"until ([A-Z][a-z]{2} \d{1,2}, \d{4})", str(text or ""))
    return datetime.strptime(m.group(1), "%b %d, %Y").date() if m else None


# --- salary rules, from the rule text ----------------------------------------------------------

def matching_ok(cap_before: int, apron_before: int, out_sum: int, in_sum: int,
                n_out: int) -> tuple[bool, str]:
    """One team's side of a salary-matching trade (or a cap-room absorb)."""
    if cap_before + in_sum - out_sum <= CAP:
        return True, ""                                       # under the cap after
    post = apron_before + in_sum - out_sum
    if in_sum > out_sum:
        if post > APRON1:
            return False, (f"above the first apron after ({post:,}) and taking back more "
                           "than it sends")
        biggest = max(min(2 * out_sum + ALLOWANCE, out_sum + EXPANDED),
                      int(1.25 * out_sum) + ALLOWANCE)
        if in_sum > biggest:
            return False, f"takes back {in_sum:,}, more than the {biggest:,} allowed"
    if n_out > 1 and post > APRON2:
        return False, "aggregating salaries hard-caps it at the second apron"
    return True, ""


def exception_ok(exceptions: pd.DataFrame, team: str, in_sum: int, apron_before: int,
                 as_of: date) -> bool:
    for _, e in exceptions[exceptions["team_slug"] == team].iterrows():
        if in_sum > e["available"]:
            continue
        if date.fromisoformat(str(e["expires"])[:10]) < as_of:
            continue
        created = date.fromisoformat(str(e["created"])[:10])
        if created < OFFSEASON and apron_before + in_sum > APRON1:
            continue                                          # first-apron hard cap
        return True
    return False


# --- Stepien, independently -------------------------------------------------------------------

def stepien_state(picks: pd.DataFrame, holder: str, year: int, drop=None) -> str:
    """sure / uncertain / empty: does ``holder`` have a first in ``year`` in every outcome,
    in some, or in none (``drop``: a pick being traded away)?"""
    if year < FIRST_YEAR or year > LAST_YEAR:
        return "sure"
    p = picks[(picks["holder"] == holder) & (picks["round"] == 1) & (picks["year"] == year)
              & (picks["p_pick"] > 0) & ~picks["method"].isin(["owed", "forfeit"])]
    if drop is not None:
        p = p.drop(index=[i for i in drop if i in p.index])
    if (p["p_pick"] >= 0.999).any():
        return "sure"
    return "uncertain" if len(p) else "empty"


def stepien_verdict(picks: pd.DataFrame, holder: str, year: int, idx) -> str:
    verdicts = []
    for a, b in ((year - 1, year), (year, year + 1)):
        sa, sb = (stepien_state(picks, holder, y, [idx]) for y in (a, b))
        verdicts.append("ok" if "sure" in (sa, sb) else
                        "blocked" if sa == sb == "empty" else "verify")
    return "blocked" if "blocked" in verdicts else "verify" if "verify" in verdicts else "ok"


# --- the audit --------------------------------------------------------------------------------

class Report:
    def __init__(self):
        self.lines: list[str] = []
        self.violations: Counter = Counter()
        self.flagged: Counter = Counter()
        self.examples: dict = defaultdict(list)

    def say(self, *parts):
        self.lines.append(" ".join(str(p) for p in parts))

    def hit(self, kind: str, example: str, flagged: bool = False):
        (self.flagged if flagged else self.violations)[kind] += 1
        if len(self.examples[kind]) < 3:
            self.examples[kind].append(example)


def load(folder=PROCESSED_DIR) -> dict:
    rd = lambda n: pd.read_csv(folder / n)  # noqa: E731
    sal = rd(f"salaries_{SEASON}.csv")
    return {"cur": sal[(sal["season"] == SEASON) & (sal["section"] == "active")],
            "tc": rd(f"team_cap_{SEASON}.csv").set_index("team_slug"),
            "tiers": rd(f"keep_tiers_{SEASON}.csv"),
            "targets": rd(f"league_targets_{SEASON}.csv"),
            "swings": (rd(f"league_swings_{SEASON}.csv")
                       if (folder / f"league_swings_{SEASON}.csv").exists() else pd.DataFrame()),
            "picks": rd(f"pick_values_{SEASON}.csv"),
            "exceptions": rd(f"trade_exceptions_{SEASON}.csv"),
            "coverage": rd(f"coverage_{SEASON}.csv"),
            "as_of": date.fromisoformat(str(rd(f"players_{SEASON}_to_date.csv")["as_of"].iloc[0]))}


def check_data(f: dict, rep: Report) -> None:
    rep.say("## Data")
    std = f["cur"][f["cur"]["status"] != "two_way"]
    counts = std.groupby("team_slug")["player_name"].nunique()
    rep.say("- Teams above 15 standard players (Spotrac):", counts[counts > MAX_ROSTER].to_dict())
    zero = std[std["cap_hit"].fillna(0) <= 0]
    rep.say("- $0 standard contracts (still counted on the roster):",
            zero[["team_slug", "player_name"]].values.tolist())
    dup = f["cur"].groupby("player_name")["team_slug"].nunique()
    rep.say("- Players on two teams:", dup[dup > 1].index.tolist())
    rep.say("- Active players without an NBA id:", int(f["cur"]["nba_player_id"].isna().sum()))


def check_trades(f: dict, rep: Report) -> None:
    rep.say("\n## Trade rules (both teams)")
    cur, tc, tiers = f["cur"], f["tc"], f["tiers"]
    salary = {(r.team_slug, r.player_name): (0 if pd.isna(r.cap_hit) else int(r.cap_hit))
              for r in cur.itertuples()}
    restriction = {(r.team_slug, r.player_name): r.trade_restriction for r in cur.itertuples()}
    no_agg = {(r.team_slug, r.player_name): r.no_aggregate_until for r in tiers.itertuples()
              if isinstance(r.no_aggregate_until, str) and r.no_aggregate_until}
    end_of_bench = {(r.team_slug, r.player_name) for r in tiers.itertuples()
                    if r.tier == "available" and (pd.isna(r.mpg_now) or r.mpg_now < 10)}
    for label, df, max_pkg in (("regular", f["targets"], 2), ("star", f["swings"], 4)):
        if not len(df):
            continue
        for r in df.itertuples():
            buyer, seller = r.buyer, r.team_slug
            flagged = card_flagged(r)
            ex = f"{buyer} gets {r.player_name} ({seller})"
            sent, back = names(r.send_out), names(getattr(r, "returns", ""))
            waived, their = names(r.waive), names(getattr(r, "other_waive", ""))
            if r.route == "two-way slot":
                continue
            if len(sent) > max_pkg:
                rep.hit(f"{label}: more than {max_pkg} players sent", ex)
            target = int(r.cap_hit) if pd.notna(r.cap_hit) else 0
            in_sum = target + sum(salary.get((seller, n), 0) for n in back)
            out_sum = sum(salary.get((buyer, n), 0) for n in sent)
            b, s = tc.loc[buyer], tc.loc[seller]
            if sent:
                ok, why = matching_ok(int(b.cap_allocations), int(b.apron_salaries), out_sum,
                                      in_sum, len(sent))
                if not ok:
                    rep.hit(f"{label}: buyer salary rules", f"{ex}: {why}", flagged)
            elif not exception_ok(f["exceptions"], buyer, in_sum, int(b.apron_salaries),
                                  f["as_of"]) and \
                    int(b.cap_allocations) + in_sum > CAP and in_sum > 0:
                rep.hit(f"{label}: no usable trade exception", ex, flagged)
            if int(b.apron_salaries) + in_sum - out_sum > max(APRON2, int(b.apron_salaries)):
                rep.hit(f"{label}: buyer past the second apron", ex, flagged)
            ok, why = matching_ok(int(s.cap_allocations), int(s.apron_salaries), in_sum,
                                  out_sum, 1 + len(back))
            if not ok:
                rep.hit(f"{label}: other team's salary rules", f"{ex}: {why}", flagged)
            for n in sent:
                d = _restriction(restriction.get((buyer, n)))
                if d and d > DEADLINE:
                    rep.hit(f"{label}: can't be traded before the deadline", f"{ex}: {n}")
                if "Poison pill" in str(restriction.get((buyer, n)) or ""):
                    rep.hit(f"{label}: poison pill sent", f"{ex}: {n}")
                if len(sent) > 1 and (buyer, n) in no_agg and \
                        date.fromisoformat(no_agg[(buyer, n)][:10]) > DEADLINE:
                    rep.hit(f"{label}: can't be combined before the deadline", f"{ex}: {n}")
            b_after = int(b.standard_players) + 1 + len(back) - len(sent) - len(waived)
            s_after = int(s.standard_players) - 1 - len(back) + len(sent) - len(their)
            if b_after > MAX_ROSTER:
                rep.hit(f"{label}: buyer above 15 after the deal", ex, flagged)
            if s_after > MAX_ROSTER:
                rep.hit(f"{label}: other team above 15 after the deal", ex, flagged)
            for n in waived:
                if (buyer, n) not in end_of_bench:
                    rep.hit(f"{label}: waived player isn't end of bench", f"{ex}: {n}")


def card_flagged(r) -> bool:
    """A card the app already flags: unverified roster count, or a roster it can't fit
    (h7o: shared with src.freeze_export so the exported 'verified' status can't drift)."""
    def txt(k):
        v = getattr(r, k, "")
        return "" if v is None or (isinstance(v, float) and pd.isna(v)) else str(v)
    return bool(txt("unverified")) or "rotation player" in txt("other_note") or \
        "no end-of-bench" in txt("roster_note")


def check_picks(f: dict, rep: Report) -> None:
    rep.say("\n## Draft picks")
    from src.ui import TEAM_COLORS
    abbr = {k: v[0] for k, v in TEAM_COLORS.items()}
    pv = f["picks"]
    for r in f["targets"].itertuples():
        if not isinstance(r.send_picks, str) or not r.send_picks:
            continue
        for part in r.send_picks.split(" + "):
            m = re.match(r"(\d{4}) (\w{3}) (1st|2nd)", part.strip())
            ex = f"{r.buyer} gets {r.player_name}: {part}"
            if not m:
                rep.hit("pick text not understood", ex)
                continue
            y, orig, rnd = int(m.group(1)), m.group(2), 1 if m.group(3) == "1st" else 2
            holder = abbr.get(r.buyer)
            row = pv[(pv["holder"] == holder) & (pv["year"] == y) & (pv["round"] == rnd)
                     & (pv["original"] == orig)]
            if not len(row) or row["p_pick"].iloc[0] <= 0:
                rep.hit("pick sent that the team doesn't hold", ex)
                continue
            if rnd == 1:
                v = stepien_verdict(pv, holder, y, row.index[0])
                if v == "blocked":
                    rep.hit("first sent that breaks the Stepien rule", ex)
                elif v == "verify":
                    rep.hit("first sent whose Stepien status needs a check by hand", ex)
    first = pv[pv["round"] == 1]
    if "stepien" in pv:
        rep.say("- Firsts by Stepien status:", first["stepien"].value_counts().to_dict())
    rep.say("- Fallback-valued picks:", int((pv["method"] == "fallback").sum()))


def check_rotation(rep: Report) -> None:
    rep.say("\n## Rotation minutes")
    from src import league_targets as lt
    from src import package_fit as pf
    d = lt.load_inputs(SEASON, "2025-26")
    views = lt.team_views(d, lt.team_tables(d, SEASON))
    short = {s: round(240 - v.base.sum(), 1) for s, v in views.items()
             if v.base.sum() < 240 - 1e-6}
    rep.say("- Baselines short of 240 (unallocated minutes):", short or "none")
    n, unallocated, unexplained = 0, Counter(), 0
    tables = [d_ for d_ in (pd.read_csv(PROCESSED_DIR / f"league_targets_{SEASON}.csv"),)]
    for df in tables:
        for _, r in df.iterrows():
            bv, sv = views[r["buyer"]], views.get(r["team_slug"])
            sent = names(r.get("send_out")) + names(r.get("waive"))
            arr = [pf.target_arrival(bv, r, sv)]
            sides = [(bv, sent, arr)]
            if sv is not None:
                sides.append((sv, [r["player_name"]] + names(r.get("other_waive")),
                              pf.departures(bv, names(r.get("send_out")))))
            for v, leaving, arrivals in sides:
                m, m_in, _ = pf.scenario(v, leaving, arrivals)
                n += 1
                target = min(240, v.base.sum())
                total = m.sum() + m_in.sum()
                if target - total > 1e-6:
                    unallocated[round(target - total)] += 1
                stay = np.array([x not in leaving for x in v.names])
                freed = v.base[~stay].sum()
                added = sum(a[2] for a in arrivals)
                dm = m[stay] - v.base[stay]
                if total > target + 1e-6 or (freed >= added and (dm < -1e-6).any()) or \
                        (freed < added and (dm > 1e-6).any()):
                    unexplained += 1
    rep.say(f"- Post-trade rotations checked: {n}; short of their target: "
            f"{dict(unallocated) or 'none'}; unexplained moves: {unexplained}")
    if unexplained:
        rep.hit("rotation: unexplained minutes", f"{unexplained} rotations")


def check_rankings(f: dict, rep: Report) -> None:
    rep.say("\n## Rankings")
    t = f["targets"]
    tier = f["tiers"].set_index(["team_slug", "player_name"])["tier"]
    if (t["buyer"] == t["team_slug"]).any():
        rep.hit("own players on a team's list", str(int((t["buyer"] == t["team_slug"]).sum())))
    if (t["injury"].fillna("") == "out past the deadline").any():
        rep.hit("players out past the deadline listed", "")
    kept = [tier.get((s, p)) for s, p in zip(t["team_slug"], t["player_name"])]
    for k in ("untouchable", "prefer_keep"):
        if kept.count(k):
            rep.hit(f"listed players their team marks {k}", str(kept.count(k)))


def run(rotation: bool = True) -> Report:
    f = load()
    rep = Report()
    check_data(f, rep)
    check_trades(f, rep)
    check_picks(f, rep)
    if rotation:
        check_rotation(rep)
    check_rankings(f, rep)
    rep.say("\n## Summary")
    rep.say(f"- Violations (packages presented as passing): {sum(rep.violations.values())}")
    for k, v in sorted(rep.violations.items()):
        rep.say(f"  - {k}: {v}; e.g. " + " | ".join(rep.examples[k]))
    rep.say(f"- Flagged on the cards (unverified or roster can't fit): "
            f"{sum(rep.flagged.values())}")
    for k, v in sorted(rep.flagged.items()):
        rep.say(f"  - {k}: {v}")
    return rep


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--skip-rotation", action="store_true", help="faster: no minutes check")
    args = ap.parse_args(argv)
    rep = run(rotation=not args.skip_rotation)
    text = "# QA report\n\n" + "\n".join(rep.lines) + "\n"
    (PROCESSED_DIR / "qa_report.md").write_text(text, encoding="utf-8")
    print(text)
    print(f"Wrote data/processed/qa_report.md")


if __name__ == "__main__":
    main()
