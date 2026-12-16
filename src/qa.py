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

Sections: data integrity, trade rules (both teams), recently traded players (h7z4: the
2-month no-aggregation rule, dates re-derived here from the CBA text), draft picks
(including an independent Stepien check), rotation minutes, rankings sanity.
"""
from __future__ import annotations

import argparse
import re
from collections import Counter, defaultdict
from datetime import date, datetime

import numpy as np
import pandas as pd

from src.data_ingestion import PROCESSED_DIR, PROJECT_ROOT

SEASON = "2026-27"
DEADLINE = date(2027, 2, 11)
# 2026-27 figures from the NBA announcement (cap-rules-2026-27.md), typed in again here on
# purpose rather than imported from src.cap_config
CAP, TAX, APRON1, APRON2 = 164_961_000, 200_428_000, 209_015_000, 221_686_000
EXPANDED, ALLOWANCE = 9_096_000, 250_000
OFFSEASON = date(2026, 7, 1)
MAX_ROSTER = 15
FIRST_YEAR, LAST_YEAR = 2027, 2033
MANUAL = PROJECT_ROOT / "data" / "manual"


# --- h7z4: the no-aggregation rule, re-derived from the CBA text ------------------------------
# Art. VII, Sec. 6(j)(4)(i): a contract acquired pursuant to an Exception can't be aggregated
# for two months (Nov 20 -> Jan 20 in the CBA's own example); acquired on or before Dec 16 of
# the cap year, it may be aggregated again from the day before the trade deadline. Cap room
# is not an Exception. Written again here, not imported from src.cap_rules.

def qa_no_aggregate_until(acquired: date, via: str, verified: str) -> date | None:
    if via == "cap_room" and str(verified).strip().lower() == "yes":
        return None
    y, m = acquired.year + (acquired.month + 1) // 12, (acquired.month + 1) % 12 + 1
    last_day = (date(y + (m == 12), m % 12 + 1, 1) - date(y, m, 1)).days
    two = date(y, m, min(acquired.day, last_day))
    dec16 = date(acquired.year if acquired.month >= 7 else acquired.year - 1, 12, 16)
    if acquired <= dec16:
        day_before = date.fromordinal(DEADLINE.toordinal() - 1)
        two = min(two, day_before)
    return two


def recent_dates(recent: pd.DataFrame) -> dict:
    """(team_slug, player_name) -> first day his salary may be aggregated (QA's own
    calculation; the latest acquisition wins)."""
    out = {}
    for r in recent.sort_values("acquired").itertuples():
        d = qa_no_aggregate_until(date.fromisoformat(r.acquired), r.via, r.verified)
        if d is not None:
            out[(r.team_slug, r.player_name)] = d
        else:
            out.pop((r.team_slug, r.player_name), None)
    return out


def package_date(text, as_of: date) -> date:
    """The date in 'A + B (from Feb 10)', else ``as_of``."""
    m = re.search(r"\(from ([A-Z][a-z]{2}) (\d{1,2})\)\s*$", str(text or ""))
    if not m:
        return as_of
    mon = datetime.strptime(m.group(1), "%b").month
    return date(DEADLINE.year if mon <= 6 else DEADLINE.year - 1, mon, int(m.group(2)))


def aggregates_held(cap_before: int, apron_before: int, out: list, held: set, in_sum: int,
                    salary: dict) -> bool:
    """True when a package needs a held player's salary combined with others: two or more
    players out, the team over the cap after, and the trade fails without the held salaries."""
    if len(out) < 2 or not held:
        return False
    out_sum = sum(salary.get(n, 0) for n in out)
    if cap_before + in_sum - out_sum <= CAP:
        return False
    rest = [n for n in out if n not in held]
    rest_sum = sum(salary.get(n, 0) for n in rest)
    if not rest:
        return True
    return not matching_ok(cap_before, apron_before, rest_sum, in_sum, len(rest))[0]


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
            "as_of": date.fromisoformat(str(rd(f"players_{SEASON}_to_date.csv")["as_of"].iloc[0])),
            **recent_inputs()}


def recent_inputs(path=None) -> dict:
    p = path or MANUAL / "recent_trades.csv"
    recent = (pd.read_csv(p, dtype=str).fillna("") if p.exists()
              else pd.DataFrame(columns=["player_name", "team_slug", "acquired", "via",
                                         "verified", "note"]))
    return {"recent": recent, "held": recent_dates(recent)}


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
    held_on = f["held"]                       # h7z4: QA's own dates, from recent_trades.csv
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
            # h7z4: no recently traded player's salary aggregated before his date, in the
            # package shown, the other packages listed and the "possible now" option (buyer),
            # and in the star plus returns (seller)
            own = {n: salary.get((buyer, n), 0) for n in salary_names(salary, buyer)}
            shown = [(r.send_out, package_date(r.send_out, f["as_of"]))]
            for part in str(getattr(r, "other_packages", "") or "").split("; "):
                if part.strip() and part.strip() != "nan":
                    shown.append((part, package_date(part, f["as_of"])))
            now = str(getattr(r, "now_option", "") or "")
            if now.startswith("possible now: send "):
                shown.append((re.sub(r" \(needs prefer-to-keep:.*\)$", "",
                                     now[len("possible now: send "):]), f["as_of"]))
            for text, when in shown:
                out = names(text)
                held = {n for n in out if held_on.get((buyer, n), date.min) > when}
                if aggregates_held(int(b.cap_allocations), int(b.apron_salaries), out, held,
                                   in_sum, own):
                    rep.hit(f"{label}: recently traded player aggregated too early",
                            f"{ex}: {' + '.join(sorted(held))} before "
                            f"{min(held_on[(buyer, n)] for n in held)} (package {when})")
            if back:
                when = package_date(r.send_out, f["as_of"])
                theirs = [r.player_name] + back
                mine = {n: (target if n == r.player_name else salary.get((seller, n), 0))
                        for n in theirs}
                held = {n for n in theirs if held_on.get((seller, n), date.min) > when}
                if aggregates_held(int(s.cap_allocations), int(s.apron_salaries), theirs,
                                   held, out_sum, mine):
                    rep.hit(f"{label}: recently traded player aggregated too early",
                            f"{ex}: {seller} sends {' + '.join(sorted(held))} too early")
            b_after = int(b.standard_players) + 1 + len(back) - len(sent) - len(waived)
            s_after = int(s.standard_players) - 1 - len(back) + len(sent) - len(their)
            if b_after > MAX_ROSTER:
                rep.hit(f"{label}: buyer above 15 after the deal", ex, flagged)
            if s_after > MAX_ROSTER:
                rep.hit(f"{label}: other team above 15 after the deal", ex, flagged)
            for n in waived:
                if (buyer, n) not in end_of_bench:
                    rep.hit(f"{label}: waived player isn't end of bench", f"{ex}: {n}")


def salary_names(salary: dict, team: str) -> list[str]:
    return [n for t, n in salary if t == team]


def check_recent_trades(f: dict, rep: Report) -> None:
    """h7z4 reconciliation: every listed trade against the rosters and the keep-tiers file;
    the dates re-derived here must match the ones the package builder used, OKC's hand-set
    date included."""
    rep.say("\n## Recently traded players (no-aggregation rule)")
    recent = f["recent"]
    if not len(recent):
        rep.say("- No recent_trades.csv rows")
        return
    on_team = set(zip(f["cur"]["team_slug"], f["cur"]["player_name"]))
    stale = [f"{r.player_name} ({r.team_slug})" for r in recent.itertuples()
             if (r.team_slug, r.player_name) not in on_team]
    twice = sorted(recent["player_name"][recent["player_name"].duplicated()].unique())
    unverified = [r.player_name for r in recent.itertuples()
                  if str(r.verified).strip().lower() != "yes"]
    active = {k: d for k, d in f["held"].items() if d > f["as_of"]}
    rep.say("- Listed trades:", len(recent), "| restrictions still active:",
            sorted(f"{n} ({t}) until {d}" for (t, n), d in active.items()))
    rep.say("- Not on the listed team any more (traded again or waived):", stale)
    rep.say("- Listed more than once (traded twice; the latest counts):", twice)
    rep.say("- Acquisition method unverified (treated as restricted):", unverified)
    tiers = f["tiers"]
    built = {(r.team_slug, r.player_name): str(r.no_aggregate_until)[:10]
             for r in tiers.itertuples()
             if isinstance(r.no_aggregate_until, str) and r.no_aggregate_until.strip()}
    for key, d in f["held"].items():
        if key in on_team and key in set(zip(tiers["team_slug"], tiers["player_name"])) \
                and built.get(key) != d.isoformat():
            rep.hit("recent trades: restriction date differs from QA's",
                    f"{key[1]} ({key[0]}): built {built.get(key) or 'none'}, QA {d}")
    for key, d in built.items():
        if key not in f["held"]:
            rep.hit("recent trades: restriction with no listed trade",
                    f"{key[1]} ({key[0]}): {d}")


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
    check_recent_trades(f, rep)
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
