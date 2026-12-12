"""Data for the "Trade finder" app page (build step 7): loads the committed outputs of
steps 1-6 and shapes them for display. No scoring happens here; this only reads.

Files (all under ``data/processed/``): team_cap, availability, needs, targets, upside,
roles, plus ``data/manual/<team>_trade_exceptions.csv``, ``<team>_keep_tiers.csv`` (step c8;
older setups: ``<team>_outgoing_salary.csv``) and ``<team>_draft_picks.csv``.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src.cap_config import cap_year
from src.cap_rules import luxury_tax
from src.data_ingestion import PROCESSED_DIR, PROJECT_ROOT

MANUAL_DIR = PROJECT_ROOT / "data" / "manual"
REQUIRED = ["team_cap_{s}.csv", "availability_{p}_{s}.csv", "needs_{p}_{s}.csv",
            "targets_{p}_{s}.csv", "upside_{p}_{s}.csv", "roles_{s}.csv"]


@dataclass
class Bundle:
    team_cap: pd.Series
    availability: pd.DataFrame
    needs: pd.DataFrame
    targets: pd.DataFrame
    upside: pd.DataFrame
    roles: pd.DataFrame
    exceptions: pd.DataFrame
    outgoing: pd.DataFrame          # keep tiers (or the older outgoing list)
    as_of: str
    picks: pd.DataFrame | None = None


def missing_files(prefix="okc", season="2026-27", folder: Path = PROCESSED_DIR) -> list[str]:
    return [n.format(p=prefix, s=season) for n in REQUIRED
            if not (folder / n.format(p=prefix, s=season)).exists()]


def load(team="oklahoma-city-thunder", prefix="okc", season="2026-27",
         folder: Path = PROCESSED_DIR, manual: Path = MANUAL_DIR) -> Bundle:
    rd = lambda n: pd.read_csv(folder / n.format(p=prefix, s=season))  # noqa: E731
    tc = rd("team_cap_{s}.csv").set_index("team_slug").loc[team]
    av = rd("availability_{p}_{s}.csv")
    opt = lambda n: pd.read_csv(manual / n) if (manual / n).exists() else pd.DataFrame()  # noqa: E731
    keep = opt(f"{prefix}_keep_tiers.csv")
    if not len(keep):
        keep = opt(f"{prefix}_outgoing_salary.csv").assign(tier="available")
    return Bundle(tc, av, rd("needs_{p}_{s}.csv"), rd("targets_{p}_{s}.csv"),
                  rd("upside_{p}_{s}.csv"), rd("roles_{s}.csv"),
                  opt(f"{prefix}_trade_exceptions.csv"), keep,
                  str(av["as_of"].iloc[0]) if "as_of" in av and len(av) else "unknown",
                  opt(f"{prefix}_draft_picks.csv"))


# --- market map (d3): any team, from the league files ------------------------------------

LEAGUE_FILES = ["league_targets_{s}.csv", "league_availability_{s}.csv",
                "league_upside_{s}.csv", "needs_{s}.csv", "budgets_{s}.csv",
                "keep_tiers_{s}.csv"]
PICKS_PREFIX = {"oklahoma-city-thunder": "okc"}      # teams whose draft picks we have


def league_ready(season="2026-27", folder: Path = PROCESSED_DIR) -> bool:
    return all((folder / n.format(s=season)).exists() for n in LEAGUE_FILES)


def team_choices(season="2026-27", folder: Path = PROCESSED_DIR) -> pd.DataFrame:
    """team_slug + 'Utah Jazz (5-18, seller)' labels, alphabetical."""
    b = pd.read_csv(folder / f"budgets_{season}.csv")
    b["label"] = [f"{team_name(t)} ({r}, {p})" for t, r, p in
                  zip(b["team_slug"], b["record"], b["posture"].replace("buyer", "contender"))]
    return b[["team_slug", "label"]].sort_values("label").reset_index(drop=True)


def exceptions_view(exc: pd.DataFrame | None, team: str, season="2026-27") -> pd.DataFrame:
    """The league exceptions file for one team, in the app's columns."""
    cols = ["label", "amount", "expires", "notes"]
    if exc is None or not len(exc):
        return pd.DataFrame(columns=cols)
    e = exc[(exc["team_slug"] == team) & (exc["available"] > 0)].copy()
    start = cap_year(season).offseason_start.isoformat()
    note = e["note"].fillna("").astype(str)
    old = e["created"].astype(str) < start
    note = note.where(~old, (note + "; " if len(note) else note).str.lstrip("; ")
                      + "created before Jul 1: using it hard-caps the team at the 1st apron")
    return pd.DataFrame({"label": e["type"] + ": " + e["created_from"],
                         "amount": e["available"], "expires": e["expires"],
                         "notes": note.str.strip("; ")})[cols].reset_index(drop=True)


def team_ids(season="2026-27", folder: Path = PROCESSED_DIR) -> dict:
    """team_slug -> NBA.com team id (for logos)."""
    p = folder / f"standings_{season}.csv"
    if not p.exists():
        return {}
    st = pd.read_csv(p)
    return dict(zip(st["team_slug"], st["team_id"]))


def team_meta(team: str, season="2026-27", folder: Path = PROCESSED_DIR) -> dict:
    """Record and posture for the header (from the budgets file, else the standings)."""
    for name in (f"budgets_{season}.csv",):
        p = folder / name
        if p.exists():
            b = pd.read_csv(p).set_index("team_slug")
            if team in b.index:
                return {"record": b.at[team, "record"], "posture": b.at[team, "posture"]}
    p = folder / f"standings_{season}.csv"
    if p.exists():
        st = pd.read_csv(p).set_index("team_slug")
        if team in st.index:
            from src.availability import team_posture
            return {"record": f"{st.at[team, 'wins']}-{st.at[team, 'losses']}",
                    "posture": team_posture(st.at[team, "win_pct"])}
    return {"record": "", "posture": ""}


def load_team(team: str, season="2026-27", folder: Path = PROCESSED_DIR,
              manual: Path = MANUAL_DIR) -> Bundle:
    rd = lambda n: pd.read_csv(folder / n.format(s=season))  # noqa: E731
    pick = lambda df, col: df[df[col] == team].drop(columns=[col]).reset_index(drop=True)  # noqa: E731
    av = pick(rd("league_availability_{s}.csv"), "buyer")
    exc_path = folder / f"trade_exceptions_{season}.csv"
    exc = pd.read_csv(exc_path) if exc_path.exists() else None
    keep = rd("keep_tiers_{s}.csv")
    keep = keep[keep["team_slug"] == team].reset_index(drop=True)
    picks = None
    if team in PICKS_PREFIX and (manual / f"{PICKS_PREFIX[team]}_draft_picks.csv").exists():
        picks = pd.read_csv(manual / f"{PICKS_PREFIX[team]}_draft_picks.csv")
    return Bundle(rd("team_cap_{s}.csv").set_index("team_slug").loc[team], av,
                  pick(rd("needs_{s}.csv"), "team_slug"),
                  pick(rd("league_targets_{s}.csv"), "buyer"),
                  pick(rd("league_upside_{s}.csv"), "buyer"), rd("roles_{s}.csv"),
                  exceptions_view(exc, team, season), keep,
                  str(av["as_of"].iloc[0]) if "as_of" in av and len(av) else "unknown",
                  picks)


TIER_LABELS = {"untouchable": "Untouchable", "prefer_keep": "Prefer to keep",
               "available": "Can be traded"}     # h7l: not "Available" (Big swings)


def keep_tiers_text(keep: pd.DataFrame) -> dict[str, str]:
    """{'Untouchable': 'SGA, ...', ...} in tier order, for the budget section."""
    out = {}
    if not len(keep) or "tier" not in keep:
        return out
    for tier, label in TIER_LABELS.items():
        names = keep.loc[keep["tier"] == tier, "player_name"].tolist()
        if names:
            out[label] = ", ".join(names)
    return out


def tradable_picks(picks: pd.DataFrame | None, season: str = "2026-27") -> dict:
    """Owned picks a team can trade now: seven drafts ahead at most (CBA). Conditional picks
    are counted separately; protections and the rule against trading firsts in back-to-back
    future drafts are not checked here."""
    if picks is None or not len(picks):
        return {}
    first_year, last_year = int(season[:4]) + 1, int(season[:4]) + 7
    p = picks[(picks["year"] >= first_year) & (picks["year"] <= last_year)]
    out = {}
    for rnd, label in ((1, "firsts"), (2, "seconds")):
        r = p[p["round"] == rnd]
        out[label] = int((r["status"] == "owned").sum())
        out[f"conditional {label}"] = int((r["status"] == "conditional").sum())
    return out


def how_text(route, send_out, uses_keep="", now_option="") -> str:
    """'salary matching: send A + B (from Dec 15) · needs prefer-to-keep: X · possible now...'"""
    s = str(route) + (f": send {send_out}" if isinstance(send_out, str) and send_out else "")
    if isinstance(uses_keep, str) and uses_keep:
        s += f" · needs prefer-to-keep: {uses_keep}"
    if isinstance(now_option, str) and now_option:
        s += f" · {now_option}"
    return s


def budget(b: Bundle, season="2026-27") -> dict:
    cy = cap_year(season)
    apron = int(b.team_cap["apron_salaries"])
    tax_sal = int(b.team_cap["tax_salaries"])
    per_m = luxury_tax(tax_sal + 1_000_000, cy) - luxury_tax(tax_sal, cy)
    return {"apron_salary": apron, "room_second_apron": cy.second_apron - apron,
            "over_first_apron": apron - cy.first_apron, "tax_bill": luxury_tax(tax_sal, cy),
            "tax_per_extra_million": per_m,
            "roster": f"{int(b.team_cap['standard_players'])}/15 standard, "
                      f"{int(b.team_cap['two_way_players'])}/3 two-way"}


def team_name(slug: str) -> str:
    """'philadelphia-76ers' -> 'Philadelphia 76ers', 'la-clippers' -> 'LA Clippers'."""
    words = [w.capitalize() for w in str(slug).split("-")]
    return " ".join("LA" if w == "La" else w for w in words)


def money(x) -> str:
    if pd.isna(x):
        return "—"
    return f"-${abs(x) / 1e6:.1f}M" if x < 0 else f"${x / 1e6:.1f}M"


def tax_text(x) -> str:
    if pd.isna(x):
        return "—"
    return f"+{money(x)}" if x >= 0 else f"saves {money(-x)}"


def coverage_table(team: str, season="2026-27", folder: Path = PROCESSED_DIR) -> pd.DataFrame:
    """The team's coverage rows (src.coverage), both horizons; empty if not built."""
    p = folder / f"coverage_{season}.csv"
    if not p.exists():
        return pd.DataFrame()
    c = pd.read_csv(p)
    return c[c["team_slug"] == team].reset_index(drop=True)


from src.coverage import SITUATION_TEXT as SITUATION  # noqa: E402
from src.team_stats import evidence_text  # noqa: E402

TIER_TEXT_COV = {"need": "Need", "moderate": "Weaker than most", "ok": "Fine",
                 "not enough data": "Not enough data"}


def team_stats_row(team: str, season="2026-27", folder: Path = PROCESSED_DIR) -> dict:
    """The team's row of src.team_stats (h7d), or {} if not built yet."""
    p = folder / f"team_stats_{season}.csv"
    if not p.exists():
        return {}
    t = pd.read_csv(p)
    m = t[t["team_slug"] == team]
    return m.iloc[0].to_dict() if len(m) else {}


def coverage_view(cov: pd.DataFrame, horizon: str, team_stats: dict | None = None
                  ) -> pd.DataFrame:
    """All seven families for one horizon, in display columns, needs first."""
    c = cov[cov["horizon"] == horizon].copy()
    if not len(c):
        return pd.DataFrame()
    order = {"need": 0, "moderate": 1, "not enough data": 2, "ok": 3}
    c = c.assign(_o=c["tier"].map(order)).sort_values(["_o", "league_rank"],
                                                     ascending=[True, False])
    txt = lambda x: x if isinstance(x, str) else ""  # noqa: E731
    return pd.DataFrame({
        "Family": c["label"],
        "Status": [TIER_TEXT_COV.get(t, t) + (" (lower confidence)" if cf == "lower" else "")
                   for t, cf in zip(c["tier"], c.get("confidence", pd.Series("", index=c.index))
                                    .fillna(""))],
        "Situation": c.get("situation", pd.Series("", index=c.index)).fillna("").map(
            lambda x: SITUATION.get(x, "")),
        "Rank": [f"{int(r)} of {int(t)}" for r, t in zip(c["league_rank"], c["teams"])],
        "Covered": [f"{v:.0f} / {a:.0f} mpg" for v, a in zip(c["coverage"],
                                                              c["adequate_mpg"])],
        "Inside the family": [txt(b) + (f" ({txt(n)})" if txt(n) else "")
                              for b, n in zip(c["breakdown"], c["specialist_note"])],
        "Who covers it": c["contributors"].map(txt),
        **({"Team stat (league rank)": [evidence_text(team_stats, f) for f in c["family"]]}
           if team_stats else {})}).reset_index(drop=True)


def need_tags(needs: pd.DataFrame) -> set[str]:
    """Short role labels (as on the cards' tags) that fill one of the team's needs."""
    from src.coverage import LABEL_FAMILY
    from src.ui import short
    if "tier" not in needs:
        return {short(n) for n in needs["need"]}
    fams = set(needs.loc[needs["tier"] == "need", "family"])
    return {short(lab) for lab, f in LABEL_FAMILY.items() if f in fams}


def needs_view(needs: pd.DataFrame, horizon: str) -> pd.DataFrame:
    n = needs[needs["horizon"] == horizon].copy()
    if "tier" in n:
        if not len(n):
            return pd.DataFrame(columns=["Need", "Tier", "Rank", "Covered", "Why"])
        return pd.DataFrame({
            "Need": n["need"], "Tier": n["tier"].map({"need": "Need",
                                                      "moderate": "Weaker than most"}),
            "Rank": [f"{int(r)} of {int(t)}" for r, t in zip(n["league_rank"], n["teams"])],
            "Covered": [f"{c:.0f} / {a:.0f} mpg" for c, a in zip(n["coverage"],
                                                                 n["adequate_mpg"])],
            "Why": n["reason"]}).reset_index(drop=True)
    if not len(n):
        return pd.DataFrame(columns=["Need", "Why", "Lasts"])
    n["Lasts"] = n["short_term_only"].map(lambda s: "until return" if s else "season")
    n["Need"] = n["need"].str.replace("_", " ").str.capitalize()
    return n[["Need", "Lasts", "reason"]].rename(columns={"reason": "Why"})


def can_rescore(t: pd.DataFrame) -> bool:
    """Targets files built before the sliders (step c7) lack the score components."""
    from src.targets import SCORE_COLUMNS
    return all(c in t.columns for c in SCORE_COLUMNS)


def rescore(t: pd.DataFrame, weights: dict, quality_mix: dict,
            cost_mix: dict) -> pd.DataFrame:
    """Re-rank the targets with the app's slider settings."""
    from src.targets import score_targets
    out = score_targets(t, weights, quality_mix, cost_mix)
    return out.sort_values("score", ascending=False).reset_index(drop=True)


def quality_text(q, skill_text) -> str:
    """'72% (Point-of-attack defender 89%)'; older target files have no skill text."""
    if pd.isna(q):
        return "unknown"
    st = skill_text if isinstance(skill_text, str) and skill_text else ""
    return f"{q:.0%}" + (f" ({st})" if st else "")


def targets_view(t: pd.DataFrame) -> pd.DataFrame:
    v = pd.DataFrame({
        "#": range(1, len(t) + 1), "Player": t["player_name"],
        "Team": t["team_slug"].map(team_name) + " (" + t["team_record"].astype(str) + ")",
        "Role": t["role"], "Defense": t["def_primary"], "Salary": t["cap_hit"].map(money),
        "Price": t["price_tier"].str[2:],
        "Moved last deadline": t.get("move_likelihood", pd.Series(float("nan"), index=t.index))
        .map(lambda x: "" if pd.isna(x) else f"{x:.0%} of similar players"),
        "How": [how_text(*x) for x in zip(
            t["route"], t["send_out"],
            t.get("uses_keep", pd.Series("", index=t.index)),
            t.get("now_option", pd.Series("", index=t.index)))],
        "Tax": t["tax_change"].map(tax_text), "Fills": t["fills"].fillna(""),
        "Injury": t.get("injury", pd.Series("", index=t.index)).fillna(""),
        "Quality": [quality_text(q, txt) for q, txt in
                    zip(t["quality_pct"], t.get("skill_text", pd.Series("", index=t.index)))],
        "Score": t["score"].round(2)})
    return v.reset_index(drop=True)


def upside_view(u: pd.DataFrame) -> pd.DataFrame:
    v = pd.DataFrame({
        "#": range(1, len(u) + 1), "Player": u["player_name"],
        "Team": u["team_slug"].map(team_name) + " (" + u["team_record"].astype(str) + ")",
        "Age": u["age"].astype("Int64"),
        "Pick": u["draft_number"].map(lambda n: "undrafted" if pd.isna(n) else f"#{int(n)}")
        + u["draft_year"].map(lambda y: "" if pd.isna(y) else f" ({int(y)})"),
        "Salary": u["cap_hit"].map(money), "Cheap yrs": u["future_years_with_salary"],
        "Price": u["price_tier"].str[2:], "Tax": u["tax_change"].map(tax_text),
        "Why": u["why"], "Score": u["upside_score"].round(2)})
    return v.reset_index(drop=True)


def player_detail(b: Bundle, name: str) -> dict:
    a = b.availability[b.availability["player_name"] == name]
    if not len(a):
        return {}
    a = a.iloc[0]
    r = b.roles[b.roles["player_id"] == a["nba_player_id"]]
    r = r.iloc[0] if len(r) else pd.Series(dtype=object)
    return {
        "name": name, "team": f"{team_name(a['team_slug'])} ({a['team_record']}, {a['posture']})",
        "contract": f"{money(a['cap_hit'])} this season; {int(a['future_years_with_salary'])} "
                    f"more season(s) under contract; next season: {a['next_season_status'] or '—'}",
        "price": f"{a['price_tier'][2:]}: {a['tier_reasons']}",
        "route": how_text(a["route"], a["send_out"], a.get("uses_keep", ""),
                          a.get("now_option", ""))
        + (f"; {a['route_note']}" if isinstance(a["route_note"], str) and a["route_note"] else ""),
        "packages": (f"{int(a['n_packages'])} package(s) passing the tool's implemented cap checks before the deadline"
                     + (f"; others: {a['other_packages']}"
                        if isinstance(a.get("other_packages"), str) and a["other_packages"]
                        else "")) if pd.notna(a.get("n_packages")) and a.get("n_packages")
        else "",
        "tax": tax_text(a["tax_change"]),
        "roster": a["roster_note"] if isinstance(a["roster_note"], str) else "",
        "minutes": f"{a['mpg_now']:.1f} mpg this season" if pd.notna(a["mpg_now"]) else "no minutes this season",
        "minutes_last": f"{a['mpg_last']:.1f} mpg last season" if pd.notna(a["mpg_last"]) else "",
        "offense": f"{r.get('off_primary', '—')}"
                   + (f" / {r['off_secondary']}" if isinstance(r.get("off_secondary"), str)
                      and r.get("off_secondary") else "")
                   + (f" ({r['off_evidence']})" if isinstance(r.get("off_evidence"), str) else ""),
        "defense": f"{r.get('def_primary', '—')}"
                   + (f" ({r['def_evidence']})" if isinstance(r.get("def_evidence"), str) else ""),
        "tradable": "yes" if a["tradable_now"] else f"not until {a['tradable_from']}",
        "deal": deal_text(a),
        "status": STATUS_TEXT.get(a.get("availability"), a.get("availability") or ""),
    }


# step g2: "available" only means nothing we can see takes him off the table
STATUS_TEXT = {"available": "no sign he's off the table (we can't see what his team wants)",
               "unlikely": "unlikely: his team would rather keep him",
               "untouchable": "off the table"}


def deal_text(a) -> str:
    """'1 player + 1 second (Conventional): send ... · 6 of 23 deals ... · note'"""
    def t(x):
        return x if isinstance(x, str) and x.strip() and x != "nan" else ""
    if not t(a.get("deal_shape")):
        return ""
    parts = [f"{a['deal_shape']} ({t(a.get('plausibility'))})"]
    if t(a.get("send_picks")):
        parts.append(f"picks: {a['send_picks']}")
    if t(a.get("picks_note")):
        parts.append(a["picks_note"])
    if t(a.get("precedents")):
        parts.append(a["precedents"])
    return " · ".join(parts)


# --- team page (h1): picker, standings, roster, draft picks -------------------------------

OKC = "oklahoma-city-thunder"


def pick_team(requested, valid, default: str = OKC) -> str:
    """The team in the URL (?team=slug) if it's a real one, else the default."""
    valid = list(valid)
    if isinstance(requested, list):
        requested = requested[0] if requested else None
    if requested in valid:
        return requested
    return default if default in valid or not valid else valid[0]


def standings(season="2026-27", folder: Path = PROCESSED_DIR) -> pd.DataFrame:
    """The standings file plus posture and abbreviation; extras (L10, streak, PPG...) are
    empty when the download didn't have them. Empty frame if there is no file."""
    p = folder / f"standings_{season}.csv"
    if not p.exists():
        return pd.DataFrame()
    from src.availability import team_posture
    from src.ui import TEAM_COLORS
    s = pd.read_csv(p)
    for col in ("home", "road", "l10", "streak", "games_back", "ppg", "opp_ppg", "diff"):
        if col not in s:
            s[col] = pd.NA
    s["posture"] = s["win_pct"].map(team_posture)
    bp = folder / f"budgets_{season}.csv"       # h7f: the postures the targets used
    if bp.exists():
        b = pd.read_csv(bp)
        if "posture" in b:
            s["posture"] = s["team_slug"].map(dict(zip(b["team_slug"], b["posture"]))) \
                .fillna(s["posture"])
    s["abbr"] = s["team_slug"].map(lambda t: TEAM_COLORS.get(t, ("",))[0])
    s["record"] = s["wins"].astype(str) + "-" + s["losses"].astype(str)
    return s.sort_values(["conference", "conference_rank"]).reset_index(drop=True)


def _num(x, fmt="{:.1f}", plus=False) -> str:
    v = pd.to_numeric(x, errors="coerce")
    if pd.isna(v):
        return ""
    return ("+" if plus and v > 0 else "") + fmt.format(v)


def ordinal(n) -> str:
    n = int(n)
    suffix = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def team_strip(st: pd.DataFrame, team: str) -> list[tuple[str, str]]:
    """[(value, label)] for the header: conference rank, L10, streak, PPG, opp PPG, diff.
    Items whose value is missing are left out."""
    if not len(st) or team not in set(st["team_slug"]):
        return []
    r = st.set_index("team_slug").loc[team]
    conf = str(r["conference"])
    items = [(f"{ordinal(r['conference_rank'])}", f"in the {conf}"),
             (str(r["l10"]) if pd.notna(r["l10"]) else "", "last 10"),
             (str(r["streak"]).replace(" ", "") if pd.notna(r["streak"]) else "", "streak"),
             (_num(r["ppg"]), "points"), (_num(r["opp_ppg"]), "allowed"),
             (_num(r["diff"], plus=True), "margin")]
    return [(v, lab) for v, lab in items if v]


def season_stats(folder: Path = PROCESSED_DIR) -> pd.DataFrame:
    p = folder / "season_stats.csv"
    return pd.read_csv(p) if p.exists() else pd.DataFrame()


INJURY_TEXT = {"out_long": "Out (long)", "out_short": "Out", "day_to_day": "Day-to-day"}
OPTION_TEXT = {"player_option": "player option", "team_option": "team option",
               "mutual_option": "mutual option", "non_guaranteed": "non-guaranteed"}


def _through(rows: pd.DataFrame) -> str:
    """Contract rows for one player -> '2028-29 (team option)' / 'this season'."""
    paid = rows[rows["cap_hit"].notna()].sort_values("season")
    if not len(paid):
        return ""
    last = paid.iloc[-1]
    opt = OPTION_TEXT.get(last["status"], "")
    return str(last["season"]) + (f" ({opt})" if opt else "")


def short_date(iso: str) -> str:
    """'2027-03-02' -> 'Mar 2'; anything else comes back unchanged."""
    d = pd.to_datetime(iso, errors="coerce")
    return iso if pd.isna(d) else f"{d:%b} {d.day}"


def roster_view(team: str, season="2026-27", folder: Path = PROCESSED_DIR,
                stats: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per player under contract this season (standard and two-way), most minutes
    first: minutes and box line this season, contract, keep tier and injury."""
    sal = pd.read_csv(folder / f"salaries_{season}.csv")
    act = sal[(sal["team_slug"] == team) & (sal["section"] == "active")]
    now = act[act["season"] == season].drop_duplicates("player_name")
    if not len(now):
        return pd.DataFrame()
    out = pd.DataFrame({"player_name": now["player_name"].values,
                        "player_id": pd.to_numeric(now["nba_player_id"], errors="coerce").values,
                        "pos": now["position"].values, "age": now["age"].values,
                        "cap_hit": now["cap_hit"].values,
                        "two_way": (now["status"] == "two_way").values})
    out["through"] = [_through(act[act["player_name"] == n]) for n in out["player_name"]]
    out.loc[out["two_way"], "through"] = "two-way"

    keep_p = folder / f"keep_tiers_{season}.csv"
    if keep_p.exists():
        k = pd.read_csv(keep_p)
        k = k[k["team_slug"] == team].set_index("player_name")["tier"]
        out["keep"] = out["player_name"].map(k).map(TIER_LABELS).fillna("")
    else:
        out["keep"] = ""

    inj_p = folder / f"injuries_{season}.csv"
    if inj_p.exists():
        inj = pd.read_csv(inj_p)
        inj = inj[inj["team_slug"] == team].drop_duplicates("player_name").set_index("player_name")
        status = out["player_name"].map(inj["status"]).map(INJURY_TEXT)
        back = out["player_name"].map(inj["est_return"])
        out["injury"] = [("" if pd.isna(s) else
                          f"Out, back ~{short_date(b)}" if isinstance(b, str)
                          and s != "Day-to-day" else s)
                         for s, b in zip(status, back)]
    else:
        out["injury"] = ""

    stats = season_stats(folder) if stats is None else stats
    cur = stats[stats["season"] == season] if len(stats) else pd.DataFrame()
    if len(cur):
        cur = cur.drop_duplicates("player_id").set_index("player_id")
        for c in ("gp", "mpg", "pts", "reb", "ast"):
            out[c] = out["player_id"].map(cur[c])
    else:   # no box file yet: minutes from the season-to-date file
        p = folder / f"players_{season}_to_date.csv"
        cur = pd.read_csv(p).drop_duplicates("player_id").set_index("player_id") \
            if p.exists() else pd.DataFrame(columns=["games", "mpg"])
        out["gp"] = out["player_id"].map(cur["games"])
        out["mpg"] = out["player_id"].map(cur["mpg"]).round(1)
        for c in ("pts", "reb", "ast"):
            out[c] = pd.NA
    rs = role_scores(season, folder)
    rows = [role_score_row(rs, pid) for pid in out["player_id"]]
    out["roles_line"] = [roles_line(r) for r in rows]
    out["roles_note"] = [evidence_note(r) for r in rows]
    out = out.sort_values(["two_way", "mpg", "cap_hit"], ascending=[True, False, False],
                          na_position="last").reset_index(drop=True)
    return out


def roster_table(r: pd.DataFrame) -> pd.DataFrame:
    """The roster in display columns."""
    if not len(r):
        return r
    t = pd.DataFrame({
        "Player": r["player_name"], "Pos": r["pos"],
        "Age": pd.to_numeric(r["age"], errors="coerce").astype("Int64"),
        "GP": pd.to_numeric(r["gp"], errors="coerce").astype("Int64"),
        "MPG": pd.to_numeric(r["mpg"], errors="coerce").round(1),
        "PTS": pd.to_numeric(r["pts"], errors="coerce"),
        "REB": pd.to_numeric(r["reb"], errors="coerce"),
        "AST": pd.to_numeric(r["ast"], errors="coerce"),
        "Salary": [money(x) if pd.notna(x) else ("two-way" if tw else "")
                   for x, tw in zip(r["cap_hit"], r["two_way"])],
        "Signed through": r["through"], "Trade status": r["keep"], "Injury": r["injury"]})
    return t.dropna(axis=1, how="all")


_OWED = __import__("re").compile(r"Owed to (\w{3})")
_SWAP = __import__("re").compile(r"swap with (\w{3})")


def _abbr(team: str) -> str:
    from src.ui import TEAM_COLORS
    return TEAM_COLORS.get(team, ("",))[0]


def pick_cells(values: pd.DataFrame, team: str) -> dict[tuple[int, int], list[dict]]:
    """{(year, round): [pick, ...]} for one team. Each pick is a dict:
    kind (own / owed / acquired), label, p (chance it conveys), slot, value, note,
    locked (first the Stepien rule stops them trading). Swap rights on the team's own pick
    show as 'own, swap with X'; the partner's mirror row (counted on the own pick) and picks
    with under a 5% chance are left out."""
    abbr = _abbr(team)
    v = values[values["holder"] == abbr]
    cells: dict[tuple[int, int], list[dict]] = {}
    for _, r in v.sort_values(["year", "round", "original"]).iterrows():
        note = str(r["note"]) if pd.notna(r["note"]) else ""
        own = r["original"] == abbr
        if r["status"] == "forfeit":
            item = {"kind": "owed", "label": "Forfeited"}
        elif own and r["status"] == "owed":
            m = _OWED.search(note)
            item = {"kind": "owed", "label": f"Owed to {m.group(1)}" if m else "Owed away"}
        elif r["p_pick"] < 0.05:
            continue
        else:
            m = _SWAP.search(note) if r["status"] == "swap" else None
            label = ("Own" if own else str(r["original"])) + (
                f", swap with {m.group(1)}" if m else
                " (swap)" if r["status"] == "swap" and not own else "")
            item = {"kind": "own" if own else "acquired", "label": label}
        item.update({"p": float(r["p_pick"]) if pd.notna(r["p_pick"]) else 0.0,
                     "slot": r["exp_slot"], "value": r["value"], "note": note,
                     "conditional": r["status"] == "conditional",
                     "locked": bool(r["round"] == 1 and r["p_pick"] > 0 and not r["tradable"]
                                    and item["kind"] != "owed"),
                     # h7l: Stepien depends on how protections fall: check by hand
                     "verify": str(r.get("stepien", "")) == "verify"})
        cells.setdefault((int(r["year"]), int(r["round"])), []).append(item)
    return cells


def pick_summary(values: pd.DataFrame, team: str) -> dict:
    """Counts for the picks tab heading: likely firsts/seconds (50%+), tradable firsts, value."""
    v = values[(values["holder"] == _abbr(team)) & (values["p_pick"] > 0)]
    first = v["round"] == 1
    return {"firsts": int((first & (v["p_pick"] >= 0.5)).sum()),
            "seconds": int((~first & (v["p_pick"] >= 0.5)).sum()),
            "tradable_firsts": int((first & v["tradable"] & (v["p_pick"] >= 0.5)).sum()),
            "value": float(v["value"].sum())}


def pick_values(season="2026-27", folder: Path = PROCESSED_DIR) -> pd.DataFrame:
    p = folder / f"pick_values_{season}.csv"
    return pd.read_csv(p) if p.exists() else pd.DataFrame()


# --- player viewer (h2): flip-through, percentiles, season lines, trade preview -----------

def step(names: list, current, delta: int):
    """The name `delta` places from `current` in `names`, wrapping around the ends.
    Unknown current -> the first name."""
    if not names:
        return None
    i = names.index(current) if current in names else -delta if delta > 0 else 0
    return names[(i + delta) % len(names)]


SKILL_GROUPS = {
    "Offense": ["creation_ppp", "spot_ppp", "movement_ppp", "finish_ppp", "attack_ppp",
                "post_ppp", "drive_pts", "rel_ts", "ast_pct", "tov_pct", "pullup_efg",
                "cs3_pct", "cs_3pa_36", "ft_pct", "orb_pct"],
    "Defense": ["opp_usg_pctile", "pts_vs_exp", "deflections_36", "stl_per100", "blk_per100",
                "contests_2pt_36", "contests_3pt_36", "rim_diff", "drb_pct"],
}
MIN_MINUTES = 200      # league players with at least this many minutes form the comparison


def skills(season="2026-27", folder: Path = PROCESSED_DIR) -> pd.DataFrame:
    p = folder / f"skills_{season}.csv"
    return pd.read_csv(p) if p.exists() else pd.DataFrame()


def percentile_rows(player_id, sk: pd.DataFrame, minutes: pd.Series | None = None,
                    min_minutes: int = MIN_MINUTES, groups: pd.Series | None = None,
                    within: bool = True) -> list[dict]:
    """One row per skill metric the player has: group, label, value text and percentile
    (0-100, where 100 is best: metrics where lower is better are flipped). The comparison
    group is every player with `min_minutes`+ minutes this season (all players if
    `minutes` is None), and with `within` only his position group (guard / wing / big,
    from `groups`). The player himself is always ranked, even under the cutoff.

    Shooting and efficiency numbers need a minimum number of attempts
    (``src.skills.ATTEMPTS``): under it the row keeps the value but has no percentile
    (``pct`` None, ``small`` = attempts), and such players are left out of everyone
    else's comparison group for that number."""
    from src.skills import ATTEMPTS, METRICS
    if not len(sk) or pd.isna(player_id):
        return []
    me = sk[sk["player_id"] == int(player_id)]
    if not len(me):
        return []
    me = me.iloc[0]
    pool = sk
    if minutes is not None:
        pool = pool[pool["player_id"].map(minutes).fillna(0) >= min_minutes]
    ref = "all players"
    if within and groups is not None:
        mine = groups.get(int(player_id))
        if isinstance(mine, str):
            pool = pool[pool["player_id"].map(groups) == mine]
            ref = f"{mine}s"
    rows = []
    for group, keys in SKILL_GROUPS.items():
        for k in keys:
            col = f"m_{k}"
            if col not in sk or pd.isna(me.get(col)):
                continue
            label, fmt, higher = METRICS[k]
            need, att_col = ATTEMPTS.get(k), f"a_{k}"
            p = pool
            if need and att_col in sk:
                p = pool[pd.to_numeric(pool[att_col], errors="coerce").fillna(0) >= need]
            vals = pd.to_numeric(p[col], errors="coerce").dropna()
            v = float(me[col])
            if not len(vals):
                continue
            mine_att = pd.to_numeric(pd.Series([me.get(att_col)]), errors="coerce").iloc[0]
            row = {"group": group, "metric": k, "label": label, "value": fmt.format(v),
                   "n": int(len(vals)), "ref": ref, "pct": None, "small": None}
            if need and att_col in sk and (pd.isna(mine_att) or mine_att < need):
                row["small"] = 0 if pd.isna(mine_att) else int(mine_att)
            else:
                below = (vals < v).sum() + 0.5 * (vals == v).sum()
                pct = 100 * below / len(vals)
                row["pct"] = round(pct if higher else 100 - pct)
            rows.append(row)
    return rows


def role_scores(season="2026-27", folder: Path = PROCESSED_DIR) -> pd.DataFrame:
    """0-100 role scores (src.role_scores), or empty if not built yet."""
    p = folder / f"role_scores_{season}.csv"
    return pd.read_csv(p) if p.exists() else pd.DataFrame()


def position_groups(rs: pd.DataFrame) -> pd.Series | None:
    """player_id -> guard / wing / big, from the role-score file."""
    if not len(rs) or "pos_group" not in rs:
        return None
    return rs.dropna(subset=["pos_group"]).set_index("player_id")["pos_group"]


def role_score_row(rs: pd.DataFrame, player_id) -> pd.Series | None:
    if not len(rs) or player_id is None or pd.isna(player_id):
        return None
    m = rs[rs["player_id"] == int(float(player_id))]
    return m.iloc[0] if len(m) else None


def roles_line(r: pd.Series | None, n: int = 2) -> str:
    """'Creation 85 · Connecting 85' (his strongest roles), for roster tiles."""
    from src.role_scores import top_roles
    if r is None:
        return ""
    return " · ".join(f"{lab} {v}" for lab, v in top_roles(r, n=n))


def evidence_note(r: pd.Series | None) -> str:
    """'' when both sides are Established; otherwise a short note on the sample."""
    if r is None:
        return ""
    parts = []
    for side, name in (("off", "offense"), ("def", "defense")):
        ev = r.get(f"{side}_evidence")
        if isinstance(ev, str) and ev and ev != "Established":
            older = bool(r.get(f"{side}_mostly_prior"))
            parts.append(f"{name}: {ev.lower()}" + (" (mostly 2024-25)" if older else ""))
    return "; ".join(parts)


def season_lines(stats: pd.DataFrame, player_id) -> pd.DataFrame:
    """This season and last, per game, newest first, in display columns."""
    if not len(stats) or pd.isna(player_id):
        return pd.DataFrame()
    s = stats[stats["player_id"] == int(player_id)].sort_values("season", ascending=False)
    if not len(s):
        return pd.DataFrame()
    pct = lambda c: (s[c] * 100).round(1)  # noqa: E731
    return pd.DataFrame({
        "Season": s["season"], "Team": s["team"], "GP": s["gp"].astype("Int64"),
        "MPG": s["mpg"], "PTS": s["pts"], "REB": s["reb"], "AST": s["ast"], "STL": s["stl"],
        "BLK": s["blk"], "TOV": s["tov"], "FG%": pct("fg_pct"), "3PA": s["fg3a"],
        "3P%": pct("fg3_pct"), "FT%": pct("ft_pct"), "TS%": pct("ts_pct"),
        "+/-": s["plus_minus"]}).dropna(axis=1, how="all").reset_index(drop=True)


_WHEN = __import__("re").compile(r"\s*\((?:from|after|until)[^)]*\)\s*$")


def outgoing_names(send_out) -> list[str]:
    """'A + B + C (from Jan 8)' -> ['A', 'B', 'C']."""
    if not isinstance(send_out, str) or not send_out.strip():
        return []
    return [n.strip() for n in _WHEN.sub("", send_out).split(" + ") if n.strip()]


def returns_lookup(team, names: list[str], season="2026-27",
                   folder: Path = PROCESSED_DIR) -> list[dict]:
    """h7j: rows for the players a seller sends back (salary and minutes from the keep
    tiers file; position left blank if unknown)."""
    p = folder / f"keep_tiers_{season}.csv"
    k = pd.read_csv(p) if p.exists() else pd.DataFrame(columns=["team_slug", "player_name"])
    k = k[k["team_slug"] == team].set_index("player_name")
    return [{"player_name": n, "pos": "", "new": True,
             "mpg": k["mpg_now"].get(n) if "mpg_now" in k else None,
             "cap_hit": k["cap_hit"].get(n) if "cap_hit" in k else None}   # h7m: None = unknown
            for n in names]


def incoming_charge(target) -> tuple[float, bool]:
    """h7m (B4): the incoming player's cap charge and whether it is known. A listed cap hit
    is used as is. A two-way contract carries no cap or tax charge, so a missing salary on
    the two-way route counts as $0. Any other missing salary is unknown (not $0)."""
    v = target.get("cap_hit")
    if v is not None and not pd.isna(v):
        return float(v), True
    if str(target.get("route") or "").startswith("two-way"):
        return 0.0, True
    return 0.0, False


def trade_preview(b: Bundle, target, roster: pd.DataFrame, season="2026-27") -> dict:
    """What the buyer looks like if the deal on the card happens, using only the deal's
    own pieces: who goes out, who comes in, and the money. No minutes projection.

    Returns before/after rosters (standard contracts, most minutes first), apron and tax
    salary, tax bill, room under the second apron, roster count, needs filled and picks."""
    cy = cap_year(season)
    traded = outgoing_names(target.get("send_out"))
    waive = target.get("waive")              # h7e2: waived to open a roster spot; his
    waived = outgoing_names(waive) if isinstance(waive, str) else []   # salary stays
    out = traded + waived
    std = roster[~roster["two_way"]] if len(roster) else roster
    gone = std[std["player_name"].isin(out)]
    out_salary = float(std.loc[std["player_name"].isin(traded), "cap_hit"].fillna(0).sum())
    in_salary, known = incoming_charge(target)
    count0 = int(b.team_cap["standard_players"])
    incoming = [{"player_name": target.get("player_name"), "pos": target.get("position"),
                 "mpg": target.get("mpg_now"), "cap_hit": target.get("cap_hit"), "new": True}]
    back = outgoing_names(target.get("returns"))      # h7j: players coming back too
    if back:
        their = returns_lookup(target.get("team_slug"), back, season)
        incoming += their
        caps = [r["cap_hit"] for r in their]
        known = known and not any(c is None or pd.isna(c) for c in caps)
        in_salary += float(sum(c for c in caps if c is not None and not pd.isna(c)))
    apron0, tax0 = int(b.team_cap["apron_salaries"]), int(b.team_cap["tax_salaries"])
    if known:
        apron1, tax1 = apron0 + in_salary - out_salary, tax0 + in_salary - out_salary
    else:                       # h7m (B4): an unknown salary is shown as unknown, never as $0
        apron1 = tax1 = None
    keep = std[~std["player_name"].isin(out)][["player_name", "pos", "mpg", "cap_hit"]]
    after = pd.concat([keep.assign(new=False), pd.DataFrame(incoming)], ignore_index=True)
    after = after.sort_values("mpg", ascending=False, na_position="last").reset_index(drop=True)
    fills = [f.strip() for f in str(target.get("fills") or "").split(";") if f.strip()]
    picks = target.get("send_picks")
    return {
        "before": std[["player_name", "pos", "mpg", "cap_hit"]].assign(
            leaving=std["player_name"].isin(out)).reset_index(drop=True),
        "after": after, "out": out, "missing_out": [n for n in out if n not in
                                                     set(gone["player_name"])],
        "out_salary": out_salary, "in_salary": in_salary if known else None,
        "apron": (apron0, apron1), "tax_salary": (tax0, tax1),
        "tax_bill": (luxury_tax(tax0, cy), luxury_tax(tax1, cy) if known else None),
        "room_second_apron": (cy.second_apron - apron0,
                              cy.second_apron - apron1 if known else None),
        "roster": (count0, count0 - len(gone) + len(back) + (
            0 if str(target.get("route")).startswith("two-way") else 1)),
        "fills": fills, "picks": picks if isinstance(picks, str) and picks else "",
        "route": str(target.get("route") or ""),
    }


def minutes_now(season="2026-27", folder: Path = PROCESSED_DIR) -> pd.Series | None:
    """player_id -> minutes played this season (for the percentile comparison group)."""
    p = folder / f"players_{season}_to_date.csv"
    if not p.exists():
        return None
    d = pd.read_csv(p).drop_duplicates("player_id")
    return d.set_index("player_id")["minutes"]


# --- URL state (h3): ?team=…&player=…&list=…&price=…&how=…&maxsal=…&w=… -------------------
# Clicking a card is a link, so the page reloads; everything the page needs to come back the
# same way lives in the URL. Defaults are left out to keep links short.

WEIGHT_KEYS = ["need", "quality", "cost", "skill", "price", "tax", "move"]


def encode_state(price: list, all_price: list, how: list, all_how: list, maxsal: float,
                 maxsal_default: float, weights: list[int] | None = None,
                 weights_default: list[int] | None = None) -> dict:
    """Filter and weight settings -> query-string fields (only what differs from default).
    price: tier labels ('3 several...') stored by their leading digit; how: route names
    stored by position in the sorted list of routes."""
    out = {}
    if sorted(price) != sorted(all_price):
        out["price"] = "".join(sorted(str(p)[0] for p in price)) or "none"
    if sorted(how) != sorted(all_how):
        out["how"] = ",".join(str(all_how.index(h)) for h in how if h in all_how) or "none"
    if abs(float(maxsal) - float(maxsal_default)) > 1e-9:
        out["maxsal"] = f"{float(maxsal):g}"
    if weights is not None and weights != weights_default:
        out["w"] = "-".join(str(int(w)) for w in weights)
    return out


def decode_price(value, all_price: list) -> list:
    if not value:
        return list(all_price)
    return [p for p in all_price if str(p)[0] in str(value)]


def decode_how(value, all_how: list) -> list:
    if not value:
        return list(all_how)
    idx = {int(x) for x in str(value).split(",") if x.strip().isdigit()}
    return [h for i, h in enumerate(all_how) if i in idx]


def decode_maxsal(value, default: float, top: float) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return default
    return min(max(v, 0.0), top)


def decode_weights(value, default: list[int]) -> list[int]:
    try:
        w = [int(x) for x in str(value).split("-")]
    except (TypeError, ValueError):
        return list(default)
    return w if len(w) == len(default) and all(0 <= x <= 100 for x in w) else list(default)


def player_link(team: str, player_id, kind: str, state: dict) -> str:
    """'?team=…&list=targets&player=1630541&price=23' for a card's link."""
    from urllib.parse import urlencode
    if pd.isna(player_id):
        return ""
    q = {"team": team, "list": kind, "player": str(int(player_id)), **state}
    return "?" + urlencode(q)


def find_player(pool: pd.DataFrame, player_id) -> int | None:
    """Position of the player in the list, or None."""
    try:
        pid = int(float(player_id))
    except (TypeError, ValueError):
        return None
    ids = pd.to_numeric(pool["nba_player_id"], errors="coerce").tolist() if len(pool) else []
    return ids.index(pid) if pid in ids else None


# --- team panel (h3b) -------------------------------------------------------------------

ROTATION_SIZE = 9


def roster_groups(roster: pd.DataFrame, n: int = ROTATION_SIZE) -> dict[str, pd.DataFrame]:
    """Split the roster like a depth chart: rotation (top n healthy standard players by
    minutes), bench (other healthy standard players), out (injured, not day-to-day) and
    two-way. Keeps the roster's order (most minutes first)."""
    if not len(roster):
        return {k: roster for k in ("rotation", "bench", "out", "two_way")}
    out = roster["injury"].fillna("").str.startswith("Out")
    tw = roster["two_way"].astype(bool)
    healthy = roster[~out & ~tw]
    return {"rotation": healthy.head(n), "bench": healthy.iloc[n:],
            "out": roster[out & ~tw], "two_way": roster[tw]}


def short_through(text) -> str:
    """'2030-31 (player option)' -> "thru '31 PO"; 'two-way' stays; '' -> ''."""
    if not isinstance(text, str) or not text:
        return ""
    if text == "two-way":
        return text
    m = __import__("re").match(r"(\d{4})-(\d{2})(?: \(([a-z-]+))?", text)
    if not m:
        return text
    opt = {"player": "PO", "team": "TO", "mutual": "MO", "non-guaranteed": "NG"}.get(
        m.group(3) or "", "")
    return f"thru '{m.group(2)}" + (f" {opt}" if opt else "")


def standings_window(st: pd.DataFrame, team: str, around: int = 2) -> pd.DataFrame:
    """The team's conference, `around` places either side of it (always 2*around+1 rows
    when the conference is big enough)."""
    if not len(st) or team not in set(st["team_slug"]):
        return pd.DataFrame()
    conf = st.loc[st["team_slug"] == team, "conference"].iloc[0]
    c = st[st["conference"] == conf].sort_values("conference_rank").reset_index(drop=True)
    i = int(c.index[c["team_slug"] == team][0])
    lo = max(0, min(i - around, len(c) - (2 * around + 1)))
    return c.iloc[lo:lo + 2 * around + 1].reset_index(drop=True)


# --- pages (h3c): ?page=targets (default) | team ----------------------------------------

PAGES = ("targets", "team", "about")
FILTER_KEYS = ("price", "how", "maxsal", "w", "ts")


def pick_page(value) -> str:
    if isinstance(value, list):
        value = value[0] if value else None
    return value if value in PAGES else "targets"


def url_filters(qp) -> dict:
    """The filter/weight fields already in the URL, passed along unchanged."""
    return {k: qp[k] for k in FILTER_KEYS if k in qp}


def default_weights() -> list[int]:
    from src.targets import COST_MIX, QUALITY_MIX, WEIGHTS
    return [int(WEIGHTS["need"] * 100), int(WEIGHTS["quality"] * 100),
            int(WEIGHTS["cost"] * 100), int(QUALITY_MIX["skill"] * 100),
            round(COST_MIX["price"] * 100), round(COST_MIX["tax"] * 100),
            round(COST_MIX["move"] * 100)]


def targets_from_url(targets: pd.DataFrame, qp, demand: pd.Series | None = None) -> pd.DataFrame:
    """The ranked, filtered target list the Targets page would show for these URL settings
    (used when a targets pop-up is opened while another page is showing)."""
    t = targets.copy()
    if not len(t):
        return t
    if can_rescore(t):
        w = decode_weights(qp.get("w"), default_weights())
        t = rescore(t, {"need": w[0], "quality": w[1], "cost": w[2]},
                    {"skill": w[3], "pie": 100 - w[3]},
                    {"price": w[4], "tax": w[5], "move": w[6]})
    tiers = sorted(t["price_tier"].dropna().unique())
    routes = sorted(t["route"].dropna().unique())
    top = float(round(t["cap_hit"].max() / 1e6 + 0.5))
    keep = (t["price_tier"].isin(decode_price(qp.get("price"), tiers))
            & t["route"].isin(decode_how(qp.get("how"), routes))
            & (t["cap_hit"] <= decode_maxsal(qp.get("maxsal"), top, top) * 1e6))
    if demand is None:
        return t[keep]
    return order_targets(t[keep], demand, own_top_ids(targets), qp.get("ts") == "1")


# --- demand across the league (h4) ------------------------------------------------------

TOP_N = 10
STAR_PRICE_TEXT = "Real asset"          # big_swings.STAR_PRICE, the card's short form
STAR_PRICE_NOTE = "firsts or young players"
TEAM_SPECIFIC_STRENGTH = 0.25   # score points off per 100% of teams chasing him (h4 check)


def league_swings(season="2026-27", folder: Path = PROCESSED_DIR) -> pd.DataFrame:
    """h7g: sellers' core players each buyer could go after (src.big_swings)."""
    p = folder / f"league_swings_{season}.csv"
    return pd.read_csv(p) if p.exists() else pd.DataFrame()


def swings_for(team: str, all_swings: pd.DataFrame) -> pd.DataFrame:
    if not len(all_swings) or "buyer" not in all_swings:
        return pd.DataFrame()
    s = all_swings[all_swings["buyer"] == team]
    return s.sort_values("score", ascending=False).reset_index(drop=True)


def could_sell_view(team: str, all_swings: pd.DataFrame, season="2026-27",
                    folder: Path = PROCESSED_DIR) -> pd.DataFrame:
    """h7g, a seller's Team page: its core players 26+, and the buyers each one fits."""
    from src.big_swings import could_sell
    p = folder / f"keep_tiers_{season}.csv"
    if not p.exists():
        return pd.DataFrame()
    c = could_sell(team, pd.read_csv(p), all_swings)
    if not len(c):
        return c
    abbr = lambda t: _abbr(t) or t  # noqa: E731
    return pd.DataFrame({
        "Player": c["player_name"],
        "Age": c["age"].astype("Int64"),
        "Salary": c["cap_hit"].map(money),
        "MPG": c["mpg"].round(1),
        "Status": c["status"],
        "Teams it fits": c["fits"],
        "Best fits": c["buyers"].map(lambda b: ", ".join(abbr(x) for x in b[:6])
                                     + (f" +{len(b) - 6}" if len(b) > 6 else "")),
        "Why he's in the pool": c["why"]})


def league_targets(season="2026-27", folder: Path = PROCESSED_DIR) -> pd.DataFrame:
    p = folder / f"league_targets_{season}.csv"
    return pd.read_csv(p) if p.exists() else pd.DataFrame()


def demand_counts(all_targets: pd.DataFrame, n: int = TOP_N) -> pd.Series:
    """nba_player_id -> how many teams have him in their top n (default ranking)."""
    if not len(all_targets):
        return pd.Series(dtype=int)
    top = (all_targets.sort_values("score", ascending=False).groupby("buyer").head(n))
    ids = pd.to_numeric(top["nba_player_id"], errors="coerce").dropna().astype("int64")
    return ids.value_counts()


def add_demand(t: pd.DataFrame, demand: pd.Series, own_top: set | None = None) -> pd.DataFrame:
    """Adds `demand` (teams with him in their top 10) and `demand_other` (other teams)."""
    t = t.copy()
    ids = pd.to_numeric(t["nba_player_id"], errors="coerce")
    t["demand"] = ids.map(demand).fillna(0).astype(int)
    own = ids.isin(own_top or set()).astype(int)
    t["demand_other"] = (t["demand"] - own).clip(lower=0)
    return t


def team_specific(t: pd.DataFrame, n_teams: int = 30,
                  strength: float = TEAM_SPECIFIC_STRENGTH) -> pd.DataFrame:
    """Reorder so players fewer teams are chasing move up: score minus strength x the share
    of teams with him in their top 10. Needs `demand` (add_demand). Who is realistic and
    each player's own score are unchanged; only the order moves."""
    if "demand" not in t or not len(t):
        return t
    adj = t["score"] - strength * t["demand"] / n_teams
    return t.assign(_adj=adj).sort_values("_adj", ascending=False).drop(columns="_adj")


def most_in_demand(all_targets: pd.DataFrame, n: int = TOP_N, k: int = 12) -> pd.DataFrame:
    """The k players in the most teams' top n, with team, salary, price and role."""
    d = demand_counts(all_targets, n)
    if not len(d):
        return pd.DataFrame()
    info = (all_targets.assign(nba_player_id=pd.to_numeric(all_targets["nba_player_id"],
                                                           errors="coerce"))
            .drop_duplicates("nba_player_id").set_index("nba_player_id"))
    top = d.head(k)
    return pd.DataFrame({
        "Player": info.loc[top.index, "player_name"].values,
        "Team": [team_name(x) for x in info.loc[top.index, "team_slug"]],
        "Top-10 target for": [f"{c} teams" for c in top.values],
        "Salary": [money(x) for x in info.loc[top.index, "cap_hit"]],
        "Price": [str(x)[2:] for x in info.loc[top.index, "price_tier"]],
        "Role": info.loc[top.index, "role"].values,
    })


def order_targets(t: pd.DataFrame, demand: pd.Series, own_top: set,
                  team_specific_on: bool = False) -> pd.DataFrame:
    """Final order for the page: demand columns added, the team-specific reorder if on,
    and players who'd come in on a two-way slot moved after everyone else (they stay in
    the list and the table, but don't fill the top cards)."""
    t = add_demand(t, demand, own_top)
    if team_specific_on:
        t = team_specific(t)
    two_way = t["route"].eq("two-way slot")
    return pd.concat([t[~two_way], t[two_way]])


CALL_COLS = ["nba_player_id", "player_name", "team_slug", "team_record", "age", "role",
             "cap_hit", "price_tier", "n_teams", "best_rank", "teams"]
UPSIDE_CALL_COLS = ["nba_player_id", "player_name", "team_slug", "team_record", "age",
                    "cap_hit", "draft_year", "draft_number", "future_years_with_salary", "why",
                    "n_teams", "teams"]


def _ranked_in_lists(lists: pd.DataFrame, team: str, score: str, n: int | None):
    """Rows of `lists` (one per buyer and player) for `team`'s players on other buyers'
    lists, with ``rank``: his place in that buyer's list, by `score` (as the buyer's page
    orders it), ties by player id. n: only the top n of each list (None: the whole list)."""
    if not len(lists) or not {"buyer", "team_slug", score} <= set(lists):
        return None
    a = lists.assign(nba_player_id=pd.to_numeric(lists["nba_player_id"], errors="coerce"))
    a = a.dropna(subset=["nba_player_id"])
    a = a.assign(nba_player_id=a["nba_player_id"].astype("int64"))
    a = a.sort_values(["buyer", score, "nba_player_id"], ascending=[True, False, True],
                      kind="mergesort")
    a = a.assign(rank=a.groupby("buyer").cumcount() + 1)
    keep = (a["team_slug"] == team) & (a["buyer"] != team)
    if n is not None:
        keep &= a["rank"] <= n
    top = a[keep]
    return top if len(top) else None


def _per_player(top: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """One row per player: his first row's details, n_teams, best_rank and teams, a list of
    (buyer slug, rank) best rank first; ordered by n_teams, best rank, name, then id."""
    rows = []
    for pid, g in top.groupby("nba_player_id", sort=False):
        g = g.sort_values(["rank", "buyer"], kind="mergesort")
        r = g.iloc[0]
        rows.append({**{c: r.get(c) for c in cols}, "nba_player_id": int(pid),
                     "n_teams": len(g), "best_rank": int(g["rank"].min()),
                     "teams": list(zip(g["buyer"], g["rank"].astype(int)))})
    out = pd.DataFrame(rows)
    return out.sort_values(["n_teams", "best_rank", "player_name", "nba_player_id"],
                           ascending=[False, True, True, True],
                           kind="mergesort").reset_index(drop=True)


def who_could_call(all_targets: pd.DataFrame, team: str, n: int = TOP_N) -> pd.DataFrame:
    """h7z2, a seller's 'Who could call' tab, Help now: its players in other teams' top n,
    read from the league target lists in their default order (score, as built; the page's
    filters and weights don't touch it). Nothing is re-scored.

    One row per player: ``n_teams`` (other teams with him in their top n), ``best_rank`` and
    ``teams``, a list of (buyer slug, rank) best rank first. Ranks within a buyer are by score,
    ties broken by player id; players are ordered by n_teams, then best rank, then name, then
    id, so the order never depends on file order."""
    top = _ranked_in_lists(all_targets, team, "score", n)
    if top is None:
        return pd.DataFrame(columns=CALL_COLS)
    return _per_player(top, CALL_COLS)[CALL_COLS]


def who_could_call_stars(all_swings: pd.DataFrame, team: str) -> pd.DataFrame:
    """h7z2, Stars: the seller's core players on other teams' Big swings lists (the league
    file as built: contenders and middle teams), with each list's rank. Same columns and
    order as who_could_call; ``star_price`` too."""
    cols = CALL_COLS + ["star_price"]
    top = _ranked_in_lists(all_swings, team, "score", None)
    if top is None:
        return pd.DataFrame(columns=cols)
    out = _per_player(top, cols)
    out["star_price"] = STAR_PRICE_TEXT
    return out[cols]


def who_could_call_upside(all_upside: pd.DataFrame, team: str) -> pd.DataFrame:
    """h7z2, Upside: the seller's young players on other teams' upside lists. These lists are
    close to league-wide, so only the count and the upside reason are kept, no ranks."""
    top = _ranked_in_lists(all_upside, team, "upside_score", None)
    if top is None:
        return pd.DataFrame(columns=UPSIDE_CALL_COLS)
    out = _per_player(top, UPSIDE_CALL_COLS)
    out = out.sort_values(["n_teams", "player_name", "nba_player_id"],
                          ascending=[False, True, True], kind="mergesort")
    return out[UPSIDE_CALL_COLS].reset_index(drop=True)


def league_upside(season="2026-27", folder: Path = PROCESSED_DIR) -> pd.DataFrame:
    p = folder / f"league_upside_{season}.csv"
    return pd.read_csv(p) if p.exists() else pd.DataFrame()


def calls_pool(calls, roster_pool: pd.DataFrame) -> pd.DataFrame:
    """The pop-up list for Who could call: his roster rows (so the pop-up shows him as this
    team's player), in the cards' order; with several sections (a list of frames), in section
    order, each player once. A player not on the roster file is left out."""
    if isinstance(calls, (list, tuple)):
        calls = (pd.concat([c[["nba_player_id"]] for c in calls if len(c)], ignore_index=True)
                 .drop_duplicates() if any(len(c) for c in calls) else pd.DataFrame())
    if not len(calls) or not len(roster_pool):
        return roster_pool.iloc[0:0]
    order = {int(p): i for i, p in enumerate(calls["nba_player_id"])}
    ids = pd.to_numeric(roster_pool["nba_player_id"], errors="coerce")
    rp = roster_pool[ids.isin(order)]
    return (rp.assign(_o=ids[ids.isin(order)].map(order)).sort_values("_o", kind="mergesort")
            .drop(columns="_o").reset_index(drop=True))


def calls_table(calls: pd.DataFrame, lists: str = "top 10") -> pd.DataFrame:
    """The table under a Who could call section (Stars or Help now)."""
    from src.ui import PRICE
    return pd.DataFrame({
        "Player": calls["player_name"],
        "Age": pd.to_numeric(calls["age"], errors="coerce").round().astype("Int64"),
        "Salary": pd.to_numeric(calls["cap_hit"], errors="coerce") / 1e6,
        "Estimated price": calls["price_tier"].map(lambda x: PRICE.get(str(x)[:1], "")),
        ("Top-10 for" if lists == "top 10" else "On lists of"): calls["n_teams"].astype(int),
        "Teams (their rank)": calls["teams"].map(
            lambda ts: ", ".join(f"{_abbr(b) or b} #{k}" for b, k in ts))})


def own_top_ids(targets: pd.DataFrame, n: int = TOP_N) -> set:
    top = targets.sort_values("score", ascending=False).head(n)
    return set(pd.to_numeric(top["nba_player_id"], errors="coerce").dropna().astype("int64"))
