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
               "available": "Available"}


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


def needs_view(needs: pd.DataFrame, horizon: str) -> pd.DataFrame:
    n = needs[needs["horizon"] == horizon].copy()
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
        "packages": (f"{int(a['n_packages'])} legal package(s) before the deadline"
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
    }
