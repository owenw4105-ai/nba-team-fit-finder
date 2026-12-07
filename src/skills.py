"""Role skill scores: how good a player is at the role he plays (roadmap step 2).

Roles (``src.roles``) say *what* a player does. This says *how well*: for every offensive
and defensive role, a few metrics that matter for that role, each turned into a
percentile among the players who have that role (primary or secondary), then averaged
and ranked again within the role. So "Spot-up spacer, 82nd percentile" means better than
82% of spot-up spacers on catch-and-shoot 3s, spot-up efficiency, volume and FT%.

**Seasons** are blended like the roles: counts as ``last + 2 x current``; rates that only
come as rates (TS%, AST%, TOV%, ORB%) are averaged with the same weights by minutes.

**Small samples** are pulled toward the league average before ranking ("shrinkage"):
``(made + K x league rate) / (attempts + K)``. ``K`` is how many attempts it takes before a
player's own number counts as much as the league average (e.g. 150 catch-and-shoot 3s).
A guard who is 9-for-15 doesn't outrank a 40% shooter on 400 attempts.

**Shooting** follows the 2026-12-06 discussion: relative TS% (TS minus league average) for
creators and finishers; shot-specific numbers (catch-and-shoot 3P%, FT%, volume) for
shooters. Defensive numbers are thinner and partly last season only (matchups, blocks).

Not used by the ranking or the app yet: Owen reviews the lists first.

Usage:  python -m src.skills
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_ingestion import PROCESSED_DIR, PROJECT_ROOT
from src.roles import DEFENSE, OFFENSE

SEASON, LAST = "2026-27", "2025-26"
W = 2.0                      # current-season weight, same as src.roles.CURRENT_WEIGHT
MIN_COMPONENTS = 0.5         # need at least half a role's metrics to get a score

# Shrinkage strength K per metric (attempts / possessions / drives).
K = {"ppp": 75, "cs3": 150, "ft": 50, "pullup": 100, "rim": 100, "drive": 100}

# metric -> (label for the evidence text, format, higher_is_better)
METRICS = {
    "creation_ppp": ("iso+PnR pts/poss", "{:.2f}", True),
    "post_ppp": ("post-up pts/poss", "{:.2f}", True),
    "spot_ppp": ("spot-up pts/poss", "{:.2f}", True),
    "movement_ppp": ("off-screen+handoff pts/poss", "{:.2f}", True),
    "finish_ppp": ("roll+cut+putback pts/poss", "{:.2f}", True),
    "attack_ppp": ("cut+transition pts/poss", "{:.2f}", True),
    "drive_pts": ("pts per drive", "{:.2f}", True),
    "rel_ts": ("TS% vs league", "{:+.1%}", True),
    "ast_pct": ("AST%", "{:.0f}%", True),
    "tov_pct": ("TOV%", "{:.0f}%", False),
    "pullup_efg": ("pull-up eFG%", "{:.0%}", True),
    "cs3_pct": ("C&S 3P%", "{:.1%}", True),
    "cs_3pa_36": ("C&S 3PA/36", "{:.1f}", True),
    "ft_pct": ("FT%", "{:.0%}", True),
    "orb_pct": ("ORB%", "{:.0f}%", True),
    "opp_usg_pctile": ("assignment difficulty pctile", "{:.0%}", True),
    "pts_vs_exp": ("pts allowed vs expected /100", "{:+.1f}", False),
    "deflections_36": ("deflections/36", "{:.1f}", True),
    "stl_per100": ("stl/100", "{:.1f}", True),
    "blk_per100": ("blk/100", "{:.1f}", True),
    "contests_2pt_36": ("2PT contests/36", "{:.1f}", True),
    "contests_3pt_36": ("3PT contests/36", "{:.1f}", True),
    "rim_diff": ("opp rim FG% vs normal", "{:+.1%}", False),
    "drb_pct": ("DRB%", "{:.0f}%", True),
}

# role key -> metrics that measure how well he does it
ROLE_METRICS = {
    "primary_creator": ["creation_ppp", "rel_ts", "ast_pct", "tov_pct", "pullup_efg"],
    "offensive_hub": ["creation_ppp", "rel_ts", "ast_pct", "tov_pct", "pullup_efg"],
    "secondary_creator": ["creation_ppp", "rel_ts", "ast_pct", "tov_pct", "pullup_efg"],
    "post_hub": ["post_ppp", "rel_ts", "ast_pct", "tov_pct"],
    "movement_shooter": ["movement_ppp", "cs3_pct", "cs_3pa_36", "ft_pct"],
    "spot_up_spacer": ["spot_ppp", "cs3_pct", "cs_3pa_36", "ft_pct"],
    "stretch_big": ["cs3_pct", "cs_3pa_36", "spot_ppp", "ft_pct"],
    "roll_lob_big": ["finish_ppp", "rel_ts", "orb_pct"],
    "slasher_cutter": ["attack_ppp", "drive_pts", "rel_ts"],
    "connector": ["ast_pct", "tov_pct", "rel_ts"],
    "point_of_attack": ["opp_usg_pctile", "pts_vs_exp", "deflections_36"],
    "rim_protector": ["rim_diff", "blk_per100", "contests_2pt_36"],
    "perimeter_contester": ["contests_3pt_36", "deflections_36", "pts_vs_exp"],
    "mobile_big": ["contests_3pt_36", "rim_diff", "pts_vs_exp"],
    "help_rebounder": ["drb_pct", "rim_diff", "blk_per100"],
    "hands_gambler": ["deflections_36", "stl_per100", "pts_vs_exp"],
}
LABEL_TO_KEY = {v[0]: k for k, v in {**OFFENSE, **DEFENSE}.items()}


# --- helpers (pure) -------------------------------------------------------------------------

def shrunk_rate(made: pd.Series, att: pd.Series, k: float) -> pd.Series:
    """(made + k * league rate) / (att + k); missing when the player has no attempts."""
    made, att = made.fillna(0), att.fillna(0)
    league = made.sum() / att.sum() if att.sum() > 0 else np.nan
    return ((made + k * league) / (att + k)).where(att > 0)


def blend(last: pd.DataFrame | None, cur: pd.DataFrame | None, cols: list[str],
          key: str = "player_id", w: float | None = None) -> pd.DataFrame:
    """Counts summed as last + W * current (or ``w``), one row per player."""
    def pick(df, scale):
        if df is None or not len(df):
            return pd.DataFrame(columns=cols)
        d = df.drop_duplicates(key).set_index(key)[cols]
        return d.apply(pd.to_numeric, errors="coerce") * scale
    out = pick(last, 1.0).add(pick(cur, W if w is None else w), fill_value=0)
    out.index = out.index.astype("int64")
    out.index.name = "player_id"
    return out


def weighted_rate(last: pd.Series, last_min: pd.Series, cur: pd.Series,
                  cur_min: pd.Series) -> pd.Series:
    """Minutes-weighted average of a rate across seasons, current season x W."""
    idx = last.index.union(cur.index)
    a, am = last.reindex(idx), last_min.reindex(idx).fillna(0).where(last.reindex(idx).notna(), 0)
    b, bm = cur.reindex(idx), W * cur_min.reindex(idx).fillna(0).where(cur.reindex(idx).notna(), 0)
    tot = am + bm
    return ((a.fillna(0) * am + b.fillna(0) * bm) / tot).where(tot > 0)


def play_type_ppp(pt_last, pt_cur, types: list[str], k: float = K["ppp"]) -> pd.Series:
    def sub(df):
        return None if df is None else df[df["play_type"].isin(types)].groupby(
            "player_id", as_index=False)[["pts", "poss"]].sum()
    b = blend(sub(pt_last), sub(pt_cur), ["pts", "poss"])
    return shrunk_rate(b["pts"], b["poss"], k)


def percentile_within(values: pd.Series, higher_is_better: bool) -> pd.Series:
    """0-1 rank among the non-missing values (0.5 = middle of the group)."""
    v = values if higher_is_better else -values
    return v.rank(pct=True, method="average")


# --- metrics --------------------------------------------------------------------------------

def build_metrics(d: dict) -> pd.DataFrame:
    """One row per player, every metric in METRICS (missing where there's no data)."""
    pt_l, pt_c = d["pt_last"], d["pt_cur"]
    m = pd.DataFrame({
        "creation_ppp": play_type_ppp(pt_l, pt_c, ["isolation", "pnr_ball_handler"]),
        "post_ppp": play_type_ppp(pt_l, pt_c, ["post_up"]),
        "spot_ppp": play_type_ppp(pt_l, pt_c, ["spot_up"]),
        "movement_ppp": play_type_ppp(pt_l, pt_c, ["off_screen", "handoff"]),
        "finish_ppp": play_type_ppp(pt_l, pt_c, ["pnr_roll_man", "cut", "putback"]),
        "attack_ppp": play_type_ppp(pt_l, pt_c, ["cut", "transition"]),
    })

    dr = blend(d["dr_last"], d["dr_cur"], ["drive_pts", "drives"])
    m = m.join(shrunk_rate(dr["drive_pts"], dr["drives"], K["drive"]).rename("drive_pts"),
               how="outer")

    cs = blend(d["cs_last"], d["cs_cur"], ["catch_shoot_fg3m", "catch_shoot_fg3a",
                                           "minutes_tracking"])
    m = m.join(pd.DataFrame({
        "cs3_pct": shrunk_rate(cs["catch_shoot_fg3m"], cs["catch_shoot_fg3a"], K["cs3"]),
        "cs_3pa_36": (36 * cs["catch_shoot_fg3a"]
                      / cs["minutes_tracking"].where(cs["minutes_tracking"] > 0))}),
        how="outer")

    pu = blend(d["pu_last"], d["pu_cur"], ["pullup_fgm", "pullup_fg3m", "pullup_fga"])
    m = m.join(shrunk_rate(pu["pullup_fgm"] + 0.5 * pu["pullup_fg3m"], pu["pullup_fga"],
                           K["pullup"]).rename("pullup_efg"), how="outer")

    rim = d["rim_last"], d["rim_cur"]
    rb = blend(*[None if r is None else r.assign(
        rim_expected=r["rim_normal_pct"] * r["rim_dfga"]) for r in rim],
        ["rim_dfgm", "rim_dfga", "rim_expected"])
    allowed = shrunk_rate(rb["rim_dfgm"], rb["rim_dfga"], K["rim"])
    normal = (rb["rim_expected"] / rb["rim_dfga"]).where(rb["rim_dfga"] > 0)
    m = m.join((allowed - normal).rename("rim_diff"), how="outer")

    lg = d["league_last"].drop_duplicates("player_id").set_index("player_id")
    bx = d["box_cur"].drop_duplicates("player_id").set_index("player_id")
    lg_ftm = (lg["fta"] * lg["ft_pct"]).round()
    ft = pd.DataFrame({"ftm": lg_ftm, "fta": lg["fta"]}).add(
        W * bx[["ftm", "fta"]], fill_value=0)
    m = m.join(shrunk_rate(ft["ftm"], ft["fta"], K["ft"]).rename("ft_pct"), how="outer")

    for col in ("ts_pct", "ast_pct", "tov_pct", "orb_pct"):
        m = m.join(weighted_rate(lg[col], lg["minutes"], bx[col], bx["minutes"])
                   .rename(col), how="outer")
    lg_ts = np.average(lg["ts_pct"].dropna(), weights=lg.loc[lg["ts_pct"].notna(), "minutes"])
    m["rel_ts"] = m["ts_pct"] - lg_ts

    lgd = lg[["blk_per100", "stl_per100", "drb_pct"]]
    m = m.join(lgd, how="outer")

    roles = d["roles"].drop_duplicates("player_id").set_index("player_id")
    m = m.reindex(m.index.union(roles.index))
    for col in ("opp_usg_pctile", "deflections_36", "contests_2pt_36", "contests_3pt_36"):
        m[col] = roles[f"f_{col}"].reindex(m.index) if f"f_{col}" in roles else np.nan

    if d.get("matchups") is not None:
        mu = d["matchups"]
        mu = mu[mu["meets_minimum"].astype(bool)].drop_duplicates("def_player_id")
        m["pts_vs_exp"] = mu.set_index("def_player_id")["pts_vs_exp_per100"].reindex(m.index)
    else:
        m["pts_vs_exp"] = np.nan
    m.index = m.index.astype("int64")
    m.index.name = "player_id"
    return m[list(METRICS)]


# Attempts behind each shooting / efficiency number (both seasons, unweighted), so the app
# can grey out a percentage on a handful of attempts (h7a).
ATTEMPTS = {"cs3_pct": 50, "ft_pct": 30, "pullup_efg": 50, "rim_diff": 50, "creation_ppp": 50,
            "post_ppp": 25, "spot_ppp": 40, "movement_ppp": 25, "finish_ppp": 25,
            "attack_ppp": 25, "drive_pts": 50}


def attempts(d: dict) -> pd.DataFrame:
    """a_<metric>: attempts / possessions / drives behind the metric, last + this season."""
    def pt(types):
        sub = lambda df: None if df is None else df[df["play_type"].isin(types)].groupby(  # noqa: E731
            "player_id", as_index=False)[["poss"]].sum()
        return blend(sub(d["pt_last"]), sub(d["pt_cur"]), ["poss"], w=1.0)["poss"]
    a = pd.DataFrame({
        "creation_ppp": pt(["isolation", "pnr_ball_handler"]), "post_ppp": pt(["post_up"]),
        "spot_ppp": pt(["spot_up"]), "movement_ppp": pt(["off_screen", "handoff"]),
        "finish_ppp": pt(["pnr_roll_man", "cut", "putback"]),
        "attack_ppp": pt(["cut", "transition"])})
    for metric, (last, cur, col) in {
            "cs3_pct": ("cs_last", "cs_cur", "catch_shoot_fg3a"),
            "drive_pts": ("dr_last", "dr_cur", "drives"),
            "pullup_efg": ("pu_last", "pu_cur", "pullup_fga"),
            "rim_diff": ("rim_last", "rim_cur", "rim_dfga")}.items():
        a = a.join(blend(d.get(last), d.get(cur), [col], w=1.0)[col].rename(metric),
                   how="outer")
    lg = d["league_last"].drop_duplicates("player_id").set_index("player_id")["fta"]
    bx = d["box_cur"].drop_duplicates("player_id").set_index("player_id")["fta"]
    a = a.join(lg.add(bx, fill_value=0).rename("ft_pct"), how="outer")
    a.index = a.index.astype("int64")
    a.index.name = "player_id"
    return a.add_prefix("a_")


# --- scores ---------------------------------------------------------------------------------

def role_members(roles: pd.DataFrame, side: str) -> dict[str, list[int]]:
    """role key -> player_ids holding it as primary or secondary role on that side."""
    out: dict[str, list[int]] = {}
    for col in (f"{side}_primary", f"{side}_secondary"):
        for pid, label in zip(roles["player_id"], roles[col]):
            key = LABEL_TO_KEY.get(label)
            if key:
                out.setdefault(key, []).append(int(pid))
    return out


def score_role(metrics: pd.DataFrame, members: list[int], role: str) -> pd.DataFrame:
    """Percentile of each metric within the role group, then the role score's percentile."""
    cols = ROLE_METRICS[role]
    g = metrics.reindex(sorted(set(members)))[cols]
    pct = pd.DataFrame({c: percentile_within(g[c], METRICS[c][2]) for c in cols})
    enough = pct.notna().sum(axis=1) >= np.ceil(MIN_COMPONENTS * len(cols))
    raw = pct.mean(axis=1).where(enough)
    out = pct.add_prefix("pct_")
    out["skill_raw"] = raw
    out["skill_pctile"] = raw.rank(pct=True)
    out["group_size"] = int(enough.sum())
    return out


def evidence(row_metrics: pd.Series, role: str) -> str:
    parts = []
    for c in ROLE_METRICS[role]:
        v = row_metrics.get(c)
        if pd.notna(v):
            label, fmt, _ = METRICS[c]
            parts.append(f"{label} {fmt.format(v)}")
    return ", ".join(parts)


def build(d: dict) -> pd.DataFrame:
    metrics = build_metrics(d)
    roles = d["roles"]
    scores = {}
    for side in ("off", "def"):
        for role, members in role_members(roles, side).items():
            scores[role] = score_role(metrics, members, role)
    rows = []
    for _, r in roles.iterrows():
        pid = int(r["player_id"])
        rec = {"player_id": pid, "player_name": r["player_name"]}
        for side in ("off", "def"):
            for slot in ("primary", "secondary"):
                label = r[f"{side}_{slot}"]
                key = LABEL_TO_KEY.get(label)
                p = (scores[key].loc[pid, "skill_pctile"]
                     if key in scores and pid in scores[key].index else np.nan)
                rec[f"{side}_{slot}"] = label if isinstance(label, str) else ""
                rec[f"{side}_{slot}_skill"] = p
                rec[f"{side}_{slot}_evidence"] = (evidence(metrics.loc[pid], key)
                                                  if key and pid in metrics.index else "")
        rows.append(rec)
    out = pd.DataFrame(rows)
    out = out.merge(metrics.add_prefix("m_").reset_index(), on="player_id", how="left")
    return out.merge(attempts(d).reset_index(), on="player_id", how="left")


# --- io -------------------------------------------------------------------------------------

def output_path() -> Path:
    return PROCESSED_DIR / f"skills_{SEASON}.csv"


def load_inputs() -> dict:
    def rd(name, required=False):
        p = PROCESSED_DIR / name
        if not p.exists():
            if required:
                raise FileNotFoundError(f"Missing {p.relative_to(PROJECT_ROOT)}")
            return None
        return pd.read_csv(p)
    return {
        "roles": rd(f"roles_{SEASON}.csv", True),
        "pt_last": rd(f"playtypes_{LAST}.csv", True), "pt_cur": rd(f"playtypes_{SEASON}.csv"),
        "cs_last": rd(f"tracking_catch_shoot_{LAST}.csv"),
        "cs_cur": rd(f"tracking_catch_shoot_{SEASON}.csv"),
        "dr_last": rd(f"tracking_drives_{LAST}.csv"),
        "dr_cur": rd(f"tracking_drives_{SEASON}.csv"),
        "pu_last": rd(f"skill_pullup_{LAST}.csv"), "pu_cur": rd(f"skill_pullup_{SEASON}.csv"),
        "rim_last": rd(f"skill_rim_defense_{LAST}.csv"),
        "rim_cur": rd(f"skill_rim_defense_{SEASON}.csv"),
        "league_last": rd(f"league_players_{LAST}.csv", True),
        "box_cur": rd(f"skill_box_{SEASON}.csv", True),
        "matchups": rd(f"matchup_defenders_{LAST}.csv"),
    }


def print_review(out: pd.DataFrame, n: int = 5) -> None:
    for side in ("off", "def"):
        col = f"{side}_primary"
        for label in out[col].value_counts().index:
            if LABEL_TO_KEY.get(label) is None:
                continue
            g = out[out[col] == label].dropna(subset=[f"{col}_skill"])
            if len(g) < 6:
                continue
            g = g.sort_values(f"{col}_skill", ascending=False)
            note = "  (small group: read with care)" if len(g) < 15 else ""
            print(f"\n== {label} ({len(g)} players){note}")
            parts = ((("all", g),) if len(g) <= 2 * n
                     else (("top", g.head(n)), ("bottom", g.tail(n))))
            for tag, part in parts:
                for _, r in part.iterrows():
                    print(f"  {tag:6} {r[f'{col}_skill']:.0%}  {r['player_name']}: "
                          f"{r[f'{col}_evidence']}")


def main(argv: list[str] | None = None) -> None:
    argparse.ArgumentParser(description=__doc__.split("\n")[0]).parse_args(argv)
    out = build(load_inputs())
    out.to_csv(output_path(), index=False)
    print(f"Players: {len(out)}   Wrote {output_path().relative_to(PROJECT_ROOT)}")
    print_review(out)


if __name__ == "__main__":
    main()
