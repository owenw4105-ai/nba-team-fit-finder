"""Role scores, 0-100 (h7a): how much of each job a player does, and how well, compared
with the players who usually do that job. Measurement only: nothing is ranked on these
yet (h7b moves needs and targets onto them).

Why: the yes/no labels in ``src.roles`` miss players just under a cutoff (Zubac on rim
protection), drop anyone with a thin sample this season (Haliburton back from injury),
and only the top 9 count. A score keeps the information a cutoff throws away.

**Three seasons, weighted.** Each number is pooled over 2024-25, 2025-26 and 2026-27 with
season weights 0.5 / 1 / 2 (``SEASON_WEIGHTS``), weighted by the sample in that season
(possessions, attempts or minutes). So this season counts most once there is enough of it,
and 2024-25 matters mainly when the later seasons are thin (injury, rookie deal, new role).
2024-25 is optional: without it the scores use the two seasons there are.

**Small samples are pulled toward the average** for his position group:
``(n x his number + K x position average) / (n + K)``, ``K`` per feature (``FEATURES``,
e.g. 150 play-type possessions, 300 minutes). Evidence labels come from the same sample:
``n / (n + K)`` of at least 0.75 = Established, 0.5 = Provisional, below = Insufficient
(mostly the position average). If more than half the sample is 2024-25, the label is at
most Provisional and says so.

**Compared with whom.** Each role has a reference group (``ROLES``): rim protection and
roll/stretch big for bigs, point-of-attack and slashing for guards and wings, creation and
shooting for everyone. Only players in the group get that score. Reference groups only
include players with at least a Provisional sample, so tiny samples don't stretch the scale.

**Score = how much of the job x how well.** "How much" (0-100): shares of his plays and
per-36 counts as a share of the group's 90th percentile (``LOAD``; higher for niche jobs), levels like usage and
assignment difficulty as percentiles. "How well" (0-100): efficiency and results as
percentiles in the group. ``score = how much x (0.5 + 0.5 x how well / 100)``: none of the
job = 0 however efficient; a top-tier load = 75 when average at it, 100 when best at it.
Bands: 80+ Strong, 65-79 Clear, 45-64 Supporting, below 45 Limited.

Usage:  python -m src.role_scores      writes data/processed/role_scores_2026-27.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_ingestion import PROCESSED_DIR, PROJECT_ROOT

SEASON = "2026-27"
SEASON_WEIGHTS = (2.0, 1.0, 0.5)      # this season, last season, the one before
POSS_PER_36 = 36 * 99.5 / 48          # ~league pace: converts per-100 rates to per-36
GROUPS = ("guard", "wing", "big")

# feature -> (shrinkage K in its own sample unit, label, format, higher_is_better)
FEATURES = {
    "creation_share": (150, "iso + PnR share of plays", "{:.0%}", True),
    "post_share": (150, "post-up share", "{:.0%}", True),
    "spot_share": (150, "spot-up share", "{:.0%}", True),
    "movement_share": (150, "off-screen + handoff share", "{:.0%}", True),
    "finisher_share": (150, "roll + cut + putback share", "{:.0%}", True),
    "cut_share": (150, "cut share", "{:.0%}", True),
    # h7c: measured but not used in any role (backtest exploration only)
    "transition_share": (150, "transition share", "{:.0%}", True),
    "creation_ppp": (75, "iso + PnR pts/play", "{:.2f}", True),
    "post_ppp": (75, "post-up pts/play", "{:.2f}", True),
    "finish_ppp": (75, "roll + cut + putback pts/play", "{:.2f}", True),
    "usg_pct": (300, "usage", "{:.0f}%", True),
    "ast_pct": (300, "AST%", "{:.0f}%", True),
    "ast_usg": (300, "AST% per usage", "{:.2f}", True),
    "tov_pct": (300, "TOV%", "{:.0f}%", False),
    "orb_pct": (300, "ORB%", "{:.0f}%", True),
    "drb_pct": (300, "DRB%", "{:.0f}%", True),
    "blk_36": (300, "blocks/36", "{:.1f}", True),
    "stl_36": (300, "steals/36", "{:.1f}", True),
    "cs_3pa_36": (300, "C&S 3PA/36", "{:.1f}", True),
    "cs3_pct": (150, "C&S 3P%", "{:.1%}", True),
    "drives_36": (300, "drives/36", "{:.1f}", True),
    "drive_pts": (100, "pts per drive", "{:.2f}", True),
    "deflections_36": (300, "deflections/36", "{:.1f}", True),
    "contests_2pt_36": (300, "2PT contests/36", "{:.1f}", True),
    "contests_3pt_36": (300, "3PT contests/36", "{:.1f}", True),
    "rim_diff": (100, "opp FG% at rim vs expected", "{:+.1%}", False),
    "opp_usg_pct": (1000, "usage of players he guarded", "{:.1f}%", True),
    "pts_vs_exp": (1000, "pts allowed vs expected /100", "{:+.1f}", False),
}

# Features that measure how much of something he does (shares of his plays, per-36 counts).
# They become a 0-100 "load" index against the reference group's 90th percentile, so a
# 3% post-up share doesn't look big just because most players never post up. Everything
# else (usage, AST%, efficiency, rim FG% allowed) is a percentile in the reference group.
LOAD = {"creation_share", "post_share", "spot_share", "movement_share", "finisher_share",
        "cut_share", "transition_share", "cs_3pa_36", "drives_36", "deflections_36",
        "contests_2pt_36", "contests_3pt_36", "blk_36", "stl_36"}
LOAD_TOP = 0.90
# Niche jobs most players never do: anchor higher, or a 9% post-up share counts as a full
# post-up load (the 90th percentile of everyone is only ~9%; Embiid and Jokic are ~20%).
LOAD_TOP_FEATURE = {"post_share": 0.98, "movement_share": 0.95, "cut_share": 0.95}

# role key -> (label, side, reference groups, does: {feature: weight}, how well: {...})
# score = does x (0.5 + 0.5 x how well / 100): doing none of the job scores 0 however
# efficient; doing a top-tier amount of it scores 75 when average at it, 100 when best.
ROLES = {
    "creation": ("Creation", "off", GROUPS,
                 # h7b review: drives count as creation too, not only iso / PnR plays
                 {"creation_share": .4, "usg_pct": .2, "ast_pct": .25, "drives_36": .15},
                 {"creation_ppp": .4, "drive_pts": .3, "tov_pct": .3}),
    "post": ("Post hub", "off", GROUPS, {"post_share": 1}, {"post_ppp": 1}),
    "movement": ("Movement shooting", "off", GROUPS,
                 {"movement_share": .5, "cs_3pa_36": .5}, {"cs3_pct": 1}),
    "spot_up": ("Spot-up shooting", "off", GROUPS,
                {"cs_3pa_36": .6, "spot_share": .4}, {"cs3_pct": 1}),
    "stretch_big": ("Stretch big", "off", ("big",), {"cs_3pa_36": 1}, {"cs3_pct": 1}),
    "roll_big": ("Roll / lob big", "off", ("big",), {"finisher_share": 1},
                 {"finish_ppp": .7, "orb_pct": .3}),
    "slashing": ("Slashing / cutting", "off", ("guard", "wing"),
                 {"drives_36": .6, "cut_share": .4}, {"drive_pts": 1}),
    "connecting": ("Connecting", "off", GROUPS, {"ast_usg": .6, "ast_pct": .4},
                   {"tov_pct": 1}),
    "point_of_attack": ("Point-of-attack D", "def", ("guard", "wing"),
                        {"opp_usg_pct": 1}, {"pts_vs_exp": .6, "deflections_36": .4}),
    "rim_protection": ("Rim protection", "def", ("big",),
                       {"contests_2pt_36": .55, "blk_36": .45},
                       {"rim_diff": .78, "drb_pct": .22}),
    "perimeter_d": ("Perimeter contests", "def", ("guard", "wing"),
                    {"contests_3pt_36": .7, "deflections_36": .3}, {"pts_vs_exp": 1}),
    "mobile_big": ("Mobile big", "def", ("big",), {"contests_3pt_36": 1},
                   {"pts_vs_exp": .5, "deflections_36": .5}),
    "active_hands": ("Active hands", "def", GROUPS,
                     {"deflections_36": .5, "stl_36": .5}, {"pts_vs_exp": 1}),
    "rebounding": ("Defensive rebounding", "def", GROUPS, {"drb_pct": 1}, {}),
    # h7e: shown on the player view and in the "Loses" line, never part of a need family.
    # Crashing the offensive glass is partly a team choice, so a team isn't "thin" without it
    "off_rebounding": ("Offensive rebounding", "off", GROUPS, {"orb_pct": 1}, {}),
}
MIN_WEIGHT = 0.5             # a score needs components worth at least half the weights
BANDS = ((80, "Strong"), (65, "Clear"), (45, "Supporting"), (0, "Limited"))
EVIDENCE = ((0.75, "Established"), (0.5, "Provisional"), (0.0, "Insufficient"))
SIDE_SAMPLE = {"off": ("poss", 150), "def": ("minutes", 300)}   # what the label is based on


def band(score) -> str:
    if pd.isna(score):
        return ""
    return next(name for cut, name in BANDS if score >= cut)


def evidence_label(n, prior_share: float = 0.0, k: float = 150) -> str:
    """Established / Provisional / Insufficient from n / (n + k); capped at Provisional
    when more than half of the (weighted) sample is from two seasons ago."""
    n = 0.0 if pd.isna(n) else float(n)
    w = n / (n + k) if n + k > 0 else 0.0
    label = next(name for cut, name in EVIDENCE if w >= cut)
    if label == "Established" and prior_share > 0.5:
        label = "Provisional"
    return label


def seasons_for(season: str) -> list[str]:
    """'2026-27' -> ['2026-27', '2025-26', '2024-25']."""
    y = int(season[:4])
    return [f"{y - i}-{str(y - i + 1)[-2:]}" for i in range(len(SEASON_WEIGHTS))]


# --- one season -> long table of (player_id, feature, value, n) ------------------------------

def _obs(values: pd.Series, n: pd.Series, feature: str) -> pd.DataFrame:
    v = pd.to_numeric(values, errors="coerce")
    n = pd.to_numeric(n, errors="coerce").reindex(v.index)
    ok = v.notna() & n.notna() & (n > 0) & np.isfinite(v)
    return pd.DataFrame({"player_id": v.index[ok].astype("int64"), "feature": feature,
                         "value": v[ok].to_numpy(float), "n": n[ok].to_numpy(float)})


def _by_player(df, cols):
    d = df.drop_duplicates("player_id").set_index("player_id")
    return d[[c for c in cols if c in d.columns]].apply(pd.to_numeric, errors="coerce")


def _div(a, b):
    return a / b.where(b > 0)


PPP = {"creation": "creation_ppp", "post": "post_ppp", "finisher": "finish_ppp"}


def playtype_obs(pt: pd.DataFrame | None) -> list[pd.DataFrame]:
    if pt is None or not len(pt):
        return []
    poss = pt.pivot_table(index="player_id", columns="play_type", values="poss",
                          aggfunc="sum", fill_value=0)
    pts = pt.pivot_table(index="player_id", columns="play_type", values="pts",
                         aggfunc="sum", fill_value=0)
    col = lambda df, names: sum((df[c] if c in df else 0) for c in names)  # noqa: E731
    total = poss.sum(axis=1)
    groups = {"creation": ["isolation", "pnr_ball_handler"], "post": ["post_up"],
              "spot": ["spot_up"], "movement": ["off_screen", "handoff"],
              "finisher": ["pnr_roll_man", "cut", "putback"], "cut": ["cut"],
              "transition": ["transition"]}
    out = []
    for g, names in groups.items():
        p = col(poss, names)
        p = p if isinstance(p, pd.Series) else pd.Series(0.0, index=poss.index)
        out.append(_obs(_div(p, total), total, f"{g}_share"))
        if g in PPP:
            out.append(_obs(_div(col(pts, names), p), p, PPP[g]))
    return out


def rates_obs(rates: pd.DataFrame | None) -> list[pd.DataFrame]:
    """Usage, AST%, TOV%, ORB%, DRB%, blocks and steals: a league-players file (rates per
    100) or this season's box file (counts). Weighted by minutes."""
    if rates is None or not len(rates):
        return []
    d = _by_player(rates, ["minutes", "usg_pct", "ast_pct", "tov_pct", "orb_pct", "drb_pct",
                           "blk_per100", "stl_per100", "blk", "stl"])
    m = d["minutes"]
    if "blk_per100" in d:
        blk, stl = d["blk_per100"] * POSS_PER_36 / 100, d["stl_per100"] * POSS_PER_36 / 100
    elif "blk" in d and "stl" in d:
        blk, stl = 36 * _div(d["blk"], m), 36 * _div(d["stl"], m)
    else:
        blk = stl = pd.Series(np.nan, index=d.index)
    out = [_obs(d[c], m, c) for c in ("usg_pct", "ast_pct", "tov_pct", "orb_pct", "drb_pct")
           if c in d]
    if "ast_pct" in d and "usg_pct" in d:
        out.append(_obs(_div(d["ast_pct"], d["usg_pct"]), m, "ast_usg"))
    return out + [_obs(blk, m, "blk_36"), _obs(stl, m, "stl_36")]


def tracking_obs(cs, dr, hu) -> list[pd.DataFrame]:
    out = []
    if cs is not None and len(cs):
        d = _by_player(cs, ["minutes_tracking", "catch_shoot_fg3m", "catch_shoot_fg3a"])
        out += [_obs(36 * _div(d["catch_shoot_fg3a"], d["minutes_tracking"]),
                     d["minutes_tracking"], "cs_3pa_36"),
                _obs(_div(d["catch_shoot_fg3m"], d["catch_shoot_fg3a"]),
                     d["catch_shoot_fg3a"], "cs3_pct")]
    if dr is not None and len(dr):
        d = _by_player(dr, ["minutes_tracking", "drives", "drive_pts"])
        out += [_obs(36 * _div(d["drives"], d["minutes_tracking"]), d["minutes_tracking"],
                     "drives_36"),
                _obs(_div(d["drive_pts"], d["drives"]), d["drives"], "drive_pts")]
    if hu is not None and len(hu):
        d = _by_player(hu, ["minutes_tracking", "deflections", "contested_shots_2pt",
                            "contested_shots_3pt"])
        m = d["minutes_tracking"]
        out += [_obs(36 * _div(d["deflections"], m), m, "deflections_36"),
                _obs(36 * _div(d["contested_shots_2pt"], m), m, "contests_2pt_36"),
                _obs(36 * _div(d["contested_shots_3pt"], m), m, "contests_3pt_36"),
                _obs(m, m, "def_minutes")]
    return out


def rim_obs(rim: pd.DataFrame | None) -> list[pd.DataFrame]:
    if rim is None or not len(rim):
        return []
    d = _by_player(rim, ["rim_dfgm", "rim_dfga", "rim_normal_pct"])
    return [_obs(_div(d["rim_dfgm"], d["rim_dfga"]) - d["rim_normal_pct"], d["rim_dfga"],
                 "rim_diff")]


def matchup_obs(mu: pd.DataFrame | None) -> list[pd.DataFrame]:
    if mu is None or not len(mu):
        return []
    d = mu.drop_duplicates("def_player_id").set_index("def_player_id")
    d.index.name = "player_id"
    n = pd.to_numeric(d["partial_poss"], errors="coerce")
    return [_obs(d["opp_usg_pct"], n, "opp_usg_pct"),
            _obs(d["pts_vs_exp_per100"], n, "pts_vs_exp")]


def season_obs(d: dict) -> pd.DataFrame:
    """Every observation from one season's files (any may be missing)."""
    parts = (playtype_obs(d.get("pt")) + rates_obs(d.get("rates"))
             + tracking_obs(d.get("cs"), d.get("dr"), d.get("hu")) + rim_obs(d.get("rim"))
             + matchup_obs(d.get("mu")))
    parts = [p for p in parts if len(p)]
    if not parts:
        return pd.DataFrame(columns=["player_id", "feature", "value", "n"])
    return pd.concat(parts, ignore_index=True)


# --- blend, shrink, score -----------------------------------------------------------------

def blend(per_season: list[pd.DataFrame], weights=SEASON_WEIGHTS) -> pd.DataFrame:
    """Sample-weighted average across seasons. ``n`` is the weighted sample; ``prior``
    is the share of it from the oldest season."""
    rows = []
    for i, (obs, w) in enumerate(zip(per_season, weights)):
        if obs is None or not len(obs):
            continue
        o = obs.assign(wn=obs["n"] * w, oldest=(i == len(weights) - 1))
        rows.append(o)
    if not rows:
        return pd.DataFrame(columns=["player_id", "feature", "value", "n", "prior"])
    a = pd.concat(rows, ignore_index=True)
    a["wv"] = a["wn"] * a["value"]
    a["wold"] = a["wn"].where(a["oldest"], 0.0)
    g = a.groupby(["player_id", "feature"], as_index=False)[["wv", "wn", "wold"]].sum()
    g = g[g["wn"] > 0]
    return pd.DataFrame({"player_id": g["player_id"], "feature": g["feature"],
                         "value": g["wv"] / g["wn"], "n": g["wn"],
                         "prior": g["wold"] / g["wn"]})


def shrink(blended: pd.DataFrame, groups: pd.Series) -> pd.DataFrame:
    """Pull each value toward its position group's (sample-weighted) average by K."""
    b = blended.copy()
    b["group"] = b["player_id"].map(groups)
    b["k"] = b["feature"].map(lambda f: FEATURES[f][0] if f in FEATURES else np.nan)
    b = b[b["k"].notna()]
    b["wv"] = b["value"] * b["n"]
    tot = b.groupby(["feature", "group"])[["wv", "n"]].sum()
    mean_g = (tot["wv"] / tot["n"]).rename("mean_g")
    allf = b.groupby("feature")[["wv", "n"]].sum()
    mean_all = (allf["wv"] / allf["n"]).rename("mean_all")
    b = b.join(mean_g, on=["feature", "group"]).join(mean_all, on="feature")
    target = b["mean_g"].fillna(b["mean_all"])
    b["shrunk"] = (b["n"] * b["value"] + b["k"] * target) / (b["n"] + b["k"])
    return b.drop(columns=["wv"])


def pct_rank(values: pd.Series, pool: pd.Series, higher_is_better: bool = True) -> pd.Series:
    """0-100: share of the pool below each value (ties count half)."""
    p = np.sort(pool.dropna().to_numpy(float))
    if not len(p):
        return pd.Series(np.nan, index=values.index)
    v = values.to_numpy(float)
    below = np.searchsorted(p, v, side="left")
    equal = np.searchsorted(p, v, side="right") - below
    out = 100 * (below + 0.5 * equal) / len(p)
    out = out if higher_is_better else 100 - out
    return pd.Series(np.where(np.isnan(v), np.nan, out), index=values.index)


def side_samples(blended: pd.DataFrame) -> pd.DataFrame:
    """Sample behind each side's label: play-type possessions (offense), tracked
    defensive minutes (defense), with the share from the oldest season."""
    def one(feature, n_name):
        x = blended[blended["feature"] == feature].set_index("player_id")
        return x[["n", "prior"]].rename(columns={"n": n_name, "prior": f"{n_name}_prior"})
    return one("creation_share", "off_n").join(one("def_minutes", "def_n"), how="outer")


def load_index(values: pd.Series, pool: pd.Series, q: float = LOAD_TOP) -> pd.Series:
    """0-100: value as a share of the pool's q-th quantile (90th by default), capped."""
    top = pool.dropna().quantile(q) if pool.notna().any() else np.nan
    if pd.isna(top) or top <= 0:
        return pd.Series(np.nan, index=values.index)
    return (100 * values / top).clip(0, 100)


def _component(wide, feats, in_ref) -> pd.Series:
    """Weighted 0-100 average of the features present; missing if under MIN_WEIGHT."""
    idx = wide.index
    num, wsum = pd.Series(0.0, index=idx), pd.Series(0.0, index=idx)
    for f, w in feats.items():
        if f not in wide:
            continue
        pool = wide.loc[in_ref, f]
        c = (load_index(wide[f], pool, LOAD_TOP_FEATURE.get(f, LOAD_TOP)) if f in LOAD
             else pct_rank(wide[f], pool, FEATURES[f][3]))
        num, wsum = num + c.fillna(0) * w, wsum + c.notna() * w
    total = sum(feats.values())
    return (num / wsum.where(wsum > 0)).where(wsum >= MIN_WEIGHT * total)


def score_roles(shrunk: pd.DataFrame, groups: pd.Series, samples: pd.DataFrame) -> pd.DataFrame:
    """One row per player: every role's 0-100 score (see ROLES)."""
    wide = shrunk.pivot_table(index="player_id", columns="feature", values="shrunk")
    players = wide.index.union(groups.dropna().index)
    wide = wide.reindex(players)
    g = groups.reindex(players)
    s = samples.reindex(players)
    ok = {side: s[f"{side}_n"].fillna(0) >= SIDE_SAMPLE[side][1] for side in ("off", "def")}
    out = pd.DataFrame(index=players)
    for key, (label, side, ref, does, well) in ROLES.items():
        in_ref = g.isin(ref) & ok[side]
        d = _component(wide, does, in_ref)
        q = _component(wide, well, in_ref) if well else pd.Series(np.nan, index=players)
        score = d if not well else d * (0.5 + 0.5 * q.fillna(50) / 100)
        out[key] = score.round().where(g.isin(ref))   # bigs-only roles: bigs only, etc.
    return out


def functional_bigs(out: pd.DataFrame) -> pd.Series:
    """Wings who defend like bigs: 2PT contests/36 and DRB% both at or above the bigs'
    25th percentile, with at least a Provisional defensive sample (h7b review: Draymond
    Green counted as a wing left Golden State short on size). Counted as bigs for size."""
    ok = out["def_evidence"] != "Insufficient"
    bigs = out[ok & (out["pos_group"] == "big")]
    if not len(bigs) or "x_contests_2pt_36" not in out or "x_drb_pct" not in out:
        return pd.Series(False, index=out.index)
    c, d = bigs["x_contests_2pt_36"].quantile(.25), bigs["x_drb_pct"].quantile(.25)
    return ok & (out["pos_group"] == "wing") & (out["x_contests_2pt_36"] >= c) & \
        (out["x_drb_pct"] >= d)


def build(seasons: list[dict], groups: pd.Series, names: pd.Series) -> pd.DataFrame:
    """seasons: one dict of frames per season, newest first (see ``season_obs``)."""
    blended = blend([season_obs(d) for d in seasons])
    shrunk = shrink(blended, groups)
    samples = side_samples(blended)
    scores = score_roles(shrunk, groups, samples)
    out = scores.copy()
    s = samples.reindex(out.index)
    out.insert(0, "pos_group", groups.reindex(out.index))
    out.insert(0, "player_name", names.reindex(out.index))
    for side in ("off", "def"):
        k = SIDE_SAMPLE[side][1]
        out[f"{side}_sample"] = s[f"{side}_n"].round()
        out[f"{side}_evidence"] = [evidence_label(n, p if pd.notna(p) else 0, k) for n, p in
                                   zip(s[f"{side}_n"], s[f"{side}_n_prior"])]
        out[f"{side}_mostly_prior"] = s[f"{side}_n_prior"].fillna(0) > 0.5
    wide = shrunk.pivot_table(index="player_id", columns="feature", values="shrunk")
    out = out.join(wide.reindex(columns=list(FEATURES)).add_prefix("x_"))
    out.index.name = "player_id"
    out = out.reset_index()
    out["functional_big"] = functional_bigs(out)
    return out


# --- hand overrides (h7b) ------------------------------------------------------------------

OVERRIDES = PROJECT_ROOT / "data" / "manual" / "role_overrides.csv"
OVERRIDE_COLUMNS = ["player_id", "player_name", "role", "override_type", "value", "reason",
                    "source", "effective_date", "expiration_date", "reviewed"]
OVERRIDE_TYPES = {"set", "min", "max"}


def read_overrides(path: Path = OVERRIDES) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=OVERRIDE_COLUMNS)
    o = pd.read_csv(path, dtype={"reason": str, "source": str})
    missing = [c for c in OVERRIDE_COLUMNS if c not in o]
    if missing:
        raise ValueError(f"{path.name} is missing columns {missing}")
    return o


def apply_overrides(out: pd.DataFrame, overrides: pd.DataFrame, as_of: str) -> pd.DataFrame:
    """Hand corrections, kept apart from the calculated scores: ``set`` replaces a role
    score, ``min`` / ``max`` bound it. Only rows in force on ``as_of`` (effective_date <=
    as_of < expiration_date; blank = open-ended). The original score stays in
    ``<role>_calc`` and the ``overrides`` column says what changed and why."""
    out = out.copy()
    out["overrides"] = ""
    if overrides is None or not len(overrides):
        return out
    day = pd.Timestamp(as_of)
    for _, o in overrides.iterrows():
        role, kind = str(o["role"]).strip(), str(o["override_type"]).strip().lower()
        if role not in ROLES:
            raise ValueError(f"role_overrides: unknown role {role!r} (one of {list(ROLES)})")
        if kind not in OVERRIDE_TYPES:
            raise ValueError(f"role_overrides: override_type must be one of {OVERRIDE_TYPES}")
        start, end = pd.to_datetime(o.get("effective_date")), pd.to_datetime(
            o.get("expiration_date"))
        if (pd.notna(start) and day < start) or (pd.notna(end) and day >= end):
            continue
        hit = out["player_id"] == int(o["player_id"])
        if not hit.any():
            continue
        if f"{role}_calc" not in out:
            out[f"{role}_calc"] = out[role]
        v, old = float(o["value"]), out.loc[hit, role]
        new = (v if kind == "set" else np.fmax(old.fillna(v), v) if kind == "min"
               else np.fmin(old.fillna(v), v))
        out.loc[hit, role] = new
        why = f"{ROLES[role][0]} {kind} {v:g}" + (f" ({o['reason']})" if isinstance(
            o.get("reason"), str) and o["reason"] else "")
        out.loc[hit, "overrides"] = out.loc[hit, "overrides"].map(
            lambda x: f"{x}; {why}" if x else why)
    return out


# --- display helpers (used by the app) -----------------------------------------------------

# Shown in the pop-up but not on roster tiles: they describe players without being a job a
# team builds around (Owen, 2026-12-06, on deflections), and nearly every big rebounds.
NOT_HEADLINE = {"active_hands", "rebounding", "off_rebounding"}


def top_roles(row, n: int = 2, min_score: float = 65) -> list[tuple[str, int]]:
    """The player's strongest roles (label, score), best first; at least one if he has
    any score at all. Leaves out NOT_HEADLINE roles."""
    vals = [(ROLES[k][0], row.get(k)) for k in ROLES
            if k not in NOT_HEADLINE and pd.notna(row.get(k))]
    vals.sort(key=lambda x: -x[1])
    strong = [(lab, int(v)) for lab, v in vals if v >= min_score][:n]
    return strong or [(lab, int(v)) for lab, v in vals[:1]]


def role_rows(row) -> list[dict]:
    """Rows for the player pop-up's percentile bars, one per role, best first per side."""
    rows = []
    for side, group in (("off", "Offense roles"), ("def", "Defense roles")):
        keys = sorted((k for k in ROLES if ROLES[k][1] == side and pd.notna(row.get(k))),
                      key=lambda k: -row[k])
        for k in keys:
            label, _, ref, _, _ = ROLES[k]
            who = "all players" if ref == GROUPS else " and ".join(f"{g}s" for g in ref)
            rows.append({"group": group, "metric": k, "label": label,
                         "value": band(row[k]), "pct": int(row[k]), "n": None,
                         "ref": who})
    return rows


# --- io ------------------------------------------------------------------------------------

def output_path(season: str = SEASON) -> Path:
    return PROCESSED_DIR / f"role_scores_{season}.csv"


def _rd(name):
    p = PROCESSED_DIR / name
    return pd.read_csv(p) if p.exists() else None


def load_season(season: str, current: bool) -> dict:
    return {"pt": _rd(f"playtypes_{season}.csv"),
            "rates": _rd(f"skill_box_{season}.csv") if current
            else _rd(f"league_players_{season}.csv"),
            "cs": _rd(f"tracking_catch_shoot_{season}.csv"),
            "dr": _rd(f"tracking_drives_{season}.csv"),
            "hu": _rd(f"tracking_hustle_{season}.csv"),
            "rim": _rd(f"skill_rim_defense_{season}.csv"),
            "mu": _rd(f"matchup_defenders_{season}.csv")}


SPOTRAC_GROUP = {"PG": "guard", "SG": "guard", "G": "guard", "SF": "wing", "F": "wing",
                 "PF": "wing", "C": "big"}


def position_groups(league_files: list[pd.DataFrame | None],
                    salaries: pd.DataFrame | None) -> pd.Series:
    """guard / wing / big: newest NBA.com league file first, then Spotrac's position."""
    g = pd.Series(dtype=object)
    for lf in league_files:
        if lf is not None and len(lf):
            s = lf.drop_duplicates("player_id").set_index("player_id")["role_group"].dropna()
            g = g.combine_first(s) if len(g) else s
    if salaries is not None and len(salaries):
        sal = salaries.dropna(subset=["nba_player_id"]).drop_duplicates("nba_player_id")
        s = sal.set_index(sal["nba_player_id"].astype("int64"))["position"].map(SPOTRAC_GROUP)
        g = g.combine_first(s.dropna()) if len(g) else s.dropna()
    g.index = g.index.astype("int64")
    return g


def load_all(season: str = SEASON) -> tuple[list[dict], pd.Series, pd.Series, list[str]]:
    names_ = seasons_for(season)
    seasons = [load_season(s, i == 0) for i, s in enumerate(names_)]
    have = [s for s, d in zip(names_, seasons) if any(v is not None for v in d.values())]
    groups = position_groups([d["rates"] for d in seasons[1:]], _rd(f"salaries_{season}.csv"))
    frames = [f for d in seasons for f in d.values() if f is not None]
    nm = pd.concat([f[["player_id", "player_name"]] for f in frames
                    if {"player_id", "player_name"} <= set(f.columns)], ignore_index=True)
    names = nm.drop_duplicates("player_id").set_index("player_id")["player_name"]
    names.index = names.index.astype("int64")
    return seasons, groups, names, have


REVIEW = ["Tyrese Haliburton", "Ivica Zubac", "Jay Huff", "Clint Capela", "Pascal Siakam",
          "Andrew Nembhard", "Shai Gilgeous-Alexander", "Chet Holmgren"]


def review(out: pd.DataFrame, names=REVIEW) -> str:
    lines = []
    for nm in names:
        r = out[out["player_name"] == nm]
        if not len(r):
            continue
        r = r.iloc[0]
        tops = ", ".join(f"{lab} {v}" for lab, v in top_roles(r, n=3))
        lines.append(f"  {nm} ({r['pos_group']}): {tops}  "
                     f"[off {r['off_evidence']}, def {r['def_evidence']}]")
    return "\n".join(lines)


def _as_of(season: str) -> str | None:
    """The data date: the season-to-date file's ``as_of``."""
    p = PROCESSED_DIR / f"players_{season}_to_date.csv"
    if not p.exists():
        return None
    d = pd.read_csv(p, usecols=["as_of"])
    return str(d["as_of"].iloc[0]) if len(d) else None


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--season", default=SEASON)
    args = ap.parse_args(argv)
    seasons, groups, names, have = load_all(args.season)
    out = build(seasons, groups, names)
    as_of = _as_of(args.season) or pd.Timestamp.today().date().isoformat()
    out = apply_overrides(out, read_overrides(), as_of)
    out.to_csv(output_path(args.season), index=False)
    print(f"Seasons used: {', '.join(have)}")
    if len(have) < len(SEASON_WEIGHTS):
        print("Note: no files for " + ", ".join(sorted(set(seasons_for(args.season)) - set(have)))
              + " - scores use the seasons above.")
    print(f"Players: {len(out)}   Wrote {output_path(args.season).relative_to(PROJECT_ROOT)}")
    print(review(out))
    n_over = int((out["overrides"] != "").sum())
    print(f"Hand overrides in force: {n_over} player(s)"
          + (" - " + "; ".join(out.loc[out['overrides'] != '', 'player_name'].astype(str))
             if n_over else ""))


if __name__ == "__main__":
    main()
