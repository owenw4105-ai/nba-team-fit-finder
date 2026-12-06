"""Offensive and defensive roles for every player (build step 3). Rules, not a model.

Each player gets a primary and (if any) secondary role on two separate axes, plus the
numbers that triggered them, in words. Not used by the app or the availability list yet;
Owen reviews the labels first.

**Offense** comes from how a player's possessions are used (NBA.com play types:
isolation, pick-and-roll ball handler / roll man, spot-up, cut, off-screen, handoff,
post-up, putback, transition), plus usage %, assist % (last season only: no 2026-27 league
file yet), catch-and-shoot threes and drives per 36.

**Defense**: who a player guards plus what he does. *Point-of-attack defender* comes from
2025-26 matchup data: a perimeter player whose assignments (possession-weighted usage of the
players he guarded) are in the top 25% guards the other team's top options. The rest is an
*activity profile*, not a measure of quality: blocks and steals per 100 (last season),
deflections and 2PT/3PT contests per 36 (both seasons), size group. "Active hands" =
lots of deflections and steals without the tough assignments (Owen's Buddy Hield example).

**Blending seasons** (Owen, 2026-12-05: heavier on 2025-26, weighted by sample):
counts are combined as ``last + W * current`` before dividing, so the current season's
weight grows with its own sample. ``CURRENT_WEIGHT`` = 2: a possession this season counts
twice, because role mix changes with team/role and settles quickly. Rates from the league
file (usage, assists, blocks, steals) are last season only.

Thresholds in ``OFFENSE`` / ``DEFENSE`` were set by hand (2026-12-06) from the 2025-26
distributions of players with 150+ play-type possessions (roughly the 75th-90th
percentile for each signature stat), then checked against familiar players.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_ingestion import PROCESSED_DIR, PROJECT_ROOT

CURRENT_WEIGHT = 2.0
MIN_POSS = 150          # blended play-type possessions needed for an offensive role
MIN_MINUTES = 300       # blended tracking minutes needed for a defensive role
PLAY_TYPES = ["isolation", "pnr_ball_handler", "pnr_roll_man", "post_up", "spot_up",
              "handoff", "cut", "off_screen", "putback", "transition", "misc"]

# role -> (label, list of (feature, minimum) that must ALL hold, feature used to rank)
# A feature ending in "_max" is an upper limit instead ("at most").
OFFENSE = {
    "primary_creator": ("Primary creator",
                        [("creation_share", 0.45), ("usg_pct", 25.0)], "creation_share"),
    "offensive_hub": ("Offensive hub (high usage)", [("usg_pct", 28.0)], "usg_pct"),
    "secondary_creator": ("Secondary creator",
                          [("creation_share", 0.25), ("usg_pct", 18.0)], "creation_share"),
    "post_hub": ("Post hub", [("post_up", 0.15)], "post_up"),
    "movement_shooter": ("Movement shooter",
                         [("movement_share", 0.15), ("cs_3pa_36", 3.0)], "movement_share"),
    "spot_up_spacer": ("Spot-up spacer",
                       [("is_big_max", 0), ("spot_up", 0.30), ("cs_3pa_36", 3.5)],
                       "spot_up"),
    "stretch_big": ("Stretch big",
                    [("is_big", 1), ("spot_up", 0.18), ("cs_3pa_36", 2.5)], "cs_3pa_36"),
    "roll_lob_big": ("Roll / lob big",
                     [("is_big", 1), ("finisher_share", 0.40)], "finisher_share"),
    "slasher_cutter": ("Slasher / cutter",
                       [("is_big_max", 0), ("slash_score", 1.0)], "slash_score"),
    "connector": ("Connector", [("ast_pct", 15.0), ("usg_pct_max", 20.0)], "ast_pct"),
}
POA_PERCENTILE = 0.75   # top 25% of perimeter players by usage of the players they guard

DEFENSE = {
    # Owen (2026-12-06): the defense need is about guys who guard the other team's top
    # options, not players who rack up deflections on easier assignments.
    "point_of_attack": ("Point-of-attack defender (guards top options)",
                        [("is_big_max", 0), ("opp_usg_pctile", POA_PERCENTILE)],
                        "opp_usg_pctile"),
    "rim_protector": ("Rim protector (blocks + 2PT contests)",
                      [("blk_per100", 2.0), ("contests_2pt_36", 6.0)], "blk_per100"),
    "hands_gambler": ("Active hands (deflections + steals, easier assignments)",
                      [("is_big_max", 0), ("deflections_36", 3.0),
                       ("stl_per100", 1.8)], "deflections_36"),
    "perimeter_contester": ("Perimeter contester (3PT contests)",
                            [("is_big_max", 0), ("contests_3pt_36", 3.5)], "contests_3pt_36"),
    "mobile_big": ("Mobile big (contests out to the arc)",
                   [("is_big", 1), ("contests_3pt_36", 2.5)], "contests_3pt_36"),
    "help_rebounder": ("Back-line helper / rebounder",
                       [("drb_pct", 20.0), ("blk_per100", 1.0)], "drb_pct"),
}


# --- features ------------------------------------------------------------------------------

def blend_playtypes(last: pd.DataFrame | None, cur: pd.DataFrame | None,
                    w: float = CURRENT_WEIGHT) -> pd.DataFrame:
    """Blended possessions per play type, one row per player."""
    def wide(df, scale):
        if df is None or not len(df):
            return pd.DataFrame(columns=PLAY_TYPES)
        p = df.pivot_table(index="player_id", columns="play_type", values="poss",
                           aggfunc="sum", fill_value=0)
        return p.reindex(columns=PLAY_TYPES, fill_value=0) * scale
    out = wide(last, 1.0).add(wide(cur, w), fill_value=0).fillna(0)
    out["poss_blended"] = out[PLAY_TYPES].sum(axis=1)
    return out


def _tracking_blend(last, cur, cols, w=CURRENT_WEIGHT):
    """Sum counts as last + w*current; minutes the same way. One row per player."""
    def pick(df, scale):
        if df is None or not len(df):
            return pd.DataFrame(columns=cols + ["minutes_tracking"])
        d = df.drop_duplicates("player_id").set_index("player_id")
        return d[cols + ["minutes_tracking"]].apply(pd.to_numeric, errors="coerce") * scale
    return pick(last, 1.0).add(pick(cur, w), fill_value=0)


def build_features(pt_last, pt_cur, league_last, cs_last, cs_cur, dr_last, dr_cur,
                   hu_last, hu_cur, names: pd.DataFrame,
                   positions: pd.DataFrame | None = None,
                   matchups: pd.DataFrame | None = None) -> pd.DataFrame:
    p = blend_playtypes(pt_last, pt_cur)
    shares = p[PLAY_TYPES].div(p["poss_blended"].where(p["poss_blended"] > 0), axis=0)
    f = shares.copy()
    f["poss_blended"] = p["poss_blended"]
    f["creation_share"] = shares["isolation"] + shares["pnr_ball_handler"]
    f["movement_share"] = shares["off_screen"] + shares["handoff"]
    f["finisher_share"] = shares["pnr_roll_man"] + shares["cut"] + shares["putback"]

    off = (_tracking_blend(cs_last, cs_cur, ["catch_shoot_fg3a"])
           .rename(columns={"minutes_tracking": "min_cs"})
           .join(_tracking_blend(dr_last, dr_cur, ["drives"])
                 .rename(columns={"minutes_tracking": "min_dr"}), how="outer"))
    off["cs_3pa_36"] = 36 * off["catch_shoot_fg3a"] / off["min_cs"].where(off["min_cs"] > 0)
    off["drives_36"] = 36 * off["drives"] / off["min_dr"].where(off["min_dr"] > 0)
    hu = _tracking_blend(hu_last, hu_cur, ["deflections", "contested_shots_2pt",
                                           "contested_shots_3pt"])
    m = hu["minutes_tracking"].where(hu["minutes_tracking"] > 0)
    hu["deflections_36"] = 36 * hu["deflections"] / m
    hu["contests_2pt_36"] = 36 * hu["contested_shots_2pt"] / m
    hu["contests_3pt_36"] = 36 * hu["contested_shots_3pt"] / m
    hu = hu.rename(columns={"minutes_tracking": "def_minutes"})

    lg = league_last.drop_duplicates("player_id").set_index("player_id")[
        ["usg_pct", "ast_pct", "blk_per100", "stl_per100", "drb_pct", "role_group",
         "height", "position"]]
    f = (f.join(off[["cs_3pa_36", "drives_36"]], how="outer")
          .join(hu[["deflections_36", "contests_2pt_36", "contests_3pt_36", "def_minutes"]],
                how="outer")
          .join(lg, how="left"))
    big = f["role_group"].map({"big": 1, "wing": 0, "guard": 0})
    if positions is not None:   # rookies etc. have no league row: Spotrac "C" = big
        pos = positions.drop_duplicates("player_id").set_index("player_id")["position"]
        fallback = pos.reindex(f.index).map(
            lambda p: 1 if p == "C" else (0 if isinstance(p, str) and p else np.nan))
        big = big.fillna(fallback)
    f["is_big"] = big
    f["is_big_max"] = f["is_big"]
    # assignment difficulty (2025-26 matchups): usage of the players he guarded, and its
    # percentile among perimeter players with enough matchup possessions
    f["opp_usg_pct"] = np.nan
    f["opp_usg_pctile"] = np.nan
    if matchups is not None and len(matchups):
        mm = matchups[matchups["meets_minimum"].astype(bool)].drop_duplicates("def_player_id")
        f["opp_usg_pct"] = mm.set_index("def_player_id")["opp_usg_pct"].reindex(f.index)
        perim = f["opp_usg_pct"].where(f["is_big"] == 0).dropna()
        f["opp_usg_pctile"] = f["opp_usg_pct"].map(
            lambda v: np.nan if pd.isna(v) else float((perim < v).mean())).where(
            f["is_big"] == 0)
    f["usg_pct_max"] = f["usg_pct"]
    # slashing: drives or cuts well above typical, for players who aren't primarily
    # pick-and-roll creators (their drives are part of creation)
    f["slash_score"] = np.fmax(f["drives_36"] / 12.0, f["cut"] / 0.15).where(
        f["creation_share"].fillna(0) < 0.45)
    nm = names.drop_duplicates("player_id").set_index("player_id")["player_name"]
    f.insert(0, "player_name", nm.reindex(f.index))
    f.index.name = "player_id"
    return f


# --- rules ---------------------------------------------------------------------------------

def _meets(row, feat, minimum):
    v = row.get(feat)
    if pd.isna(v):
        return False
    if feat.endswith("_max"):                      # "at most" conditions
        return v <= minimum
    return v >= minimum


# If the left role qualifies, the right one is dropped (it describes the same thing, less).
SUPERSEDES = {("primary_creator", "secondary_creator"), ("offensive_hub", "secondary_creator"),
              ("primary_creator", "offensive_hub"), ("rim_protector", "help_rebounder"),
              ("point_of_attack", "hands_gambler")}


def assign(row: pd.Series, rules: dict) -> list[tuple[str, float]]:
    """Qualifying roles, strongest first (strength = rank feature / its threshold)."""
    hits = []
    for key, (_, conds, rank_feat) in rules.items():
        if all(_meets(row, f, m) for f, m in conds):
            thr = dict(conds).get(rank_feat, 1.0) or 1.0
            hits.append((key, float(row[rank_feat]) / thr))
    keys = {k for k, _ in hits}
    hits = [h for h in hits if not any(a in keys and b == h[0] for a, b in SUPERSEDES)]
    # the creator/hub label leads when it applies: it says the most about how he's used
    lead = {"primary_creator", "offensive_hub", "point_of_attack"}
    return sorted(hits, key=lambda h: (h[0] not in lead, -h[1]))


def _fmt(row, keys):
    labels = {"creation_share": "iso+PnR {:.0%}", "usg_pct": "usage {:.0f}%",
              "post_up": "post-ups {:.0%}", "movement_share": "off-screen+handoff {:.0%}",
              "cs_3pa_36": "{:.1f} C&S 3PA/36", "spot_up": "spot-ups {:.0%}",
              "finisher_share": "roll+cut+putback {:.0%}", "ast_pct": "AST {:.0f}%",
              "drives_36": "{:.1f} drives/36", "cut": "cuts {:.0%}",
              "blk_per100": "{:.1f} blk/100", "contests_2pt_36": "{:.1f} 2PT contests/36",
              "contests_3pt_36": "{:.1f} 3PT contests/36", "stl_per100": "{:.1f} stl/100",
              "opp_usg_pctile": "guards tougher assignments than {:.0%} of perimeter players",
              "deflections_36": "{:.1f} deflections/36", "drb_pct": "DRB {:.0f}%"}
    return ", ".join(labels[k].format(row[k]) for k in keys if k in labels and pd.notna(row[k]))


def label_players(f: pd.DataFrame) -> pd.DataFrame:
    out = []
    for pid, r in f.iterrows():
        rec = {"player_id": pid, "player_name": r["player_name"],
               "role_group": r.get("role_group"), "poss_blended": r.get("poss_blended"),
               "def_minutes_blended": r.get("def_minutes")}
        if pd.notna(r.get("poss_blended")) and r["poss_blended"] >= MIN_POSS:
            hits = assign(r, OFFENSE)
            rec["off_primary"] = OFFENSE[hits[0][0]][0] if hits else "Role player (no clear role)"
            rec["off_secondary"] = OFFENSE[hits[1][0]][0] if len(hits) > 1 else ""
            keys = [c for k, _ in hits[:2] for c, _ in OFFENSE[k][1]]
            keys = [x for c in keys for x in (("drives_36", "cut") if c == "slash_score" else (c,))]
            rec["off_evidence"] = _fmt(r, list(dict.fromkeys(keys)))
        else:
            rec["off_primary"], rec["off_secondary"] = "Not enough data", ""
            rec["off_evidence"] = ""
        if pd.notna(r.get("def_minutes")) and r["def_minutes"] >= MIN_MINUTES:
            hits = assign(r, DEFENSE)
            rec["def_primary"] = DEFENSE[hits[0][0]][0] if hits else "No standout activity"
            rec["def_secondary"] = DEFENSE[hits[1][0]][0] if len(hits) > 1 else ""
            keys = [c for k, _ in hits[:2] for c, _ in DEFENSE[k][1]]
            rec["def_evidence"] = _fmt(r, list(dict.fromkeys(keys)))
        else:
            rec["def_primary"], rec["def_secondary"], rec["def_evidence"] = (
                "Not enough data", "", "")
        out.append(rec)
    return pd.DataFrame(out)


def output_path(season: str) -> Path:
    return PROCESSED_DIR / f"roles_{season}.csv"


def load_inputs(season: str, last: str) -> dict:
    def rd(name):
        p = PROCESSED_DIR / name
        return pd.read_csv(p) if p.exists() else None
    d = {"pt_last": rd(f"playtypes_{last}.csv"), "pt_cur": rd(f"playtypes_{season}.csv"),
         "league_last": rd(f"league_players_{last}.csv"),
         "cs_last": rd(f"tracking_catch_shoot_{last}.csv"),
         "cs_cur": rd(f"tracking_catch_shoot_{season}.csv"),
         "dr_last": rd(f"tracking_drives_{last}.csv"),
         "dr_cur": rd(f"tracking_drives_{season}.csv"),
         "hu_last": rd(f"tracking_hustle_{last}.csv"),
         "hu_cur": rd(f"tracking_hustle_{season}.csv")}
    missing = [k for k in ("pt_last", "league_last") if d[k] is None]
    if missing:
        raise FileNotFoundError(f"Missing required inputs: {missing}")
    frames = [x[["player_id", "player_name"]] for x in d.values()
              if x is not None and "player_name" in x.columns]
    d["names"] = pd.concat(frames, ignore_index=True)
    d["matchups"] = rd(f"matchup_defenders_{last}.csv")
    sal = rd(f"salaries_{season}.csv")
    if sal is not None:
        d["positions"] = (sal.dropna(subset=["nba_player_id"])
                          .assign(player_id=lambda x: x["nba_player_id"].astype("int64"))
                          [["player_id", "position"]])
    return d


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--season", default="2026-27")
    ap.add_argument("--last-season", default="2025-26")
    args = ap.parse_args(argv)
    f = build_features(**load_inputs(args.season, args.last_season))
    roles = label_players(f)
    feats = f.drop(columns=["player_name"]).add_prefix("f_").reset_index()
    out = roles.merge(feats, on="player_id", how="left")
    out.to_csv(output_path(args.season), index=False)
    print(f"Players: {len(out)}")
    print(out["off_primary"].value_counts().to_string())
    print(out["def_primary"].value_counts().to_string())
    print(f"Wrote {output_path(args.season).relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
