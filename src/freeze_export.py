"""Write the frozen January 2027 predictions in the format ``src.score_deadline`` reads
(freeze spec v2.1). Offline: it reads only the processed files already on disk.

    python -m src.freeze_export                 # rehearsal -> data/processed/freeze_rehearsal/
    python -m src.freeze_export --final         # Jan 15 only -> data/processed/freeze_2027-01/
    python -m src.freeze_export --check DIR     # validate a folder (no writing)
    python -m src.freeze_export --compare A B   # reproduction: are two exports the same?
    python -m src.freeze_export --receipt       # after the tag: write the publication receipt

What each file holds (columns in ``score_deadline.SCHEMA``):

* ``snapshot_players``: everyone in the season-to-date NBA.com stats (1+ game).
* ``needs``: the app's "now" tiers, all 7 families. ``needs_sensitivity``: full health,
  point-of-attack left out (the P1 sensitivity run).
* ``family_scores``: the 7 family scores (P1 hits at 65+).
* ``pools``: for each buyer, every player on another team with 10+ games and 10+ mpg,
  ranked by the January need fit (``targets.coverage_fit``, the "now" fit the cards use),
  then this season's PIE, then player ID. Also ranked by PIE alone. ``fit`` and ``pie``
  are kept so the ranks can be checked.
* ``move``: every snapshot player's ``move_likelihood`` (``availability.move_likelihood``:
  his team's posture and his age band, last deadline's shrunk rates), keep tier, and the
  contract rule (no salary on the books next season, team below .500).
* ``lists``: each buyer's realistic targets in the app's order; ``verified`` is false for
  any card the app flags (``qa.card_flagged``: unverified roster count, a roster it can't fit).
* ``stars``: sellers' core players 26+ with the app's label. ``postures``: all 30 teams.
* ``freeze_meta.json``: window, data cutoff, commit, scoring settings, mode.
* ``MANIFEST.sha256``: a hash of every file above.

The rehearsal folder is never the frozen one; ``--final`` refuses to overwrite and refuses
data cut before Jan 14, 2027. Publication time goes in a separate receipt
(``freeze_2027-01.receipt.json``), so the frozen files and the tag never change.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src import availability as av
from src import big_swings as bs
from src import coverage as cv
from src import qa
from src import score_deadline as sd
from src import targets as tg
from src.data_ingestion import PROCESSED_DIR, PROJECT_ROOT

SEASON, LAST = "2026-27", "2025-26"
REHEARSAL_DIR = PROCESSED_DIR / "freeze_rehearsal"
FINAL_DIR = sd.FROZEN_DIR
WINDOW = {"window_start": "2027-01-15", "window_end": "2027-02-11",
          "scoring_date": "2027-02-25"}
FINAL_MIN_CUTOFF = "2027-01-14"
POOL_MIN_GAMES, POOL_MIN_MPG = 10, 10
NO_POA = "point_of_attack"
FLOAT_TOL = 1e-9


def team_codes() -> dict[str, str]:
    """team_slug -> NBA.com abbreviation (the code in the stats and trades files)."""
    from src.ui import TEAM_COLORS
    return {slug: v[0] for slug, v in TEAM_COLORS.items()}


def git_commit() -> dict:
    def run(*a):
        try:
            return subprocess.run(["git", *a], cwd=PROJECT_ROOT, capture_output=True,
                                  text=True, check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return ""
    return {"commit": run("rev-parse", "HEAD"),
            "uncommitted_code": bool(run("status", "--porcelain", "--", "src", "tests",
                                         "app.py"))}


def load(season: str = SEASON, last: str = LAST) -> dict:
    rd = lambda n: pd.read_csv(PROCESSED_DIR / n)  # noqa: E731
    return {"players": rd(f"players_{season}_to_date.csv"),
            "coverage": rd(f"coverage_{season}.csv"),
            "role_scores": rd(f"role_scores_{season}.csv"),
            "box": rd(f"skill_box_{season}.csv"),
            "last": rd(f"league_players_{last}.csv"),
            "budgets": rd(f"budgets_{season}.csv"),
            "standings": rd(f"standings_{season}.csv"),
            "salaries": rd(f"salaries_{season}.csv"),
            "tiers": rd(f"keep_tiers_{season}.csv"),
            "targets": rd(f"league_targets_{season}.csv"),
            "moves_last": rd(f"deadline_moves_{last}.csv")}


# --- the files ------------------------------------------------------------------------------

def snapshot(d: dict) -> pd.DataFrame:
    p = d["players"]
    p = p[pd.to_numeric(p["games"], errors="coerce").fillna(0) >= 1]
    return p[["player_id", "player_name", "team", "games", "mpg"]].sort_values(
        "player_id").reset_index(drop=True)


def needs(d: dict, code: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    c = d["coverage"].assign(team=lambda x: x["team_slug"].map(code))
    now = c[c["horizon"] == "now"][["team", "family", "tier"]]
    sens = c[(c["horizon"] == "full_health") & (c["family"] != NO_POA)][
        ["team", "family", "tier"]]
    key = ["team", "family"]
    return (now.sort_values(key).reset_index(drop=True),
            sens.sort_values(key).reset_index(drop=True))


def family_table(d: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(the full family-score table the model uses, the 7 families written out)."""
    fs = cv.family_scores(d["role_scores"])
    out = fs[list(cv.FAMILIES)].rename_axis("player_id").reset_index()
    return fs, out.sort_values("player_id").reset_index(drop=True)


def buyer_needs(d: dict) -> dict[str, pd.DataFrame]:
    n = cv.needs_rows(d["coverage"])
    return {slug: g for slug, g in n.groupby("team_slug")}


def pools(d: dict, snap: pd.DataFrame, fs: pd.DataFrame, code: dict) -> pd.DataFrame:
    """Every buyer's eligible pool, ranked. Rows are sorted by player ID before ranking, so
    the stable sorts break the last ties by player ID; the rank columns keep the positions
    from that ranking whatever order the rows are written in."""
    pie = d["box"].drop_duplicates("player_id").set_index("player_id")["pie"]
    last = d["last"].drop_duplicates("player_id").set_index("player_id")
    mpg_last = (last["minutes"] / last["games"]).where(last["games"] > 0)
    elig = snap[(snap["games"] >= POOL_MIN_GAMES) & (snap["mpg"] >= POOL_MIN_MPG)]
    elig = elig.sort_values("player_id").reset_index(drop=True)
    mins = [tg.player_minutes(m, mpg_last.get(p, np.nan))
            for p, m in zip(elig["player_id"], elig["mpg"])]
    rows = {int(p): (fs.loc[int(p)] if int(p) in fs.index else None)
            for p in elig["player_id"]}
    needs_by = buyer_needs(d)
    out = []
    for slug, team in sorted(code.items(), key=lambda x: x[1]):
        nd = needs_by.get(slug, pd.DataFrame(columns=["horizon", "tier", "family", "minutes"]))
        mine = elig["team"] != team
        p = elig[mine].copy()
        p["fit"] = [tg.coverage_fit(rows[int(pid)], m, nd)[0]
                    for pid, m, keep in zip(elig["player_id"], mins, mine) if keep]
        p["pie"] = p["player_id"].map(pie)
        o = p.sort_values(["fit", "pie"], ascending=False, kind="mergesort").index
        p.loc[o, "rank_need"] = np.arange(1, len(p) + 1)
        o = p.sort_values("pie", ascending=False, kind="mergesort").index
        p.loc[o, "rank_pie"] = np.arange(1, len(p) + 1)
        p["buyer"] = team
        out.append(p[["buyer", "player_id", "rank_need", "rank_pie", "fit", "pie"]])
    t = pd.concat(out, ignore_index=True)
    t[["rank_need", "rank_pie"]] = t[["rank_need", "rank_pie"]].astype(int)
    return t.sort_values(["buyer", "player_id"]).reset_index(drop=True)


def move(d: dict, snap: pd.DataFrame, code: dict) -> pd.DataFrame:
    rates = av.move_rates(d["moves_last"], av.RULES["likelihood_prior"])
    slug_of = {v: k for k, v in code.items()}
    posture = dict(zip(d["budgets"]["team_slug"], d["budgets"]["posture"]))
    age = d["players"].drop_duplicates("player_id").set_index("player_id")["age"]
    st = d["standings"].set_index("team_slug")
    below = (st["wins"] < st["losses"]).to_dict()
    sal = d["salaries"]
    nxt = sal[(sal["season"] == "2027-28") & (sal["section"] == "active")
              & (pd.to_numeric(sal["cap_hit"], errors="coerce").fillna(0) > 0)]
    on_books = set(pd.to_numeric(nxt["nba_player_id"], errors="coerce").dropna().astype(int))
    tiers = d["tiers"].dropna(subset=["nba_player_id"]).copy()
    tiers["nba_player_id"] = tiers["nba_player_id"].astype(int)
    keep = tiers.drop_duplicates("nba_player_id").set_index("nba_player_id")["tier"]
    m = snap[["player_id", "team"]].copy()
    m["posture"] = m["team"].map(slug_of).map(posture)
    m["move_likelihood"] = [av.move_likelihood(p, age.get(pid), rates)
                            for p, pid in zip(m["posture"], m["player_id"])]
    m["keep_tier"] = m["player_id"].map(keep)
    m["contract_rule"] = [(int(p) not in on_books) and bool(below.get(slug_of.get(t), False))
                          for p, t in zip(m["player_id"], m["team"])]
    return m[["player_id", "team", "move_likelihood", "keep_tier", "contract_rule"]]


def lists(d: dict, code: dict) -> pd.DataFrame:
    t = d["targets"].copy()
    t["buyer_code"] = t["buyer"].map(code)
    t["list_rank"] = t.groupby("buyer", sort=False).cumcount() + 1
    t["verified"] = [not qa.card_flagged(r) for r in t.itertuples()]
    out = t.rename(columns={"nba_player_id": "player_id"})[
        ["buyer_code", "player_id", "list_rank", "verified", "player_name"]]
    out = out.rename(columns={"buyer_code": "buyer"})
    out["player_id"] = pd.to_numeric(out["player_id"], errors="coerce").astype("Int64")
    return out.sort_values(["buyer", "list_rank"]).reset_index(drop=True)


def stars(d: dict, code: dict) -> pd.DataFrame:
    pool = bs.star_pool(d["tiers"])
    ids = d["tiers"].set_index(["team_slug", "player_name"])["nba_player_id"]
    s = pd.DataFrame({"player_id": [ids.get((t, n)) for t, n in zip(pool["team_slug"],
                                                                   pool["player_name"])],
                      "player_name": pool["player_name"], "team": pool["team_slug"].map(code),
                      "label": pool["tier"].map(bs.STAR_LABEL)})
    s["player_id"] = pd.to_numeric(s["player_id"], errors="coerce").astype("Int64")
    return s.sort_values(["team", "player_name"]).reset_index(drop=True)


def postures(d: dict, code: dict) -> pd.DataFrame:
    b = d["budgets"]
    label = b["posture"].replace({"buyer": "contender"})      # the app's word for it
    return pd.DataFrame({"team": b["team_slug"].map(code), "posture": label}) \
        .sort_values("team").reset_index(drop=True)


def build(d: dict) -> dict:
    code = team_codes()
    snap = snapshot(d)
    now, sens = needs(d, code)
    fs, fam = family_table(d)
    return {"snapshot_players": snap, "needs": now, "needs_sensitivity": sens,
            "family_scores": fam, "pools": pools(d, snap, fs, code),
            "move": move(d, snap, code), "lists": lists(d, code), "stars": stars(d, code),
            "postures": postures(d, code)}


def meta(d: dict, mode: str) -> dict:
    return {"season": SEASON, **WINDOW, "mode": mode,
            "data_cutoff": str(d["players"]["as_of"].max()),
            "exported_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            **git_commit(), "scoring_config": sd.SCORING_CONFIG}


# --- validation -----------------------------------------------------------------------------

def validate(folder: Path, d: dict | None = None) -> list[str]:
    """Problems with a frozen folder; empty = valid. Checks the files against the scorer's
    schema and the freeze rules, then scores them on a synthetic trade."""
    errs: list[str] = []
    for k, cols in sd.SCHEMA.items():
        p = folder / f"{k}.csv"
        if not p.exists():
            errs.append(f"{k}.csv is missing")
            continue
        miss = [c for c in cols if c not in pd.read_csv(p, nrows=0).columns]
        if miss:
            errs.append(f"{k}.csv lacks columns {miss}")
    m = folder / "freeze_meta.json"
    if not m.exists():
        errs.append("freeze_meta.json is missing")
    if errs:
        return errs
    meta_ = json.loads(m.read_text())
    errs += [f"freeze_meta.json lacks {k}" for k in sd.META_KEYS if k not in meta_]
    if "published_at" in meta_:
        errs.append("freeze_meta.json holds published_at (it belongs in the receipt)")
    f = sd.load_frozen(folder)
    snap, codes = f["snapshot_players"], set(team_codes().values())
    if not snap["player_id"].is_unique:
        errs.append("snapshot: duplicate player ids")
    if (snap["games"] < 1).any():
        errs.append("snapshot: players with 0 games")
    for k, n_fam in (("needs", 7), ("needs_sensitivity", 6)):
        n = f[k]
        if set(n["team"]) != codes or n.groupby("team").size().ne(n_fam).any():
            errs.append(f"{k}: expected 30 teams x {n_fam} families")
        if not set(n["tier"]) <= set(cv.TIER_ORDER) | {"not enough data"}:
            errs.append(f"{k}: unknown tiers {set(n['tier']) - set(cv.TIER_ORDER)}")
    if NO_POA in set(f["needs_sensitivity"]["family"]):
        errs.append("needs_sensitivity still has point-of-attack")
    if set(f["family_scores"].columns) != {"player_id", *cv.FAMILIES}:
        errs.append("family_scores: expected player_id plus the 7 families")
    # move probabilities: every snapshot player, each between 0 and 1
    mv = f["move"]
    if set(mv["player_id"]) != set(snap["player_id"]) or not mv["player_id"].is_unique:
        errs.append("move: not exactly one row per snapshot player")
    lk = pd.to_numeric(mv["move_likelihood"], errors="coerce")
    if lk.isna().any() or ((lk < 0) | (lk > 1)).any():
        errs.append(f"move: {int(lk.isna().sum())} missing and "
                    f"{int(((lk < 0) | (lk > 1)).sum())} out-of-range probabilities")
    # pools: rules, ranks a permutation, and the ranks recomputed from fit, PIE, player ID
    pl = f["pools"]
    if set(pl["buyer"]) != codes:
        errs.append("pools: not all 30 buyers")
    team = snap.set_index("player_id")
    pj = pl.join(team[["team", "games", "mpg"]], on="player_id")
    if (pj["team"] == pj["buyer"]).any():
        errs.append("pools: a buyer's own player is in its pool")
    if ((pj["games"] < POOL_MIN_GAMES) | (pj["mpg"] < POOL_MIN_MPG)).any():
        errs.append("pools: players below 10 games or 10 mpg")
    for b, g in pl.groupby("buyer"):
        n = len(g)
        for col in ("rank_need", "rank_pie"):
            if sorted(g[col]) != list(range(1, n + 1)):
                errs.append(f"pools {b}: {col} isn't 1..{n}")
        if "fit" in g and "pie" in g:
            s = g.sort_values("player_id")
            o = s.sort_values(["fit", "pie"], ascending=False, kind="mergesort")
            if list(o["rank_need"]) != list(range(1, n + 1)):
                errs.append(f"pools {b}: rank_need doesn't follow fit, PIE, player ID")
            o = s.sort_values("pie", ascending=False, kind="mergesort")
            if list(o["rank_pie"]) != list(range(1, n + 1)):
                errs.append(f"pools {b}: rank_pie doesn't follow PIE, player ID")
    if (f["postures"]["team"].sort_values().tolist() != sorted(codes)):
        errs.append("postures: not exactly the 30 teams")
    # package flags: the exported verified status matches the cards' flags
    if d is not None:
        t = d["targets"]
        flags = [qa.card_flagged(r) for r in t.itertuples()]
        unv = t["unverified"].fillna("").astype(str).str.len() > 0
        lst = f["lists"]
        if len(lst) != len(t):
            errs.append(f"lists: {len(lst)} rows, targets file has {len(t)}")
        elif int((~lst["verified"].astype(bool)).sum()) != int(sum(flags)):
            errs.append("lists: verified flags don't match the cards")
        elif not all(flags[i] for i in np.flatnonzero(unv.to_numpy())):
            errs.append("lists: an unverified card is exported as verified")
    # the scorer reads it: one synthetic trade between two real players
    try:
        a, b = pl.iloc[0], snap[snap["team"] == pl.iloc[0]["buyer"]].iloc[0]
        nm = snap.set_index("player_id")
        trade = pd.DataFrame([
            {"trade_id": "SYN", "trade_date": meta_["window_start"],
             "from_team": nm.loc[a["player_id"], "team"], "to_team": a["buyer"],
             "asset_type": "player", "player_name": nm.loc[a["player_id"], "player_name"],
             "waived_after_trade": "no", "announced_at": None},
            {"trade_id": "SYN", "trade_date": meta_["window_start"], "from_team": a["buyer"],
             "to_team": nm.loc[a["player_id"], "team"], "asset_type": "player",
             "player_name": b["player_name"], "waived_after_trade": "no",
             "announced_at": None}])
        r = sd.score(f, trade, {}, seed=sd.SEED)
        sd.report_score(r)
    except Exception as e:                      # noqa: BLE001 - any failure is a problem
        errs.append(f"scorer can't read the export: {type(e).__name__}: {e}")
    return errs


def summary(files: dict, meta_: dict) -> str:
    """PREDICTIONS.md: the readable version (OKC first, then every team A-Z)."""
    names = files["snapshot_players"].set_index("player_id")["player_name"]
    posture = dict(zip(files["postures"]["team"], files["postures"]["posture"]))
    n = files["needs"]
    pools_ = files["pools"]
    lst = files["lists"]
    lab = lambda f: tg.FAMILY_LABEL.get(f, f)  # noqa: E731
    L = [f"# January 2027 predictions ({meta_['mode']})", "",
         f"Data through {meta_['data_cutoff']}; commit {str(meta_.get('commit'))[:7]}; "
         f"scored trades {meta_['window_start']} to {meta_['window_end']}, scoring on "
         f"{meta_['scoring_date']}. What is scored and how: the freeze specification.", ""]
    teams = sorted(posture, key=lambda t: (t != "OKC", t))
    for t in teams:
        need = n[(n["team"] == t) & (n["tier"] == "need")]["family"].map(lab).tolist()
        mod = n[(n["team"] == t) & (n["tier"] == "moderate")]["family"].map(lab).tolist()
        top = pools_[pools_["buyer"] == t].nsmallest(5, "rank_need")["player_id"]
        mine = lst[lst["buyer"] == t].head(5)
        L += [f"## {t} ({posture[t]})", "",
              f"- Needs now: {', '.join(need) or 'none'}",
              f"- Weaker than most: {', '.join(mod) or 'none'}",
              "- Top 5 of the pool by need fit: " + ", ".join(names.get(p, str(p))
                                                             for p in top),
              "- Top 5 realistic targets: " + ", ".join(
                  f"{r.player_name}{'' if r.verified else ' (flagged)'}"
                  for r in mine.itertuples()), ""]
    return "\n".join(L) + "\n"


def write(folder: Path, files: dict, meta_: dict) -> None:
    folder.mkdir(parents=True, exist_ok=False)
    for k, df in files.items():
        df.to_csv(folder / f"{k}.csv", index=False)
    (folder / "freeze_meta.json").write_text(json.dumps(meta_, indent=2) + "\n")
    (folder / "PREDICTIONS.md").write_text(summary(files, meta_))
    lines = [f"{h}  {n}" for n, h in sd.frozen_hashes(folder).items()]
    (folder / "MANIFEST.sha256").write_text("\n".join(lines) + "\n")


def compare(a: Path, b: Path) -> list[str]:
    """Reproduction check: same files, same rows; numbers equal within 1e-9 (L6)."""
    diffs = []
    for k in sd.SCHEMA:
        pa, pb = a / f"{k}.csv", b / f"{k}.csv"
        if pa.read_bytes() == pb.read_bytes():
            continue
        x, y = pd.read_csv(pa), pd.read_csv(pb)
        if list(x.columns) != list(y.columns) or len(x) != len(y):
            diffs.append(f"{k}: different shape")
            continue
        for c in x.columns:
            if pd.api.types.is_numeric_dtype(x[c]) and pd.api.types.is_numeric_dtype(y[c]):
                xa, ya = x[c].to_numpy(float), y[c].to_numpy(float)
                if not np.allclose(xa, ya, rtol=0, atol=FLOAT_TOL, equal_nan=True):
                    diffs.append(f"{k}.{c}: numbers differ")
            elif not x[c].astype(str).equals(y[c].astype(str)):
                diffs.append(f"{k}.{c}: values differ")
    return diffs


def write_receipt(folder: Path, tag: str = "freeze-2027-01") -> Path:
    """After the commit is tagged and the predictions are public: the publication time,
    the tagged commit and every frozen file's hash, in a file next to the folder."""
    p = sd.receipt_path(folder)
    if p.exists():
        raise SystemExit(f"{p.name} already exists; a receipt is written once.")
    meta_ = json.loads((folder / "freeze_meta.json").read_text())
    g = git_commit()
    r = {"published_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
         "tag": tag, "commit": g["commit"], "export_commit": meta_.get("commit"),
         "data_cutoff": meta_.get("data_cutoff"),
         "prediction_hashes": sd.frozen_hashes(folder)}
    p.write_text(json.dumps(r, indent=2) + "\n")
    return p


def final_guard(d: dict, git: dict) -> None:
    """The real export stops unless the data is cut on or after Jan 14, 2027 and the code
    is committed."""
    cutoff = str(d["players"]["as_of"].max())
    if cutoff < FINAL_MIN_CUTOFF:
        raise SystemExit(f"Data cut {cutoff}: the freeze needs data through "
                         f"{FINAL_MIN_CUTOFF}. Stopped.")
    if git.get("uncommitted_code"):
        raise SystemExit("Uncommitted code changes: commit first. Stopped.")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--final", action="store_true", help="the real Jan 15 export")
    ap.add_argument("--out", type=Path, help="write here instead (tests, reproduction)")
    ap.add_argument("--check", type=Path, help="validate a folder and stop")
    ap.add_argument("--compare", nargs=2, type=Path, help="compare two exports and stop")
    ap.add_argument("--receipt", action="store_true", help="write the publication receipt")
    ap.add_argument("--frozen", type=Path, default=FINAL_DIR,
                    help="with --receipt: the frozen folder (default the January one)")
    ap.add_argument("--tag", default="freeze-2027-01", help="with --receipt: the tag")
    args = ap.parse_args(argv)
    if args.receipt:
        frozen = args.frozen if args.frozen.is_absolute() else PROJECT_ROOT / args.frozen
        print(f"Wrote {write_receipt(frozen, args.tag)}")
        return
    if args.compare:
        diffs = compare(*args.compare)
        print("Identical (within 1e-9)." if not diffs else "\n".join(diffs))
        sys.exit(1 if diffs else 0)
    d = load()
    if args.check:
        errs = validate(args.check, d)
        print("Valid." if not errs else "\n".join(errs))
        sys.exit(1 if errs else 0)
    folder = args.out or (FINAL_DIR if args.final else REHEARSAL_DIR)
    if args.final:
        final_guard(d, git_commit())
    if folder.exists():
        if args.final or folder == FINAL_DIR:
            raise SystemExit(f"{folder} exists; the frozen export is never overwritten.")
        import shutil
        shutil.rmtree(folder)                   # rehearsal and scratch folders only
    write(folder, build(d), meta(d, "final" if args.final else "rehearsal"))
    errs = validate(folder, d)
    if errs:
        print("EXPORT INVALID, do not publish:\n" + "\n".join(errs))
        sys.exit(1)
    shown = folder.relative_to(PROJECT_ROOT) if folder.is_relative_to(PROJECT_ROOT) else folder
    print(f"Wrote and validated {shown}")


if __name__ == "__main__":
    main()
