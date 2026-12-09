"""Full freeze rehearsal, following FREEZE_CHECKLIST.md, without touching this repo, its
tags or GitHub. Offline.

    python -m src.freeze_rehearsal

Everything happens in a new, unique temporary folder (``mktemp``-style), so nothing can
mix with the real freeze. Steps:

1. Clone this repo locally (its committed state), copy ``data/raw`` and any uncommitted
   data in, commit there, and confirm the branch is ``main``.
2. QA, the full test suite and the 2025-26 dry run (stop on any failure).
3. Rehearsal export, validated; commit; local tag ``freeze-rehearsal``.
4. Archive, checksum verification, environment check (this venv vs the archive).
5. Fresh clone of the rehearsal clone at the tag; restore the archive; QA and tests;
   offline rebuild (``src.refresh``); re-export and compare with the frozen files; rerun
   the h7c backtest and check its folder is unchanged.
6. Atomic push of the branch and tag to a local bare repo (stands in for GitHub), then the
   publication receipt, and the scorer reading the receipt.

It prints PASS/FAIL per stage and where the temporary folder is (delete it afterwards).
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from src.data_ingestion import PROJECT_ROOT

TAG = "freeze-rehearsal"
FROZEN = "data/processed/freeze_rehearsal"


class Stop(Exception):
    pass


BACKTEST_DIR = "data/processed/backtest_2025-26"
# Display-only columns added to the coverage table after h7c was committed (h7k: the
# "lower confidence" label now also covers finishing and creation, with a reason). They
# never feed the tiers, the tests or the report, so they aren't part of "h7c unchanged".
LABEL_COLUMNS = ("confidence", "confidence_note")


def backtest_unchanged(repo: Path) -> list[str]:
    """Differences between a rerun backtest and the committed h7c files: every file
    byte-identical, except that coverage_feb4.csv may differ in the label columns only."""
    import io

    import pandas as pd
    out = []
    status = sh(["git", "status", "--porcelain", BACKTEST_DIR], repo).splitlines()
    for line in status:
        path = line[3:].strip()
        if not path.endswith("coverage_feb4.csv") or not line.startswith(" M"):
            out.append(line.strip())
            continue
        old = pd.read_csv(io.StringIO(sh(["git", "show", f"HEAD:{path}"], repo)))
        new = pd.read_csv(repo / path)
        keep = [c for c in old.columns if c not in LABEL_COLUMNS]
        extra = [c for c in new.columns if c not in old.columns and c not in LABEL_COLUMNS]
        if extra or [c for c in keep if c not in new.columns] or len(old) != len(new) or \
                not old[keep].astype(str).equals(new[keep].astype(str)):
            out.append(f"{line.strip()} (beyond the label columns)")
    return out


def sh(cmd: list[str], cwd: Path, ok_codes=(0,), quiet=True) -> str:
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if r.returncode not in ok_codes:
        raise Stop(f"`{' '.join(cmd)}` failed ({r.returncode}):\n"
                   + (r.stdout + r.stderr)[-1500:])
    return r.stdout


def py(args: list[str], cwd: Path) -> str:
    return sh([sys.executable, "-m", *args], cwd)


def git(args: list[str], cwd: Path) -> str:
    return sh(["git", "-c", "user.name=rehearsal", "-c", "user.email=rehearsal@local",
               *args], cwd)


def run(no_raw: bool = False) -> int:
    work = Path(tempfile.mkdtemp(prefix="freeze-rehearsal."))
    repo, check, origin = work / "repo", work / "check", work / "origin.git"
    results: list[tuple[str, str]] = []

    def stage(name, fn):
        t = time.time()
        try:
            note = fn() or ""
            word = "SKIPPED" if note.startswith("SKIPPED") else "PASS"
            results.append((name, word))
            print(f"{word:<5} {name} ({time.time() - t:.0f}s) {note}", flush=True)
            return True
        except Stop as e:
            results.append((name, "FAIL"))
            print(f"FAIL  {name}\n{e}", flush=True)
            return False

    def setup():
        sh(["git", "clone", "-q", str(PROJECT_ROOT), str(repo)], work)
        branch = sh(["git", "branch", "--show-current"], repo).strip()
        if branch != "main":
            raise Stop(f"the branch is {branch!r}, not main")
        raw = PROJECT_ROOT / "data" / "raw"
        if raw.exists():
            shutil.copytree(raw, repo / "data" / "raw")
        for sub in ("processed", "manual"):         # uncommitted data, as on freeze day
            shutil.copytree(PROJECT_ROOT / "data" / sub, repo / "data" / sub,
                            dirs_exist_ok=True)
        shutil.rmtree(repo / FROZEN, ignore_errors=True)
        git(["add", "-A"], repo)
        git(["commit", "-q", "--allow-empty", "-m", "Rehearsal: data"], repo)
        return "branch main" + ("" if raw.exists() else "; no data/raw here")

    def checks():
        out = py(["src.qa"], repo)
        if "Violations (packages presented as passing): 0" not in out:
            raise Stop("QA reports violations")
        py(["pytest", "-q"], repo)
        if "real acquisitions (15+ mpg, kept): 38" not in py(
                ["src.score_deadline", "--dry-run-2025-26"], repo):
            raise Stop("the dry run doesn't reproduce the 38")
        return "QA 0 violations, tests pass, dry run 38"

    def export():
        out = py(["src.freeze_export"], repo)
        if "Wrote and validated" not in out:
            raise Stop(out)
        git(["add", "-A"], repo)
        git(["commit", "-q", "-m", "Rehearsal: frozen predictions"], repo)
        git(["tag", "-a", TAG, "-m", "rehearsal"], repo)
        return "validated, committed, tagged locally"

    zip_ = work / "archive" / f"{TAG}.zip"

    def archive():
        py(["src.freeze_archive", "build", "--frozen", FROZEN, "--tag", TAG,
            "--out", str(zip_)], repo)
        out = py(["src.freeze_archive", "verify", str(zip_)], repo)
        return out.strip()

    def env():
        return py(["src.freeze_archive", "check-env", str(zip_)], repo).strip()

    def restore():
        sh(["git", "clone", "-q", str(repo), str(check)], work)
        sh(["git", "checkout", "-q", TAG], check)
        out = py(["src.freeze_archive", "restore", str(zip_), "."], check)
        dirty = sh(["git", "status", "--porcelain"], check).strip()
        if dirty:
            raise Stop("restored files differ from the tagged commit:\n" + dirty[:800])
        py(["src.qa"], check)
        py(["pytest", "-q"], check)
        return out.strip().split(";")[0]

    def rebuild_and_compare():
        if not no_raw:
            py(["src.refresh"], check)
        repro = work / "repro"
        py(["src.freeze_export", "--out", str(repro)], check)
        out = py(["src.freeze_export", "--compare", FROZEN, str(repro)], check)
        return ("(no offline rebuild: --no-raw) " if no_raw else "after offline rebuild: ") \
            + out.strip()

    def backtest():
        if no_raw:
            return "SKIPPED (--no-raw: the h7c raw download isn't on this machine)"
        py(["src.backtest"], check)
        problems = backtest_unchanged(check)
        if problems:
            raise Stop("the h7c backtest output changed:\n" + "\n".join(problems))
        return "h7c results identical to the committed files (display labels aside)"

    def publish():
        sh(["git", "init", "-q", "--bare", str(origin)], work)
        git(["push", "-q", "--atomic", str(origin), "main", TAG], repo)
        tags = sh(["git", "tag"], origin).split()
        head = sh(["git", "rev-parse", "main"], origin).strip()
        if TAG not in tags or head != sh(["git", "rev-parse", "HEAD"], repo).strip():
            raise Stop("the bare repo doesn't have both the branch and the tag")
        py(["src.freeze_export", "--receipt", "--frozen", FROZEN, "--tag", TAG], repo)
        out = sh([sys.executable, "-c",
                  "from pathlib import Path; from src import score_deadline as sd; "
                  f"print(sd.load_frozen(Path('{FROZEN}'))['meta']['published_at'])"], repo)
        if git(["status", "--porcelain", FROZEN], repo).strip():
            raise Stop("the receipt step touched the frozen folder")
        return f"atomic push of main + tag; receipt read back ({out.strip()})"

    print(f"Rehearsal folder: {work}", flush=True)
    ok = True
    for name, fn in (("Setup (local clone, branch main)", setup),
                     ("QA, tests, dry run", checks),
                     ("Export (validated) and local tag", export),
                     ("Archive + checksum verification", archive),
                     ("Environment vs archive", env),
                     ("Offline restore in a fresh clone (QA, tests)", restore),
                     ("Prediction comparison", rebuild_and_compare),
                     ("Historical backtest (h7c) unchanged", backtest),
                     ("Publication (bare repo) + receipt", publish)):
        if not ok:
            results.append((name, "not run"))
            continue
        ok = stage(name, fn)
    print("\nSUMMARY")
    for name, r in results:
        print(f"  {r.split()[0]:<8}{name}")
    print(f"\nTemporary folder (delete when done): {work}")
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--no-raw", action="store_true",
                    help="machines without data/raw: skip the offline rebuild and backtest")
    ap.add_argument("--check-backtest", action="store_true",
                    help="only check this folder's rerun backtest against the h7c files")
    args = ap.parse_args(argv)
    if args.check_backtest:
        problems = backtest_unchanged(Path.cwd())
        print("h7c results unchanged (display labels aside)." if not problems
              else "h7c backtest output changed:\n" + "\n".join(problems))
        sys.exit(1 if problems else 0)
    sys.exit(run(args.no_raw))


if __name__ == "__main__":
    main()
