"""The private freeze archive (freeze spec v2.1 §6): everything needed to reproduce the
January 2027 predictions offline, with a hash for every file. Kept outside the repo
(``~/Documents/NBA Fit Finder/freeze-archives/``), never committed: the raw NBA.com, Spotrac
and ESPN files may not be redistributable.

    python -m src.freeze_archive build                 # after the tag, on Jan 15
    python -m src.freeze_archive build --frozen data/processed/freeze_rehearsal --tag freeze-rehearsal
    python -m src.freeze_archive verify ZIP            # every hash in the manifest
    python -m src.freeze_archive restore ZIP REPO      # into a fresh clone at the tagged commit
    python -m src.freeze_archive check-env ZIP         # this venv vs the archived environment

Layout inside the zip (January and h7c raw inputs kept apart):

    FREEZE_INFO.json     commit, tag, data cutoff, window, scoring settings, manual
                         overrides, Python and package versions, what each folder holds
    MANIFEST.sha256      sha256 of every other file
    raw_january/         data/raw/ except the h7c backtest download
    raw_h7c/             data/raw/2025-26/backtest/ (the Feb 4, 2026 download)
    processed/           data/processed/ (includes the frozen predictions)
    manual/              data/manual/ (hand-entered files and overrides)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import zipfile
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

from src import score_deadline as sd
from src.data_ingestion import PROCESSED_DIR, PROJECT_ROOT, RAW_DIR

MANUAL_DIR = PROJECT_ROOT / "data" / "manual"
H7C_RAW = RAW_DIR / "2025-26" / "backtest"
ARCHIVE_DIR = PROJECT_ROOT.parent / "freeze-archives"
SECTIONS = {        # zip folder -> (folder on disk, what it is)
    "raw_january": (RAW_DIR, "data/raw/ for the January model (everything except the "
                             "h7c backtest download)"),
    "raw_h7c": (H7C_RAW, "data/raw/2025-26/backtest/: the h7c backtest's Feb 4, 2026 "
                         "download"),
    "processed": (PROCESSED_DIR, "data/processed/, including the frozen predictions"),
    "manual": (MANUAL_DIR, "data/manual/: hand-entered files and overrides"),
}


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def files_for(section: str, root: Path | None = None) -> list[tuple[Path, str]]:
    """(file on disk, path in the zip) for one section."""
    base = (root / SECTIONS[section][0].relative_to(PROJECT_ROOT)) if root else \
        SECTIONS[section][0]
    if not base.exists():
        return []
    h7c = (root / H7C_RAW.relative_to(PROJECT_ROOT)) if root else H7C_RAW
    out = []
    for p in sorted(base.rglob("*")):
        if not p.is_file() or p.name == ".DS_Store":
            continue
        if section == "raw_january" and h7c in p.parents:
            continue
        out.append((p, f"{section}/{p.relative_to(base).as_posix()}"))
    return out


def _git(*a) -> str:
    try:
        return subprocess.run(["git", *a], cwd=PROJECT_ROOT, capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def info(frozen: Path, tag: str) -> dict:
    meta = json.loads((frozen / "freeze_meta.json").read_text())
    receipt = sd.receipt_path(frozen)
    manual = {p.name: _sha(p.read_bytes()) for p in sorted(MANUAL_DIR.glob("*")) if p.is_file()}
    posture = MANUAL_DIR / "team_posture.csv"
    return {
        "tag": tag, "commit": _git("rev-parse", "HEAD"),
        "tag_commit": _git("rev-list", "-n", "1", tag) or None,
        "uncommitted_changes": bool(_git("status", "--porcelain", "--", "src", "tests",
                                         "app.py")),
        "frozen_folder": frozen.relative_to(PROJECT_ROOT).as_posix(),
        "export_commit": meta.get("commit"), "data_cutoff": meta.get("data_cutoff"),
        "window": {k: meta.get(k) for k in ("window_start", "window_end", "scoring_date")},
        "scoring_config": meta.get("scoring_config"),
        "receipt": json.loads(receipt.read_text()) if receipt.exists() else None,
        "manual_overrides": {"files": manual,
                             "team_posture": posture.read_text() if posture.exists() else ""},
        "environment": {"python": sys.version, "platform": platform.platform(),
                        "packages": sorted(f"{k}=={v}" for k, v in installed().items())},
        "sections": {k: v[1] for k, v in SECTIONS.items()},
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def build(frozen: Path = sd.FROZEN_DIR, tag: str = "freeze-2027-01",
          out: Path | None = None) -> Path:
    out = out or ARCHIVE_DIR / f"{tag}.zip"
    if out.exists():
        raise SystemExit(f"{out} exists; archives are never overwritten.")
    if not (frozen / "freeze_meta.json").exists():
        raise SystemExit(f"No frozen export in {frozen}.")
    out.parent.mkdir(parents=True, exist_ok=True)
    manifest, counts = [], {}
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for section in SECTIONS:
            items = files_for(section)
            counts[section] = len(items)
            for p, name in items:
                b = p.read_bytes()
                z.writestr(name, b)
                manifest.append(f"{_sha(b)}  {name}")
        i = info(frozen, tag)
        i["file_counts"] = counts
        b = (json.dumps(i, indent=2) + "\n").encode()
        z.writestr("FREEZE_INFO.json", b)
        manifest.append(f"{_sha(b)}  FREEZE_INFO.json")
        z.writestr("MANIFEST.sha256", "\n".join(manifest) + "\n")
    return out


def read_manifest(z: zipfile.ZipFile) -> dict[str, str]:
    lines = z.read("MANIFEST.sha256").decode().splitlines()
    return {ln.split("  ", 1)[1]: ln.split("  ", 1)[0] for ln in lines if ln.strip()}


def verify(path: Path) -> list[str]:
    """Problems with an archive; empty = every file matches its hash and nothing is extra."""
    with zipfile.ZipFile(path) as z:
        man = read_manifest(z)
        names = set(z.namelist()) - {"MANIFEST.sha256"}
        errs = [f"missing: {n}" for n in sorted(set(man) - names)]
        errs += [f"not in the manifest: {n}" for n in sorted(names - set(man))]
        errs += [f"hash mismatch: {n}" for n in sorted(set(man) & names)
                 if _sha(z.read(n)) != man[n]]
        if "FREEZE_INFO.json" not in names:
            errs.append("FREEZE_INFO.json is missing")
    return errs


def restore(path: Path, repo: Path, allow_other_commit: bool = False) -> dict:
    """Unpack into a clone of the repo and check every restored file against the manifest.
    The clone must be at the archived commit (or the tag's commit)."""
    errs = verify(path)
    if errs:
        raise SystemExit("Archive fails verification:\n" + "\n".join(errs))
    with zipfile.ZipFile(path) as z:
        i = json.loads(z.read("FREEZE_INFO.json"))
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True,
                              text=True).stdout.strip()
        want = {i.get("commit"), i.get("tag_commit")} - {None, ""}
        if head not in want and not allow_other_commit:
            raise SystemExit(f"The clone is at {head[:7]}, the archive is from "
                             f"{', '.join(w[:7] for w in want)}. Check out the tag first.")
        man = read_manifest(z)
        for name in man:
            section, _, rel = name.partition("/")
            if section not in SECTIONS:
                continue
            dest = repo / SECTIONS[section][0].relative_to(PROJECT_ROOT) / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(z.read(name))
    bad = []
    for name, h in man.items():
        section, _, rel = name.partition("/")
        if section in SECTIONS:
            p = repo / SECTIONS[section][0].relative_to(PROJECT_ROOT) / rel
            if _sha(p.read_bytes()) != h:
                bad.append(name)
    if bad:
        raise SystemExit("Restored files don't match the manifest:\n" + "\n".join(bad))
    return {"commit": i.get("commit"), "files": sum(1 for n in man if "/" in n),
            "data_cutoff": i.get("data_cutoff")}


def installed() -> dict[str, str]:
    return {d.metadata["Name"].lower(): d.version for d in metadata.distributions()}


def check_env(path: Path, current: dict[str, str] | None = None,
              python: str | None = None) -> list[str]:
    """Differences between the running environment and the archived one: Python version
    (major.minor.micro) and every package's version. Empty = the same."""
    with zipfile.ZipFile(path) as z:
        env = json.loads(z.read("FREEZE_INFO.json"))["environment"]
    want = dict(p.lower().split("==", 1) for p in env["packages"])
    have = {k.lower(): v for k, v in (current if current is not None else installed()).items()}
    errs = []
    py_then, py_now = env["python"].split()[0], (python or sys.version).split()[0]
    if py_then != py_now:
        errs.append(f"python: archived {py_then}, running {py_now}")
    for k in sorted(set(want) | set(have)):
        if want.get(k) != have.get(k):
            errs.append(f"{k}: archived {want.get(k, 'not installed')}, "
                        f"running {have.get(k, 'not installed')}")
    return errs


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--frozen", type=Path, default=sd.FROZEN_DIR)
    b.add_argument("--tag", default="freeze-2027-01")
    b.add_argument("--out", type=Path)
    v = sub.add_parser("verify")
    v.add_argument("zip", type=Path)
    r = sub.add_parser("restore")
    r.add_argument("zip", type=Path)
    r.add_argument("repo", type=Path)
    r.add_argument("--allow-other-commit", action="store_true")
    e = sub.add_parser("check-env")
    e.add_argument("zip", type=Path)
    args = ap.parse_args(argv)
    if args.cmd == "check-env":
        errs = check_env(args.zip)
        print("The environment matches the archive." if not errs else "\n".join(errs))
        sys.exit(1 if errs else 0)
    if args.cmd == "build":
        frozen = args.frozen if args.frozen.is_absolute() else PROJECT_ROOT / args.frozen
        p = build(frozen, args.tag, args.out)
        errs = verify(p)
        print(f"Wrote {p}" + ("" if not errs else "\nBUT IT FAILS VERIFICATION:\n"
                                                  + "\n".join(errs)))
        sys.exit(1 if errs else 0)
    if args.cmd == "verify":
        errs = verify(args.zip)
        print("All files match the manifest." if not errs else "\n".join(errs))
        sys.exit(1 if errs else 0)
    r = restore(args.zip, args.repo, args.allow_other_commit)
    print(f"Restored {r['files']} files into {args.repo} (commit {str(r['commit'])[:7]}, "
          f"data cut {r['data_cutoff']}); all match the manifest.")


if __name__ == "__main__":
    main()
