# Freeze-day checklist: Friday, January 15, 2027

The rules are in the freeze specification (project doc `freeze-spec-2027-01.md`, v2.3). This is checklist v2: archive, verification and the restore test now come **before** publication.

- Work in the morning, before the first Jan 15 game.
- Run the commands from `~/Documents/NBA Fit Finder/nba-team-fit-finder` with the venv active.
- Do the steps in order. Any failure means following "If something fails" at the end.

## Before Jan 15

- [ ] Spotrac check for Houston and Phoenix (16 standard players on Spotrac) resolved, or still flagged on purpose. Their packages stay marked unverified until it's resolved. Memphis is back to 15 since Lovering was waived (Dec 15 refresh). It doesn't block the freeze.
- [ ] Full rehearsal passes on current data: `python -m src.freeze_rehearsal`.
  - Every stage should say PASS: export, archive and checksums, environment, offline restore, prediction comparison, h7c backtest, publication and receipt.
  - The rehearsal runs in its own temporary folder, with a local stand-in for GitHub. It never touches this repo, its tags or GitHub.
  - Delete the folder it names when you're done.
- [ ] Claude has Owen's OK for the freeze refresh requests to NBA.com (the same ~21 as a normal refresh).
- [ ] **By Jan 8: team postures final.** Refresh (with Owen's OK for the NBA.com requests), read the 30 postures `src.league_budgets` prints, and settle `data/manual/team_posture.csv`. Every override keeps a dated source in its note. After Jan 8 the file isn't changed, on freeze day included.
  - Revisit **Brooklyn** here: the rules moved it from seller to middle on the Dec 14 standings (9-16). No override was made on Dec 15; decide on Jan 8 with current standings and reporting.
- [ ] **At the Jan 8 refresh: recently traded players reconciled** (h7z4). In the NBA.com transactions log, find every trade officially dated Nov 14 or later (anything whose two-month no-aggregation window can still be open on Jan 15). For each player received, check that `data/manual/recent_trades.csv` has the right row:
  - columns: `player_name, team_slug, acquired, via, verified, note`;
  - `via` is `matching`, `exception` or `cap_room`; `verified` is `yes` only with a source for the method in the note (unverified cap room is treated as restricted);
  - no player missing, no duplicate row for the same team, a later trade of the same player added as a new row.
  - Then rebuild offline and read the QA section "Recently traded players": nothing in "Not on the listed team any more" that isn't explained, and 0 violations.

## 1. Start clean on main

```
git branch --show-current
git pull
git status
```
- [ ] The branch is **main**.
- [ ] Nothing to commit.
- [ ] `data/processed/freeze_2027-01` does **not** exist yet.

## 2. Save the pages that can't be downloaded

Save these into `~/Documents/NBA Fit Finder/`, all on the morning of Jan 15:
- the 30 Spotrac team pages;
- trade exceptions;
- future picks;
- ESPN injuries.

## 3. Refresh the data

```
python -m src.refresh --download
```
- [ ] The players file has `as_of` 2027-01-15: stats through the Jan 14 games.
- [ ] **Recheck all 30 postures** in the table the refresh prints (contender / middle / seller, "by hand" marks the overrides). Note any automatic label that looks wrong, and any override the rules now agree with, in the freeze notes. Don't edit the override file: a disagreement becomes a dated addendum, not a change.

## 4. Check rosters against the NBA.com transactions log

- **Rule:** every transaction officially dated Jan 14 or earlier is in the snapshot, and nothing dated Jan 15 or later is.
- Fix anything by hand and log each correction in `data/manual/freeze_roster_log.csv`, with these columns: `date, team, player, change, reason`.
- Any trade dated Jan 8 to Jan 14 also goes into `data/manual/recent_trades.csv` (h7z4), with a dated, sourced note.
- If anything changed, rebuild offline:
```
python -m src.refresh
```

## 5. QA and regression tests (all must pass)

```
python -m src.qa
python -m pytest -q
python -m src.score_deadline --dry-run-2025-26
```
- [ ] QA shows **0 violations**.
- [ ] Every test passes.
- [ ] The dry run reproduces the **38**.

## 6. Commit the data, then export

```
git add -A
git commit -m "Freeze data through Jan 14, 2027"
python -m src.freeze_export --final
```
- [ ] It prints **Wrote and validated data/processed/freeze_2027-01**.
- The export refuses to run if the data is cut before Jan 14, if any code is uncommitted, or if the frozen folder already exists.
- [ ] Read `data/processed/freeze_2027-01/PREDICTIONS.md` for a sanity check. Don't edit anything.

## 7. Commit and tag locally (nothing is pushed yet)

```
git add -A
git commit -m "Freeze January 2027 predictions"
git tag -a freeze-2027-01 -m "January 2027 predictions, data through Jan 14"
```

## 8. Build the archive, verify it, check the environment

```
python -m src.freeze_archive build
python -m src.freeze_archive verify "../freeze-archives/freeze-2027-01.zip"
python -m src.freeze_archive check-env "../freeze-archives/freeze-2027-01.zip"
```
- [ ] "All files match the manifest."
- [ ] "The environment matches the archive."

## 9. Restore test in a fresh clone of the local repo (offline)

Turn the Wi-Fi off first. Everything here runs offline and reuses the venv, so nothing gets installed.
```
REPO="$(pwd)"
ZIP="$HOME/Documents/NBA Fit Finder/freeze-archives/freeze-2027-01.zip"
WORK="$(mktemp -d /tmp/freeze-check.XXXXXX)"
git clone -q "$REPO" "$WORK/check"
cd "$WORK/check"
git checkout -q freeze-2027-01
python -m src.freeze_archive restore "$ZIP" .
python -m src.freeze_archive check-env "$ZIP"
python -m src.qa
python -m pytest -q
python -m src.refresh
python -m src.freeze_export --out "$WORK/repro"
python -m src.freeze_export --compare data/processed/freeze_2027-01 "$WORK/repro"
python -m src.backtest
python -m src.freeze_rehearsal --check-backtest
cd "$REPO"
```
- [ ] Restore reports that every file matches the manifest.
- [ ] The environment matches.
- [ ] QA shows 0 violations, and every test passes.
- [ ] The compare prints **Identical (within 1e-9)**.
- [ ] "h7c results unchanged". Every backtest file is byte-identical. The one exception: `coverage_feb4.csv` may differ in its display-only confidence label columns, which were added after h7c was committed.

Turn the Wi-Fi back on.

## 10. Publish (one atomic push)

```
git branch --show-current
git push --atomic origin main freeze-2027-01
```
- [ ] The branch is **main**.
- The push sends the commit and the tag together, or neither. **The push is the publication.**
- **If the push hits a network error,** don't retry or recover blindly. First check what GitHub has:
```
git ls-remote origin refs/heads/main refs/tags/freeze-2027-01
git rev-parse HEAD
```
  - **Remote main matches `HEAD` and the tag is listed:** the push was accepted, and the predictions **are published**. Go to step 11 and follow the after-push rules.
  - **Neither is there:** nothing was published. Push again once the network is back.

## 11. Write the publication receipt (right after the push)

```
python -m src.freeze_export --receipt
git add data/processed/freeze_2027-01.receipt.json
git commit -m "Publication receipt"
git push
```
- The receipt holds the publication time (UTC), the tagged commit and the hash of every frozen file.
- It sits next to the frozen folder, not inside it.

## 12. Keep a second copy of the archive

Copy `freeze-2027-01.zip` to a cloud drive or USB. It stays out of GitHub.

## If something fails

**Before the export (steps 1–5).**
- Nothing is frozen yet.
- Fix the problem.
- Start again from the step that failed. Any data step means going back to step 5.

**After the export, before the push (steps 6–9).** Nothing is public yet, so everything can be undone.
1. If the tag exists, delete it: `git tag -d freeze-2027-01`
2. If the frozen commit exists, undo it and keep the data commit.
   - First confirm HEAD **is** the frozen commit: `git log -1 --format=%s` must print "Freeze January 2027 predictions".
   - If it prints anything else, stop and work out where you are before resetting.
   - Then: `git reset --hard HEAD~1`
3. If the export ran but wasn't committed, remove the frozen folder: `rm -rf data/processed/freeze_2027-01`
   - The export never overwrites, so this step is required before exporting again.
4. If an archive was built, move it aside: `mv ../freeze-archives/freeze-2027-01.zip ../freeze-archives/failed-$(date +%H%M).zip`
   - The archive builder never overwrites either.
5. Delete the temporary folder from step 9.
6. Fix the problem, then redo from step 5.
7. Steps 6–9 must all pass on the same commit before step 10.

**After the push (steps 10–12).** The predictions are published.
- **Never** edit the frozen folder, re-export, delete or move the tag, or force-push.
- **If the receipt step fails:** fix it and write the receipt again. The receipt doesn't change the predictions.
- **If the archive is lost or damaged:** rebuild it from the tagged commit plus the raw files, with `build --out` and a new name, and note it.
- **Any problem found later** (a data error, a bug): record it in a dated addendum to the freeze spec. The scoring still runs on the frozen files as published.

## After the deadline (Feb 12–25)

1. Build `data/manual/deadline_trades_2026-27.csv`, hand-checked, with `announced_at` for any trade reported before the receipt's publication time.
2. On Feb 25, check the environment, then score:
```
python -m src.freeze_archive check-env "../freeze-archives/freeze-2027-01.zip"
python -m src.score_deadline
```
The scorer checks the receipt's hashes first and stops if any frozen file changed.
