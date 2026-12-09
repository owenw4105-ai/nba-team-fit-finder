# NBA Fit Finder

**A trade-deadline market map for all 30 NBA teams.** For each team it shows where the rotation is thin, which players it could realistically get, and a trade package that passes the salary-cap checks built into the tool. The Oklahoma City Thunder is the case study.

**Live app:** [nba-team-fit-finder.streamlit.app](https://nba-team-fit-finder.streamlit.app/?team=oklahoma-city-thunder) (opens on OKC; pick any team from the logo strip). The free host sleeps when idle, so the first load can take a few seconds.

> **Status (December 2026):** development is complete and frozen. On **January 15, 2027**, before the February 11 trade deadline, the tool's predictions will be frozen with a public timestamp. On **February 25** they'll be scored against the trades that actually happen, using rules fixed in advance. No predictive accuracy is claimed until then.

<!-- screenshot: ![Targets page for OKC: thin spots in the rotation and realistic targets](docs/screenshots/targets.png) -->

## What it does

- **Where the rotation is thin.** Each team's coverage in seven role families: creation, shooting, finishing, point-of-attack defense, perimeter defense, rim protection and size. Coverage counts minutes from players who actually do the job, shown both "right now" and "when everyone is healthy". Team stats sit beside each family as an independent check.
- **Realistic targets.** Players other teams could plausibly move. These come from team posture (contender, middle or seller), age and contract, and what moved at last season's deadline. Targets are ranked by how much of a thin spot they cover, their quality and their cost.
- **Trade packages.** For every target, the tool builds a package of at most two players (star deals allow up to four) that passes salary matching, apron, exception, roster-size and draft-pick (Stepien) checks for **both** teams. It shows rotation minutes before and after for both sides, and what each team loses.
- **Big swings.** Sellers' veteran core players who fit a contender, with the picks the buyer could add.
- **Team and player pages.** Roster tiles with role scores, a pick grid, standings, and a player pop-up with percentiles, season stats and a trade preview.

<!-- screenshots:
| Team page | Trade preview |
|---|---|
| ![Team page: roster tiles, picks and standings](docs/screenshots/team.png) | ![Player pop-up with the trade preview](docs/screenshots/trade.png) |
-->

**Packages are hypothetical.** They pass the checks the tool implements. They aren't a guarantee of league approval, and they aren't predictions of what will happen. Trade bonuses, base-year compensation, cash and three-team routes aren't modeled.

## How it works

```
NBA.com stats ─┐
Spotrac pages ─┼─▶ raw downloads ─▶ processed tables ─▶ model steps ─▶ app (reads files only)
ESPN injuries ─┘   (dated, never     (one command:     roles → role scores → coverage and needs
                    overwritten)      src.refresh)      → postures and keep tiers → availability
                                                        → packages (cap rules, both teams)
                                                        → targets and big swings
```

- **Role scores (0–100).** 14 roles from play types, tracking, hustle and rim-defense data. Each score combines how much of the job a player does with how well he does it, compared with players at his position. Three seasons are pooled, and small samples are pulled toward the position average.
- **Coverage and needs.** Expected minutes (one 240-minute rotation model for the whole app) times availability times role-score credit, summed by family. A **need** is a family in the bottom 25% of the league *and* below an adequate level, such as two shooters on the floor all game.
- **Availability and price.** Keep tiers come from team posture and each player's place in the rotation. Move likelihood is last deadline's trade rate by posture and age band. Package shapes and pick sweeteners follow what deals looked like at the 2025-26 deadline.
- **Packages.** The 2026-27 cap figures and trade rules are applied to both teams: salary-matching bands, aprons, trade exceptions, aggregation, roster limits, end-of-bench waivers and the Stepien rule.
- **Transparent rules.** There's no black-box model: every number in the app has its reason next to it.

**Data sources:**
- **NBA.com** (via `nba_api`): stats, tracking, play types and standings.
- **Spotrac**: salaries, cap sheets, trade exceptions and draft picks, from pages saved by hand.
- **ESPN**: injuries, from pages saved by hand.
- **Basketball-Reference**: a hand-checked log of 2025-26 deadline trades.

**Stack:** Python, pandas, NumPy and Streamlit. About 55 modules.

## What the evidence says so far

**Backtest on the 2025-26 deadline: no better than chance.**
- **Setup:** the needs model, frozen before the run, was applied to data as of the day before last season's deadline and compared with the 38 real acquisitions.
- **Needs:** 5 of 38 acquired players filled a flagged need, against 5.1 expected by chance (p = 0.62).
- **Rankings:** the need-fit ranking put acquired players at a median of about the 51st percentile of each buyer's pool. None were in a buyer's top 25.
- **Follow-up:** the model was not retuned after seeing this. The app now presents needs as "where the rotation is thin", not as trade predictions.
- **Later correction:** an audit found 4 acquisitions dropped because of accented names. With them included, the result is 7 of 42, p = 0.45: still chance. The original result stands as published, with that correction noted.

**Team stats as a cross-check.** Rank agreement between coverage and actual team stats is:
- strong for rim protection (0.59) and three-point volume (0.50);
- weak for size, creation and both perimeter-defense families;
- negative for finishing.

Finishing, creation and both perimeter-defense families are labeled lower confidence in the app.

## Quality, testing and reproducibility

- **780+ automated tests**, all offline. They include regression tests for each bug fixed.
- **Independent QA script** (`python -m src.qa`): it re-checks every presented package from the rule text and the raw files, not from the code that built the package.
  - The first audit found 1,080 rule violations, mostly the other team's salary matching, which wasn't being checked.
  - After the fixes: **0 violations**.
  - 377 packages are explicitly flagged as unverified, because Spotrac lists three teams above the 15-player limit and those rows aren't confirmed yet.
- **Reproducibility:**
  - Raw downloads are kept unchanged in dated folders.
  - The whole pipeline rebuilds offline from them.
  - A full freeze rehearsal restores an archive into a fresh clone and rebuilds everything offline. Its predictions matched within 1e-9, and the historical backtest results matched exactly.

## Timeline: the prospective test

| When | What |
|---|---|
| Dec 2026 | Development complete. Scoring rules, benchmarks and the freeze checklist fixed in advance. |
| **Jan 15, 2027** | Predictions frozen: committed, tagged, archived with checksums, plus a separate publication receipt. |
| Feb 11, 2027 | NBA trade deadline. |
| **Feb 25, 2027** | Frozen predictions scored with `src.score_deadline`. Results published whatever they show. |

**What gets scored:**
- **Main tests:**
  1. Do acquired players fill a flagged need?
  2. Do they rank high in the buyer's need-fit ranking?
  3. Does move likelihood separate players who were traded from those who weren't?
- **How:** each is tested against a random benchmark (and PIE or a simple contract rule where relevant), with Holm-adjusted p-values and effect sizes.
- **Not scored:** trade packages are exploration, not predictions.

With about 35–40 acquisitions, an "inconclusive" result is likely even if the model has modest skill. That was stated before the freeze.

## Known limitations

- Needs describe roster construction. Teams also trade for opportunity, assets or salary, so needs alone may never predict deals well.
- Defensive roles rely on noisy proxies. Point-of-attack and perimeter defense are lower confidence.
- Spotrac pages are imported by hand. Houston, Phoenix and Memphis currently list 16 standard players, so their deals stay flagged as unverified.
- About 10 draft picks use fallback values.
- Not modeled: trade bonuses, base-year compensation, cash, three-team trades.
- Keep tiers are rule-based. OKC is the only team with a hand-set override, and Washington's posture is set by hand.

## Run it locally

```bash
git clone https://github.com/owenw4105-ai/nba-team-fit-finder.git
cd nba-team-fit-finder
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q
streamlit run app.py
```

The app reads only the committed files in `data/processed/` and `data/manual/`. It needs no API keys and makes no network requests.

To rebuild the data, run `python -m src.refresh` (offline, from saved downloads) or `python -m src.refresh --download` (fetches fresh NBA.com stats). The raw downloads aren't in git, so a fresh clone can run the app and the tests but can't rebuild from raw.

**More detail:**
- [`docs/DATA_PIPELINE.md`](docs/DATA_PIPELINE.md): every pipeline step and its outputs.
- [`FREEZE_CHECKLIST.md`](FREEZE_CHECKLIST.md): the January freeze procedure.
- The app's **How it works** page.
