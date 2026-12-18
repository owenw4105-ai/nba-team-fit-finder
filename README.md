# NBA Fit Finder

**A trade-deadline market map for all 30 NBA teams.** For each team, it shows where the rotation is thin, which players the team could realistically get, and a trade package that passes the salary-cap checks built into the tool. The Oklahoma City Thunder is the case study.

**30 NBA teams · 7 role families · 780+ automated tests · reproducible offline pipeline**

**Live app:** [nba-team-fit-finder.streamlit.app](https://nba-team-fit-finder.streamlit.app/?team=oklahoma-city-thunder). The first load can take a few seconds while the app wakes up.

> **Status:** development is complete and frozen (December 2026). The predictions will be frozen with a public timestamp on **January 15, 2027** and scored against the real trades on **February 25, 2027**. Prospective predictive performance has not yet been established.

![OKC targets page: thin spots in the rotation and realistic targets](docs/screenshots/targets.png)

## What it does

- **Where the rotation is thin:** coverage in seven role families, now and at full health, with team stats beside each family.
- **Realistic targets:** players other teams could plausibly move, based on team posture, age, contract and last deadline's trade rates. They're ranked by how much of a thin spot they cover, their quality and their cost.
- **Trade packages:** up to 2 players (4 in star deals). Salary matching, aprons, exceptions, roster limits and the Stepien rule are checked for **both** teams, with rotation minutes before and after.
- **Big swings, team pages, player pop-ups:** sellers' veteran core players, roster tiles, a pick grid and a trade preview.

| Team page | Trade preview |
|---|---|
| ![Team page: roster tiles, picks and standings](docs/screenshots/team.png) | ![Player pop-up, trade tab](docs/screenshots/trade.png) |

**Packages are hypothetical.**
- **Verified packages** pass every cap check the tool implements, but that isn't a guarantee of league approval.
- **Flagged packages** (511 of 3,247 cards) say so on the card:
  - 288 are **unverified**, because Spotrac lists Houston, Phoenix and Memphis at 16 standard players, which isn't confirmed;
  - the rest would force a team to cut a rotation player to make roster room.
- **Not modeled:** trade bonuses, base-year compensation, cash, three-team trades.

## How it works

```
NBA.com stats ─┐
Spotrac pages ─┼─▶ raw downloads ─▶ processed tables ─▶ model steps ─▶ app (reads files only)
ESPN injuries ─┘   (dated, never     (one command:     roles → role scores → coverage and needs
                    overwritten)      src.refresh)      → postures and keep tiers → availability
                                                        → packages (cap rules, both teams)
                                                        → targets and big swings
```

- **Role scores (0–100)** for 15 roles (11 feed the needs, 4 are descriptive): how much of the job a player does, times how well, compared with his position. Three seasons are weighted 2 / 1 / 0.5 and by sample size. Small samples are pulled toward the position average.
- **Coverage** for each family: expected minutes (one 240-minute rotation model) × availability (1 healthy, 0.75 out short-term, 0 out long-term; applied once, then the rotation is refitted to 240) × credit (0 at a role score of 45 or less, 1 at 65+).
- **Need:** bottom 25% of the league *and* below an adequate level.

Details: the methods write-up, and the step-by-step pipeline in [`docs/DATA_PIPELINE.md`](docs/DATA_PIPELINE.md).

**Data:** NBA.com via `nba_api`; Spotrac (salaries, cap sheets, exceptions, picks) and ESPN (injuries) from pages saved by hand; and a hand-checked log of 2025-26 deadline trades from Basketball-Reference.

**Stack:** Python, pandas, NumPy, Streamlit.

## Historical backtest: no demonstrated predictive advantage

The frozen needs model, run on data as of the day before the 2025-26 deadline (through Feb 4, 2026), against the 38 real acquisitions:
- **Needs:** 5 of 38 acquired players filled a flagged need, against 5.1 expected by chance (p = 0.62).
- **Rankings:** acquired players sat at a median of about the 51st percentile of the buyer's pool, and none was in a top 25.
- **Correction, found later:** accented names had dropped 4 acquisitions. With them it's 7 of 42 (p = 0.45), still no demonstrated predictive advantage. The original result stands as published.

The model wasn't retuned. The app presents needs as thin spots, not trade predictions.

**Team-stat cross-check** (Spearman, 30 teams, as of Dec 7, 2026): rim protection 0.59 and three-point volume 0.50 agree; other families are weak, and finishing is negative.

## Quality, testing and reproducibility

- **0 detected violations across implemented QA checks.** `python -m src.qa` re-derives every package's cap checks from the rule text and raw files. The first audit found 1,080 violations, mostly the unchecked other-team salary matching. All were fixed.
- **780+ offline tests.** In a fresh clone, one is skipped because it needs a local-only matchup file.
- **Reproducible:** in a full freeze rehearsal, an archive restored into a fresh clone was rebuilt offline. Predictions matched within 1e-9, and the historical backtest results matched exactly.

## Prospective test

| Date | Step |
|---|---|
| Jan 15, 2027 | Predictions frozen: tagged commit, checksummed archive, publication receipt |
| Feb 11, 2027 | NBA trade deadline |
| Feb 25, 2027 | Scored with rules fixed in advance; results published whatever they show |

Scored: do acquired players fill flagged needs, do they rank high for the buyer, and does move likelihood pick out who gets traded. Each is compared with random and simple baselines (Holm-adjusted). Trade packages aren't scored.

## Known limitations

- Needs describe roster construction. Teams also trade for opportunity, assets or salary.
- Defensive roles use noisy proxies. Four families are marked lower confidence.
- Spotrac and ESPN pages are imported by hand. About 10 picks use fallback values.
- Players acquired by trade in the last two months can't have their salary combined with a teammate's (CBA Art. VII, Sec. 6(j)(4)(i)). The app applies this from a hand-kept list of this season's trades (`data/manual/recent_trades.csv`) with how each was acquired; packages that need such a salary show the first legal date.
- Keep tiers are rule-based. OKC's keep tiers are set by hand, and so are three team postures (Washington and Chicago sellers, Utah middle), each with a dated source.
- Some real trade types aren't modelled: taking on salary in exchange for picks, younger-for-older core swaps, and rebuilding teams buying established core players for later seasons. Sellers' Help now lists can include aging role players priced in picks, and "core" (big contract or top-3 minutes) can include players who aren't stars. These are on the post-deadline list.
- About 35–40 acquisitions a season makes "inconclusive" a likely result even for a modestly skilled model.

## Run it locally

Python 3.13 or 3.14 (the versions the test suite has been run on).

```bash
git clone https://github.com/owenw4105-ai/nba-team-fit-finder.git
cd nba-team-fit-finder
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q
streamlit run app.py
```

The app reads only committed files: no keys, no network. Rebuilding the data (`python -m src.refresh`) needs the raw downloads, which aren't in git. The freeze procedure is in [`FREEZE_CHECKLIST.md`](FREEZE_CHECKLIST.md).

## Author

**Owen Williams**: Data Science, Accounting Analytics | University of Arkansas
[LinkedIn](https://www.linkedin.com/in/owen-t-williams)
