# Data pipeline: detailed technical reference

The step-by-step reference for every download, build step and output file, moved here from the old README on 2026-12-08 without other changes. The project overview is in the [README](../README.md). Some sections describe earlier stages: the v1 fit-score model, and steps marked "not used by the app yet" that the app now uses. Each step's module docstring in `src/` is the current word.

## NBA Team Fit Finder — Oklahoma City Thunder

A trade finder for the Oklahoma City Thunder that asks the questions in a front office's
order: **budget** (cap, aprons, trade exceptions, tax), **availability** (who could OKC
actually get, and roughly for what), **need** (what the rotation is missing now and at full
health), then **fit and quality**. Every number in the app comes with its reason.

> **Status (2026-12-06):** the app is the **Trade Finder**: budget, needs, a "Help now"
> ranking, an "Upside bets" list and player detail. The earlier v1 fit-score page has been
> removed from the app; its model code (`src/fit_model.py`, `src/feature_engineering.py`,
> ...) and golden tests are kept for reference.

## Run it

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m pytest
streamlit run app.py
```

- `source .venv/bin/activate`: Windows: .venv\Scripts\activate
- `streamlit run app.py`: the Trade Finder (needs the files built by the steps below)

## Getting real data

Three steps. Steps 1 and 3 are commands; step 2 is research.

**1. Pull league stats and OKC's roster from NBA.com**
```bash
python -m src.data_ingestion --season 2025-26 --roster-season 2026-27
```
Saves raw responses to `data/raw/2025-26/`: per table, the body exactly as NBA.com sent
it (`<table>.response.json`) and the table exactly as parsed (`<table>.csv`, nothing
added), plus a separate `manifest.json` with the retrieval time and request parameters.
Raw files are written only after every required table arrives. Also writes one tidy row
per player to `data/processed/league_players_2025-26.csv`, and the roster to
`data/processed/okc_roster.csv`. NBA.com can be slow; the script retries. To rebuild
from saved raw files without the network: add `--from-raw`.

**2. Fill in `data/manual/candidates_manual.csv`**, one row per candidate:

| column | what to put |
|---|---|
| `player_name` | as NBA.com spells it (or give `player_id` to be exact) |
| `current_team` | team he is on now (the stats only know his 2025-26 team) |
| `role_group_override` | optional: `guard` / `wing` / `big` if the auto-mapping is wrong |
| `archetype` | your short label, e.g. "3-and-D wing" |
| `salary_musd`, `contract_years_remaining`, `option_type` | from a contract source |
| `acquisition_route` | `trade` or `free_agent` |
| `availability_confidence` | `high` / `medium` / `low` / `unknown` |
| `availability_evidence` | one line: what the evidence actually says |
| `asset_cost_category` | `low` / `medium` / `high` / `unknown` |
| `contract_source_url`, `availability_source_url` | links you checked |
| `last_verified` | date you checked, `YYYY-MM-DD` |
| `health_note` | optional: any injury that affects this season (downgrades "plausible") |
| `notes` | anything else worth remembering |

A candidate counts as **verified** only with both URLs and a `last_verified` date within
30 days. Everything else shows as *unverified* in the app.

**3. Build the candidate file**
```bash
python -m src.build_candidates --season 2025-26
```
Joins your list to the stats by NBA.com player ID and reports any name it can't match
(it never guesses). (This fed the removed v1 page; the Trade Finder doesn't use it.)

## Tracking data (data only, not used by the model yet)

```bash
python -m src.tracking_ingestion --season 2025-26
python -m src.tracking_ingestion --season 2025-26 --from-raw
```

- `python -m src.tracking_ingestion --season 2025-26`: 3 requests to NBA.com
- `python -m src.tracking_ingestion --season 2025-26 --from-raw`: rebuild, no network

Downloads catch-and-shoot, drives and hustle stats for the regular season. Each download gets
its own dated folder under `data/raw/<season>/tracking/` (never overwritten) containing, per
table, the response body exactly as NBA.com sent it (`<table>.response.json`) and the table
exactly as nba_api parsed it (`<table>.csv`, nothing added). Retrieval time, season and request
parameters are in a separate `manifest.json`. Three cleaned files are written:
`data/processed/tracking_{catch_shoot,drives,hustle}_<season>.csv` (one row per player ID;
missing values stay missing). Only rates that cannot exceed 1 (FG%, 3P%, FT%, hustle shares)
are converted from a 0-100 scale when needed; other ratios such as `DRIVE_PTS_PCT` are kept
as NBA.com sends them, and an out-of-range value stops the build. The app and scores don't
use them yet.

## Tracking features (v2 inputs, not used by the model yet)

`src/tracking_features.py` turns the committed tracking files into per-player features:
catch-and-shoot 3P% (recomputed from makes and attempts) and 3PA per 36, plus deflections and
3PT/2PT contests per 36. Each rate uses its own table's minutes (hustle covers only some
games). Zero or missing minutes give a missing rate, never 0. A blank catch-and-shoot 3PA
counts as 0 attempts only when the league file confirms 0 total 3PA; 0 attempts means volume 0
and a missing 3P%. Every league player keeps a row. Shrinkage settings (`SHRINKAGE`: 3P% k = 150
attempts, per-36 rates k = 100 minutes) are kept separate from the features and use v1's
`shrink_toward_mean`; a confirmed 0 volume stays 0. Deflections and contests measure defensive
**activity**, not effectiveness. Nothing in the app or the v1 model uses these yet.

## Defensive matchups (data only, not used by the model yet)

```bash
python -m src.matchup_ingestion --season 2025-26
python -m src.matchup_ingestion --season 2025-26 --from-raw
```

- `python -m src.matchup_ingestion --season 2025-26`: 1 request to NBA.com (~20 MB)
- `python -m src.matchup_ingestion --season 2025-26 --from-raw`: rebuild, no network

Downloads who-guarded-whom totals for the regular season in one league-wide request
(`LeagueSeasonMatchups`, all filters blank). The raw download goes into its own dated folder
under `data/raw/<season>/matchups/` (never overwritten): the response exactly as NBA.com sent
it, the table exactly as parsed, and a separate `manifest.json` written last. The cleaned file
`data/processed/matchups_<season>.csv` has one row per defender + offensive player (a traded
defender's teams are combined, as NBA.com returns them) and is kept local, not in git.
Minutes come from `MATCHUP_TIME_SEC`; the help-defense columns are left out because NBA.com
does not fill them in; FG%/3P% with 0 attempts are blank. Every check runs before anything is
written, and any failed check (bad IDs, a repeated pair, a season mismatch, minutes or
percentages that don't add up, a non-zero help value) stops the build with examples.

## Salaries and budget rules (data + rules only, not used by the app yet)

Salaries come from Spotrac team pages that you save from your browser
(`https://www.spotrac.com/nba/<team>/yearly`; Chrome: File → Save Page As → "Webpage, HTML
Only"; Safari: File → Save As → "Page Source"). Nothing here downloads anything.

```bash
python -m src.spotrac_ingestion --import ~/Downloads/*Multi-Year*.html
python -m src.spotrac_ingestion --build --season 2026-27
```

- `python -m src.spotrac_ingestion --import ~/Downloads/*Multi-Year*.html`: copy into data/raw/spotrac/<today>/
- `python -m src.spotrac_ingestion --build --season 2026-27`: parse the newest folder

`--import` copies each page unchanged to `data/raw/spotrac/<date>/<team>.html` (local, not
in git) with a `manifest.json` of SHA-256 hashes. `--build` writes
`data/processed/salaries_2026-27.csv` (one row per player, section and season: cap hit,
option/UFA/RFA/two-way status, trade restriction) and `data/processed/team_cap_2026-27.csv`
(Spotrac's own team totals and roster counts). The build stops if a page's player rows don't
add up to its totals. NBA.com IDs are matched by exact (normalized) name; put any fixes in
`data/manual/spotrac_id_map.csv`. Unmatched names are listed, never guessed.

`src/cap_rules.py` (figures in `src/cap_config.py`, with sources) checks one team's side of a
trade: luxury tax by bracket, apron position, salary matching (expanded bands below the first
apron, 100% above it), trade exceptions (an exception created before the offseason hard-caps
the team at the first apron), hard caps from aggregating or sending cash, and roster spots
needed. Deliberately not modelled: Bird rights, cap holds, trade kickers, sign-and-trades.
OKC's draft picks and trade exceptions are hand-entered in `data/manual/okc_draft_picks.csv`
and `data/manual/okc_trade_exceptions.csv` (empty until the amounts are confirmed).

## Live app (Streamlit Community Cloud)

Live link: _add it here once deployed_

The app only reads committed files (`data/processed/`, `data/manual/`); it never touches the
network or the git-ignored `data/raw/` (a test checks this: `tests/test_deploy.py`). So the
cloud copy needs no keys and no setup.

To deploy (Streamlit's site may look a little different):
1. Push this repo to GitHub.
2. On share.streamlit.io, sign in with GitHub and choose **Create app**.
3. Pick the repo, branch `main`, main file `app.py`. Under advanced settings, choose
   Python 3.12 or newer.
4. Deploy. The app installs `requirements.txt` and starts.

To update the live data: `python -m src.refresh` (or `--download`) on your computer, then
commit and push. The cloud app picks up the new files. Free apps go to sleep when nobody
has used them for a while; the next visitor waits a moment while it wakes.

## Update everything (one command)

```bash
python -m src.refresh
python -m src.refresh --download
python -m src.refresh --dry-run
```
The first rebuilds every output from what's already saved, with no network. The second
first gets fresh NBA.com stats (about 25 requests: season-to-date minutes and standings,
player index, box/advanced/pull-up/rim defense, play types, tracking, team stats), then
rebuilds.
The third lists the steps without running anything.

Pages saved by hand (ESPN injuries, Spotrac trade exceptions and future picks) are picked
up automatically from `~/Documents/NBA Fit Finder/` when the saved copy is newer than the
last import. Spotrac salary pages are imported the usual way (`src.spotrac_ingestion
--import`); the refresh reports how old they are. A step that fails stops the steps after
it. The summary (steps, imports, stale pages, each team's top targets compared with before)
is printed and saved to `data/refresh_log/<date>.txt`.

## This season so far (data only)

```bash
python -m src.current_season --season 2026-27
python -m src.current_season --season 2026-27 --from-raw
```

- `python -m src.current_season --season 2026-27`: 2 requests to NBA.com
- `python -m src.current_season --season 2026-27 --from-raw`: rebuild, no network

Downloads 2026-27 season-to-date player games/minutes and the standings into a dated raw
folder (`data/raw/2026-27/current/<date>/`, never overwritten, with a manifest) and writes
`data/processed/players_2026-27_to_date.csv` and `data/processed/standings_2026-27.csv`
(with each team's Spotrac slug). Re-run `python -m src.spotrac_ingestion --build` afterwards:
the players file gives NBA.com IDs to rookies and players who missed last season.
The standings file also keeps home/road, last 10, streak, games back and points for/against
for the app's reference strip (empty if a download didn't have them).

```bash
python -m src.season_stats --season 2026-27
python -m src.season_stats --season 2026-27 --fetch-last
```
The first is offline. The second first downloads last season's full totals (1 request to
NBA.com, saved under `data/raw/2025-26/season_totals/<date>/`); without them, last season's
line comes from the trade-deadline snapshot and is labelled "2025-26 (thru Feb 4)".
Turns the saved NBA.com totals (this season's `player_totals`, last season's `totals`) into
`data/processed/season_stats.csv`: per-game points, rebounds, assists, shooting and so on.
The app's roster table uses it; without it the roster shows minutes only.

Name matching between Spotrac and NBA.com treats curly and straight apostrophes alike and
initials with or without dots ("C.J." = "CJ"). Nicknames go in `data/manual/name_aliases.csv`.
OKC's trade exceptions (`data/manual/okc_trade_exceptions.csv`, amounts approximate until
confirmed) and the players Owen would send out as matching salary
(`data/manual/okc_outgoing_salary.csv`) are hand-entered.

## Availability: who could OKC realistically get? (not used by the app yet)

```bash
python -m src.availability
```

- `python -m src.availability`: writes data/processed/availability_okc_2026-27.csv

For every player on another team: whether he can be traded today (Spotrac trade
restrictions), the cheapest legal way for OKC to take him on **without going over the
second apron** (picks only into a trade exception, or salary matching with the players in
`data/manual/okc_outgoing_salary.csv`), the luxury-tax change, roster spots needed, and a
rough **price tier** (minimum/two-way, second-round picks, protected first/prospect, real
asset) with the reasons in words. Tiers are hand-set starting rules in `RULES`
(`src/availability.py`): contract size, minutes this season vs last, last season's PIE,
age, and team posture (seller ≤ .400, buyer ≥ .600). They are a first pass to review, not
a model. `--budget-line first_apron` tightens the line.

## Play types (data only, for player roles)

```bash
python -m src.playtype_ingestion --season 2025-26
python -m src.playtype_ingestion --season 2026-27
python -m src.playtype_ingestion --season 2025-26 --from-raw
```

- `python -m src.playtype_ingestion --season 2025-26`: 11 requests to NBA.com
- `python -m src.playtype_ingestion --season 2026-27`: 11 requests
- `python -m src.playtype_ingestion --season 2025-26 --from-raw`: rebuild, no network

Offensive possessions per player for each NBA.com play type (isolation, transition,
pick-and-roll ball handler and roll man, post-up, spot-up, handoff, cut, off screen,
putback, misc). Raw downloads go to dated folders under `data/raw/<season>/playtypes/`
(never overwritten, with a manifest); `data/processed/playtypes_<season>.csv` has one row
per player and play type (a traded player's teams are summed). The 2026-27 tracking files
come from the existing `python -m src.tracking_ingestion --season 2026-27`.

## Player roles (not used by the app yet)

```bash
python -m src.roles
```

- `python -m src.roles`: writes data/processed/roles_2026-27.csv

Every player gets a primary and secondary **offensive role** (primary creator, offensive hub,
secondary creator, post hub, movement shooter, spot-up spacer, stretch big, roll/lob big,
slasher/cutter, connector) from how his possessions are used (play types), usage, assist
rate, catch-and-shoot threes and drives, and a **defensive activity profile** (rim protector,
point-of-attack defender, active hands, perimeter contester, mobile big, back-line helper).
**Point-of-attack defender** comes from the 2025-26 matchup data: a perimeter player whose
assignments (usage of the players he guarded) are in the top 25%, i.e. he guards the other
team's top options. **Active hands** = lots of deflections and steals on easier assignments;
it describes a player but doesn't count as filling a defensive need. The other defensive
labels describe activity, not how good a defender is. Seasons are blended by adding counts (`2025-26 + 2 x 2026-27`), so this season's weight
grows with its sample. Players with under 150 blended play-type possessions (or 300 tracking
minutes for defense) are marked "Not enough data". Rules and thresholds are in
`src/roles.py`, with the evidence for each label written out in the output.

## Role scores, 0-100 (h7a: shown in the app, not used for needs or rankings yet)

```bash
python -m src.role_scores
```

Writes `data/processed/role_scores_2026-27.csv`. The yes/no roles above miss players just
under a cutoff and anyone with a thin sample this season; these scores keep that
information. For each of 14 roles (creation, shooting, roll/stretch big, point-of-attack,
rim protection, ...): **how much of the job he does x how well**, against the players who
usually do it (bigs for rim protection, guards and wings for point-of-attack, everyone for
creation and shooting). 80+ strong, 65-79 clear, 45-64 supporting.

Three seasons are pooled, weighted 2 / 1 / 0.5 (this season, last, the one before) by
sample, and small samples are pulled toward the position average. Each player gets an
evidence label per side: Established, Provisional or Insufficient. The roster tiles show
each player's strongest roles; the pop-up shows all of them, and its percentiles now
compare a player with his position (guards / wings / bigs) by default.

2024-25 is a one-time download (about 21 requests to NBA.com), for players who barely
played last season:

```bash
python -m src.data_ingestion --season 2024-25 --skip-roster
python -m src.playtype_ingestion --season 2024-25
python -m src.tracking_ingestion --season 2024-25
python -m src.skill_ingestion --season 2024-25
python -m src.role_scores
```

## Team stats beside the needs (h7d)

```bash
python -m src.team_stats
```

Four requests to NBA.com (team advanced, four factors, shot locations for and against).
Writes `data/processed/team_stats_2026-27.csv`: what each team actually produces or
allows, with its league rank. The app shows them next to each role family ("Team:
Opponents' FG% at the rim 68.1% (27th)"). They are evidence beside the needs, never an
input to them. The command also prints how well each team stat agrees with the coverage
numbers across the 30 teams (rank correlation; +1 = fully agree). Disagreement is a
finding to look into, not a reason to change a threshold. `python -m src.team_stats
--from-raw` rebuilds from the saved download, and `python -m src.refresh --download`
fetches them with everything else.

## Backtest: the 2025-26 deadline (h7c)

```bash
python -m src.backtest_ingestion
python -m src.backtest
```

The first is a one-time download (4 requests to NBA.com): catch-and-shoot, drives, hustle
and rim-defense stats **through Feb 4, 2026**, saved apart from the app's files in
`data/processed/backtest_2025-26/`. The second runs the h7b model as it stood on
2026-12-07 on what was known the day before the deadline and compares it with the 38 real
acquisitions. It writes `report.txt` and three CSVs to the same folder. The rules
(inputs, eligible players, baselines, 1,000 shuffles) are fixed in the docstring of
`src/backtest.py`. Point-of-attack D is left out (no date-limited matchup data) and every
team is assessed at full health (no injury list from then).

**First-run result (2026-12-07):** needs and need-fit ranking did no better than chance
(5 of 38 need matches vs 5.1 in random shuffles, p = 0.62; no acquired player in the
buyer's top 25). The model was not retuned. `python -m src.backtest_explore` adds two
exploratory cuts (deals where the buyer sent picks; buyer posture) from the saved output,
written to `explore.txt`: leads, not validation.

## Needs from role coverage (h7b)

```bash
python -m src.needs --all
python -m src.needs
```

The first writes `data/processed/coverage_2026-27.csv` (every team, all seven role
families, both horizons) and `needs_2026-27.csv`; the second writes OKC's
`needs_okc_2026-27.csv` and prints its families.

Each team's **coverage** in seven role families (creation, shooting, finishing,
point-of-attack D, perimeter D, rim protection, size) is the minutes a night it gets from
players who do that job: expected minutes x availability (healthy 1, back soon 0.75, out
long-term 0; at most 240 a night, the end of the bench giving way first) x credit from the
player's role score (65+ counts fully, 45 or less not at all). A player counts once per
family, at his best role in it; the roles inside a family (spot-up vs movement shooting,
primary creation = creation 80+) are shown separately as explanations, never as needs.

Tiers, per family and horizon: **need** = bottom 25% of the league *and* below the
adequate level (written as players on the floor: a creator all game, two shooters all
game, a rim protector half the game; see `FAMILIES` in `src/coverage.py`); **weaker than
most** = bottom 40% otherwise (shown, doesn't drive rankings); **not enough data** when
more than 40% of the minutes come from players with too little data. Active hands,
connecting and rebounding describe players but are never needs. Size counts bigs plus
wings who defend like bigs (2PT contests and DRB% at the bigs' 25th percentile or above:
Draymond Green, for example).

In the target ranking, needs drive the need score; "weaker than most" families are only a
light tiebreak (a little extra for teams with needs, a small signal for teams without).

**Hand corrections** go in `data/manual/role_overrides.csv` (one row per player and role:
`player_id, player_name, role, override_type, value, reason, source, effective_date,
expiration_date, reviewed`; `override_type` is `set`, `min` or `max`). They apply when
`python -m src.role_scores` runs; the calculated score is kept next to the corrected one.

## OKC target ranking (not used by the app yet)

```bash
python -m src.targets
```

- `python -m src.targets`: prints the top 15, writes data/processed/targets_okc_2026-27.csv

Budget first, then need, then quality. Only players the availability step marks
**realistic** are ranked. Each gets a **need fit** (vacated minutes of OKC needs his roles
cover, half-credit for size alone, "until return" needs tracked separately), a **quality**
percentile (last season's PIE among 500+ minute players; unknown for rookies) and a **cost**
score (price tier and tax bill). `score` = 60% need (half now, half lasting) + 30% quality +
10% cost. Hand-set weights, every component in the output.

## Player index (data only, for the upside list)

```bash
python -m src.player_index --season 2026-27
python -m src.player_index --season 2026-27 --from-raw
```

- `python -m src.player_index --season 2026-27`: 1 request to NBA.com
- `python -m src.player_index --season 2026-27 --from-raw`: rebuild, no network

Draft year/round/pick, height, weight, position and first season for every current player
(rookies included). Raw download in a dated folder under `data/raw/2026-27/player_index/`;
`data/processed/player_index_2026-27.csv` keeps undrafted players' draft fields blank.

## Upside bets (not used by the app yet)

```bash
python -m src.upside
```

- `python -m src.upside`: prints the top 15, writes data/processed/upside_okc_2026-27.csv

A separate list from the "help now" ranking. The pool is young players (25 or under) who
are **not getting minutes on bad teams**: on a seller (win % .400 or worse) and out of the
rotation (under 15 mpg, minutes down 35%+, or no minutes). Contenders keep their young
players even if they sit, and rebuilding teams don't sell young players they're already
playing. Within that pool: 30% youth, 30% draft pedigree, 20% cheap control (seasons left at
a low salary or team option), 20% signs of talent (last season's PIE among young players),
plus a small tiebreak for the size OKC is missing. This season's rookies and top-10 picks
from the last two drafts are left out. Every component is in the output.

## The app: Trade Finder

`streamlit run app.py` opens the **Trade Finder**: OKC's budget (room under the second apron,
tax bill, tax per extra $1M, trade exceptions), needs (now vs full health), the **Help now**
ranking with price/route/salary filters, the **Upside bets** list, and a **Player detail**
view (contract, price and why, how OKC gets him, tax, minutes, roles with evidence). It only
reads the files built by the steps above; if any are missing it says which.

## Matchup context per defender (2025-26)

```bash
python -m src.matchup_features --season 2025-26
python -m src.matchup_features --season 2025-26 --check
```

- `python -m src.matchup_features --season 2025-26`: offline; needs the local pair file
- `python -m src.matchup_features --season 2025-26 --check`: rebuild and compare, write nothing

Builds `data/processed/matchup_defenders_<season>.csv` (one row per defender, committed) from the
local `matchups_<season>.csv` pair file (not committed, from Step 2b). Measures: **assignment
difficulty** as possession-weighted usage % and PIE of the players a defender guarded (kept
separate; they overlap), **points vs expected** per 100 *eligible* possessions (leave-one-out:
each opponent's scoring rate excludes the defender being evaluated), and **versatility**
(shares against guards/wings/bigs). Context measures are blank below 500 partial possessions.
Used next to tell point-of-attack defenders (who guard the other team's top options) from
players who are just active (deflections/steals on easier assignments).

## v1 fit-score model (no longer in the app)

The sections below describe the original fit-score model. Its page was removed from the
app on 2026-12-06; the code and its golden tests remain in the repo for reference.

### OKC roster view

The **OKC roster** tab ran OKC's current roster through the same model, pool and weights
as the candidates. Players with under 500 minutes in the stats season (or no stats, e.g.
rookies) are listed but not scored. On **Player detail** and **Compare** you can put a
candidate next to an OKC player. The suggested relationship (potential replacement /
complementary addition / unclear role) is a simple heuristic in `src/roster.py`, not a fact.

### How the score works

```
raw stat ─▶ shrink toward group average by sample size ─▶ percentile vs league position group
        ─▶ weighted mean within component (Shooting, Playmaking, Defense, Rebounding, Role fit)
        ─▶ weighted by your team priorities (normalized to sum to 1) ─▶ fit score 0-100
```

- **Shrinkage**: `adjusted = (value·n + group_avg·k) / (n + k)`. A player with exactly
  `k` attempts/minutes is pulled halfway to his position group's average.
- **Comparison pool**: with real data, every NBA player with ≥500 minutes, split into
  guards / wings / bigs. With the synthetic sample, only the candidates themselves.
- **Missing data**: a missing metric is skipped and its weight redistributed;
  `fit_coverage` records how much of the input was actually observed.
- **Role fit** uses TS% plus a usage-band score (100 inside 16–22% USG), an assumption
  standing in for "complements high-usage primary creators."
- **Quality** (PIE) is displayed beside the fit score, never inside it.
- **Acquisition** is classified separately as plausible / uncertain / unlikely. No CBA
  rules are checked yet, so every row is flagged *requires cap review*.

All tunable assumptions live in `src/config.py`.

## Layout

```
app.py                       Streamlit UI: the Trade Finder
src/trade_finder.py          loads/shapes the step outputs for the app
src/config.py                metric registry, weights, scenarios, thresholds
src/data_ingestion.py        NBA.com fetch (network) + transform (pure, tested)
src/build_candidates.py      joins manual research to stats; verification rules
src/data_validation.py       CSV loading + schema/range checks
src/feature_engineering.py   shrinkage, percentiles, usage-band fit
src/fit_model.py             component scores and weighted fit score
src/acquisition.py           rule-based feasibility classification
src/recommendations.py       pipeline + plain-English explanations
data/sample/                 synthetic development dataset
data/manual/                 your researched candidate list
data/raw/, data/processed/   created by the ingestion scripts
tests/                       pytest suite
```

## Known limitations

- Stats are from the last completed season, so they miss summer changes.
- Defense relies on noisy proxies (matchup FG% vs. expected, steals, blocks).
- Position groups come from NBA.com's coarse listings plus height.
- Shrinkage constants are reasoned guesses, not fitted stabilization rates.
- Salary-matching and apron rules cover the common cases only (see `src/cap_rules.py`).
