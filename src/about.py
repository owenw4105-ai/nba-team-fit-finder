"""Text for the app's "How it works" page (h6). Plain markdown, kept here so it's easy to
edit and test. Numbers quoted here come from the project's own checks (see README)."""

ABOUT = """
### What this is
A trade-deadline market map for every NBA team. Pick a team and it shows who that team
could **realistically** get before the deadline, what it would cost, and how the deal could
be built under the salary-cap rules. It's a rules-based tool: every number on a card has
its reason next to it.

### How a team's targets are picked
1. **Budget.** The team's payroll against the tax line and the aprons, its trade
   exceptions, roster spots, and which of its own players it can trade (core players are
   off the table; a few are "prefer to keep").
2. **Needs.** Every player gets 0-100 role scores (creation, shooting, rim protection and
   so on: how much of the job he does times how well, over three seasons). A team's
   coverage in each of seven role families is the minutes a night it gets from players
   who do that job, with injured players' minutes taken out. A **need** is a family where
   the team is in the league's bottom quarter *and* below an adequate level (for example
   a rim protector for half the game, two shooters on the floor all game).
3. **Realistic.** A player counts only if he can be traded now, his team would plausibly
   move him, the price isn't a real asset, and there's a legal way to take his salary in
   (matching salaries, a trade exception, or a two-way slot). This season's rookies and
   recent top-10 picks on good teams are treated as unlikely.
4. **Ranked.** 60% need fit (how much of the coverage gap the player closes in the
   minutes he'd likely play), 30% quality (role skill percentile and PIE), 10% cost and
   availability. The sliders on the Targets page change these weights.

### How deals are built
Packages follow the shapes real deadline deals took. At the 2025-26 deadline the side
that paid gave nothing or cash in 43% of deals, one second-round pick in 30%, two or more
seconds in 13%, and a first in 13%. So most suggestions add no pick or a second, and a
first only when the price calls for it. Each card is labelled Conventional, Aggressive or
Stretch.

### What I tested and dropped
- **Pricing from similar past trades** didn't work: on 50 acquisitions from the 2025-26
  deadline its rank correlation with the real price was about 0.25, and it missed by more
  than just guessing the typical price.
- **Modeling what selling teams want** (expiring deals, young players) showed no clear
  pattern in last deadline's trades.

Both are recorded rather than hidden; the deal-shape approach replaced them.

### Worth knowing
- **Demand is concentrated.** Many teams need a cheap rim protector, so the same few bigs
  appear on lots of lists. Cards say how many other teams have a player in their top 10;
  the "Most in demand" list shows the leaders.
- **Not modeled:** trade bonuses, base-year compensation, three-team trades, and what any
  front office privately wants.
- **Predictions are frozen in January and scored after the Feb 11, 2027 deadline.**

### Data
Salaries, trade exceptions and future draft picks from Spotrac; stats and standings from
NBA.com; injuries from ESPN. Data as of **{as_of}**. Built by Owen Williams as a personal,
non-commercial project; not affiliated with the NBA or any team.
"""


def about_text(as_of: str) -> str:
    return ABOUT.format(as_of=as_of)
