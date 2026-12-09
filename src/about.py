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
   Each team is labelled **contender**, **middle** or **seller** from how far it is from
   the play-in line, its point differential and whether it pays the tax (a tax-paying team
   isn't selling in December); a few labels are set by hand when the news says otherwise.
   Contenders keep their rotation players unless the deal is a bigger one. Sellers make
   their core players 30 and older available (at the 2025-26 deadline sellers moved 3 of
   8 such players and none of 18 younger ones).
3. **Realistic.** A player counts only if he can be traded now, his team would plausibly
   move him, the price isn't a real asset, and there's a way to take his salary in that
   passes the cap checks built into this tool (matching salaries, a trade exception, or a
   two-way slot) for **both** teams. This season's rookies and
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

Among the packages that pass those checks, the builder avoids ones that leave the buyer thinner somewhere
else: it subtracts what the outgoing players cover (at the minutes they actually play),
adds what the new player brings, and prefers packages where no role family drops a tier.
Cards say who **leaves** and what he covers, including standout skills like offensive
rebounding that aren't a need on their own, and warn when every option without a keeper
still opens a thin spot.

A team with a full roster (15) has to open a spot. If an end-of-bench player can go (under
10 minutes a night, on a non-guaranteed or about-minimum deal, not a recent first-round
pick), the card names him: *waive B. Thornton*. His salary stays on the books, and the
card says so. If nobody like that is on the roster, the builder sends a player out in the
deal instead.

Packages send at most **two players** for one: at the 2025-26 deadline 39 of 54 trade sides
sent one player and 11 sent two; the only bigger ones were star trades. The other team has
to fit the extra player too (an open spot, or someone at the end of its bench to waive);
packages it can't fit rank lower and are flagged.

### What happens to the minutes
Every part of the app uses one rotation per team: each player's minutes per game, fitted
to 240 (the top five keep theirs; every bench player gives up the same number of minutes,
since per-game minutes add up to more than 240 when players miss games). The thin spots,
the rankings and the trade views all start from it. After a deal, players leaving drop
out, a new player starts at his minutes on his old team, and the rotation, new players
included, gives up or picks up minutes, same position first, nobody raised above 34 or
more than 8 over his own. It's an estimate, not a coaching prediction. (The 2025-26
backtest keeps the older minutes rule it was run with, so its result stays as published.)

### Big swings and "Could sell"
The main lists only hold players a team could get cheaply. Sellers' core players aged 26
and older (big contract or top-3 minutes) get their own lists: **Big swings** on a buyer's
Targets page (those who cover a thin spot there and pass the cap checks, with up to
four players going out) and **Could sell** on the seller's Team page (which buyers each
one fits). 30 and older are marked "could be moved", 26-29 "hard to pry loose", following
what sellers did at the 2025-26 deadline. Those are the model's assumptions, not reported
availability. The price is a real asset, firsts or young players;
the app doesn't guess how many, but lists the buyer's tradable firsts that are likely to
convey. Star deals can send up to four players. When a full seller can't fit them, the
builder tries adding the fewest players coming back (non-core, fewest minutes first) and
re-checks salary, aprons and both rosters; it's labelled an expanded star package. Most
still fail, usually because the buyer's salary matching has no room for even a minimum
contract coming back, and those stay flagged.

### How the needs were tested
I ran the needs model, frozen, on what was known the day before the 2025-26 deadline
(stats through Feb 4, 2026; rules and random seed fixed before the run) and compared it
with the 38 real acquisitions:
- **Did the player fill one of the buyer's needs?** 5 of 38, against 5.1 when the same
  players are shuffled among the same buyers 1,000 times (p = 0.62).
- **Did the acquired player rank high on the buyer's target list?** No: none in the top
  25 of about 350, about the same as ranking by PIE alone or by chance.

So the needs here describe **where a rotation is thin**, not who a team will trade for.
Real trades also turn on salary matching, assets and what happens to be available. The
model was not retuned after seeing this result. (Limits of the test: 38 trades, every team
assumed healthy, point-of-attack defense left out for lack of date-limited data.)

A second check compared each family with real team stats this season (for example rim
protection against opponents' FG% at the rim). Rim protection and shooting line up with
them; finishing and creation don't, so those two are marked **lower confidence** next to
point-of-attack and perimeter defense. That's a label only: the needs didn't change.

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
- **Not modeled:** trade bonuses, base-year compensation, cash in trades, three-team trades,
  and what any front office privately wants. So a package **passes the cap checks built
  into this tool**; that isn't a guarantee the league would approve it. Packages that leave
  a team above 15 players because Spotrac already lists more than 15 (Houston, Phoenix and
  Memphis in December 2026) are marked unverified. Firsts whose Stepien status depends on
  how protections fall aren't offered until checked by hand.
- **Predictions are frozen in January and scored after the Feb 11, 2027 deadline**, with
  the same rules as the 2025-26 test above.

### Data
Salaries, trade exceptions and future draft picks from Spotrac; stats and standings from
NBA.com; injuries from ESPN. Data as of **{as_of}**. Built by Owen Williams as a personal,
non-commercial project; not affiliated with the NBA or any team.
"""


def about_text(as_of: str) -> str:
    return ABOUT.format(as_of=as_of)
