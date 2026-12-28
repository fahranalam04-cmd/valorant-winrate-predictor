# valorant-winrate-predictor

Predicts who wins a VALORANT match: at the loading screen, from the ten
players' histories, and round by round as the match is played. Explains the
loading-screen prediction in plain English on a live local dashboard.

| Prediction | Accuracy on later matches | Measured on | Runs live? |
|---|---|---|---|
| Loading screen, before round one | **53.8%** on 28,670 matches | Locked holdout, scored once | Yes |
| After 18 rounds | **81.9%** on the 27,763 matches that got that far | Validation data | Not yet |
| Averaged over every round | **72.8%** on 36,840 matches | Validation data | Not yet |
| Its surest calls, 90% or more | **95.1%** right, on 19% of rounds | Validation data | Not yet |

Matchmaking builds even teams, so the loading screen is close to a coin flip by
design. The score then carries most of the signal: on its own it reaches 81.1%
after 18 rounds, and is just as good on the surest calls. None of these matches
were used to train the model that predicts them. [How the in-match models work](#during-the-match).

> **Status: Phases 0–7 complete, with the Phase 9 backtest and write-up, plus
> in-match models that run on recorded matches.** The live dashboard runs
> against real matches, and the live path has been
> replayed end to end over 2,500 held-out ones, where it tracks the training
> path to within about one standard error
> ([docs/MODEL-CHOICE.md](docs/MODEL-CHOICE.md)). Phase 8, an LLM coaching
> layer, is not built.

![The dashboard after a match: the result, both teams side by side, and what moved the prediction](docs/images/dashboard.jpg)

**[Try the interactive demo](https://fahranalam04-cmd.github.io/valorant-winrate-predictor/)**
— the real dashboard page in your browser, with invented players. ·
**[How to read it](docs/DASHBOARD.md)**

---

## The problem

When ten players load into a match, the outcome is not a coin flip — but it is
close to one. Rank-based matchmaking exists specifically to make it close. The
question is whether the residual signal, after matchmaking has done its job, is
large enough to measure.

A naive approach compares average K/D. That fails, because K/D is mostly a
function of rank, and matchmaking already equalised rank. The signal has to come
from what matchmaking *does not* account for:

- A player who is significantly better on this specific map
- A player on an agent they perform well or badly on
- The **interaction** — someone mediocre on Ascent generally, but strong on
  Ascent specifically as Jett
- Team composition: role balance, missing controller, duelist stacks
- Party structure — a five-stack coordinates in ways five solo queuers do not
- Skill *variance* within a team, which the average hides entirely
- Recent form, and how long the current session has been running

## Approach

```
  HenrikDev API              Riot local client API
  (bulk match history)       (live: the 10 PUUIDs, agents, teams)
         |                              |
         v                              v
  +----------------+            +----------------+
  | rate-limited   |            | lockfile auth  |
  | snowball crawl |            | ws match watch |
  +----------------+            +----------------+
         |                              |
         v                              |
  +---------------------------+         |
  | temporal store            |         |
  | "what did we know about   |<--------+
  |  player X as of time T"   |
  +---------------------------+
         |
         v
  +----------------+     +------------------+     +-------------------+
  | player rating  |---->| time-gated       |---->| logistic model    |
  | opponent-adj.  |     | feature builder  |     | + attributions    |
  +----------------+     +------------------+     +-------------------+
                                                          |
                                            +-------------+-------------+
                                            v                           v
                                   +----------------+          +----------------+
                                   | live dashboard |          | LLM coach      |
                                   | localhost      |          | (Phase 8,      |
                                   |                |          |  not built)    |
                                   +----------------+          +----------------+
```

### Player rating

tracker.gg's developer program does not cover VALORANT, so Tracker Score is not
available to third-party developers. Rather than work around that, this project
builds its own rating: a composite of ACS, ADR, first-blood and first-death
rate, clutch rate, trade participation, and multi-kill rate — normalised
*within rank band and map*, then adjusted for the average rank of the opposing
team.

Checked on samples of tens of thousands of players, it is independent of rank
as designed (r = +0.008) and moderately stable across a player's history (split-half
reliability 0.54). It is **not** better than raw ACS: the two tie at predicting
a player's next game, and alone, ACS is marginally ahead at predicting match
results. An early run on a few hundred players said the rating won; it did not
survive more data. Details in [docs/MODELING.md](docs/MODELING.md).

### Avoiding the obvious trap

Match data is a time series, and the failure mode for this kind of project is
leakage — computing a feature from information that did not exist when the match
started. It inflates results, which is exactly why it goes uncaught.

Countermeasures, enforced in tests rather than by discipline:

- Every feature is derived only from rows with a strictly earlier timestamp,
  through a single temporal query layer
- Time-ordered train/validation/test splits; no random k-fold
- Empirical-Bayes shrinkage on every rate feature, so a 3-game sample at 100%
  does not read as a 100% player
- A shuffled-target check: retrain on shuffled labels and assert AUC collapses
  to 0.5

## Results

The table below is the shipped model's own development test slice, written by
the training run. Quote the locked-holdout figures in the next section
instead: 53.8% accuracy, AUC 0.5534, log loss 0.6892.

<!-- results:start -->
Measured on a held-out, time-ordered test set of **38,256 matches** never touched during training or tuning. 66,999 training matches; 55 features.

| Model | Log loss | AUC | Accuracy |
|---|---|---|---|
| Logistic + margin blend | 0.6875 | 0.559 | 54.2% |
| Margin regression | 0.6876 | 0.559 | 54.2% |
| **Logistic regression (55 features)** | **0.6878** | 0.559 | **54.2% ± 0.5%** |
| Gradient boosting | 0.6879 | 0.558 | 54.1% |
| Player rating alone (1 feature) | 0.6917 | 0.530 | 52.0% |
| Best player's rank (1 feature) | 0.6926 | 0.517 | 51.2% |
| Coin flip | 0.6931 | 0.500 | 50.3% |
| Average rank — *the baseline to beat* | 0.6933 | 0.500 | 50.3% |

**Bold is the shipped model.** Logistic regression (55 features) is not the lowest log loss. It ships because a model must give the same answer when the two teams are swapped, and it is the only trained model here that passed that test. On the validation slice, where the choice is made, 5 others score slightly better, all within one standard error (0.0007).

**Leakage check: 25 independent label shuffles, mean AUC 0.5012 ± 0.0070, 0 of 25 above the 0.55 alarm threshold.** One draw is not a test — a single shuffle has a standard deviation near 0.007, so any one of them can land anywhere and mean nothing.

Split by how many of the ten players had prior history: **5-6** 0.545, **7-8** 0.549, **9-10** 0.565. Rising with coverage, as expected.
<!-- results:end -->

### Confirmed on a locked holdout

The shipped model is the logistic regression on feature set `v1+rank` (55
features: the original 52, plus each team's average rank movement over its
players' last 5 and last 20 matches and its average distance below peak rank).
It was trained on matches before 5 November 2026 (`TRAIN_END` 1793836800) and
promoted on 2026-12-19. Before it
shipped it passed the acceptance gate on validation and was then scored once on
a locked confirmation set: **28,670 matches over 11
days**, paired against the same model without the rank features (retrained
through the same date). Nothing was trained or tuned on that set. Matches
from those dates were looked at twice before it was locked, in one diagnostic and
one data-format check, and the [ledger](reports/holdout_ledger.jsonl) records both.

| | Log loss | AUC | Accuracy |
|---|---|---|---|
| **Rank model (shipped)** | **0.6892** | **0.5534** | **53.8%** |
| Without the rank features | 0.6902 | 0.5459 | 53.0% |

The paired log-loss gain is +0.00104 against a day-clustered standard error
of 0.00028, which clears the pre-registered bar of two standard errors. That
makes it a real improvement, and a small one. It is close to the ceiling that
matchmaking leaves, because matchmaking already balances the teams. Eleven days
is fewer than the gate's 21, so treat those standard errors as rough. The
headline test is still the prospective set, which has not been scored. The
full record is in [reports/holdout_preregistration.md](reports/holdout_preregistration.md)
(Result section).

Why the linear model rather than the gradient booster, and what else was tried
and rejected — Bradley-Terry player strength, symmetric augmentation, the
coverage threshold — is in [docs/MODEL-CHOICE.md](docs/MODEL-CHOICE.md), with
every null result recorded rather than quietly dropped. It also has **AUC,
PR-AUC, precision, recall and F1 for every model**, including each one tried
and rejected, and what each model actually does.

### During the match

Two models predict from inside the match. Both passed a pre-registered
acceptance gate on their first attempt, judged on 36,840 validation matches
played after the 84,228 they were trained on.

| Model | Predicts | AUC | Simplest fair baseline |
|---|---|---|---|
| Match winner (logistic, MA-2) | Who wins the match, at the start of each round | **0.814** | 0.811 (score, side, map and pre-match odds) |
| Round winner (LightGBM, MB-2) | Who wins the round, every ten seconds | **0.819** | 0.798 (players alive, spike state, time) |

Accuracy of the match-winner model by the number of rounds already played:

| Rounds played | Model | Score alone | Matches |
|---|---|---|---|
| 0 | 53.1% | 50.1% | 36,840 |
| 6 | 70.0% | 69.3% | 36,557 |
| 12 | 76.6% | 76.4% | 36,058 |
| **18** | **81.9%** | 81.1% | 27,763 |
| 22 | 76.5% | 74.5% | 12,589 |

It peaks and then falls because lopsided matches have ended by then, and the
ones still going are close. When the model is at least 80% sure, which is 37% of
rounds, it is right 90% of the time; the score alone manages the same there. The
odds in the first row come from the loading-screen model, which the score alone
does not have. The model's percentages are also slightly less well calibrated than
the baseline's (error 0.0078 against 0.0026), within what the gate allows. So
the honest summary is that the score does most of the work and the model adds a
small, repeatable edge, mostly in close games.

These are validation results on development data. The sealed in-match test set
has not been opened. The accuracy figures are in
[reports/inmatch_accuracy.json](reports/inmatch_accuracy.json), written by
`tools/inmatch_accuracy.py` from the full match data, which is not in this
repository; the verdicts are in
[reports/inmatch_gate_ledger.jsonl](reports/inmatch_gate_ledger.jsonl) and the
method in [docs/INMATCH.md](docs/INMATCH.md).

Both models read economy and kill data that the game client does not show
during a match, so they run on recorded matches only. A third model (ML-1)
needs nothing but the running score. It is built into the dashboard and
switched off until it passes the same gate.

### It beats rank where rank tells you nothing

*Measured in September 2026 on an earlier model, 52 features and 10,304 test
matches. Not yet repeated for the shipped one.*

The honest test is the subset where both teams have the same average rank —
within half a tier, where matchmaking did its job and anything left is genuine
residual rather than rank in disguise. On those 4,132 test matches:

| Model | Log loss | AUC | Accuracy |
|---|---|---|---|
| **Logistic regression (September model)** | **0.6859** | **0.568** | **54.6% ± 1.5%** |
| Coin flip | 0.6931 | 0.500 | 50.6% |
| Average rank | 0.6932 | 0.493 | 49.4% |

Rank scores AUC 0.493 there — by construction, it has nothing left to say. The
model still reaches 0.568, and the accuracy interval excludes 50%. So the
features are contributing signal beyond rank, not rediscovering it.
Regenerate with `python -m valwr.model.analyze`.

### How far to trust a percentage

![Calibration of the shipped model on 38,256 held-out matches](reports/reliability.png)

Each point is a tenth of the shipped model's test matches, grouped by predicted
probability. Its percentages are close to what happened: off by 0.8 points on
average (expected calibration error 0.0085), and by 1.3 on the locked
confirmation set (0.0127). It is slightly too sure of itself at both ends: its
top tenth averaged 61.1% and won 59.2%, and its bottom tenth averaged 38.8% and
won 40.0%.

Those are also its boldest calls. It rarely goes far from 50%, which is what
games set up by a working matchmaker should look like.

### What the model relies on

*Measured on the previous shipped model: 52 features, 10,063 test matches.*

![Rise in held-out log loss when each feature family is shuffled](reports/importance.png)

Each bar shuffles one family of features — for ACS, the team's mean, best,
worst and spread together — and measures how much worse the predictions get.
Families rather than single features, because related features overlap: the
model splits credit between near-duplicates, and its raw coefficients even
give the player rating a negative weight beside ACS.

Combat performance dominates: ACS, then the player rating and damage per round.
Recent win rate comes next, and it points the counter-intuitive way. Holding
everything else fixed, a team on a hot streak is slightly *less* likely to win,
consistent with matchmaking lifting a streaking player's hidden rating above
their visible rank.

Two things this project set out to find barely register. **Map- and
agent-specific history ranks near the bottom of all 34 families**, and overall
win rate carries nothing at all. Few players have enough games on one map or
agent to say anything: only 1.6% of competitive player-matches come with six or
more prior games on that map. The idea was sound; the data per player is too thin.

### The bug that was hiding all of this

An earlier version of this README reported 53.4% accuracy, AUC 0.549, and
concluded that a 52-feature pipeline was statistically indistinguishable from a
single feature — and that on equal-rank matches nothing beat a coin flip.

That was true, and it was caused by a bug. **The player rating had no
shrinkage.** Every rate feature was carefully shrunk toward a prior, because a
3-game sample at 100% is not a 100% player. The rating itself was not — and
**62% of players in this dataset have exactly one prior match**, so a rating
averaged over a single game was being trusted exactly as much as one averaged
over fifty. The signal was there the whole time, buried under small-sample
noise in the project's most important feature.

Fixing it, measured on the same data before and after (a snapshot from the day
of the fix — the live figures above move as the crawl grows):

| | Before | After |
|---|---|---|
| Log loss | 0.6897 | 0.6857 |
| AUC | 0.549 | 0.568 |
| Accuracy | 53.4% | 55.2% |
| Equal-rank AUC | ~0.53 | 0.560 |

The log-loss standard error is 0.0020, so a 0.0040 gain is two standard errors
— a real improvement rather than a lucky run. It also separated models that had
been tied: the full feature set now clearly beats the single-feature baseline,
where before they were level.

The lesson is not "we found a bug". It is that **the failure looked exactly
like an honest negative result** — plausible numbers, a clean leakage check,
and a tidy story about matchmaking being too good. It survived several rounds
of review, including my own writing it up as a finding.

## Setup

Python 3.11+, and a [HenrikDev API key](https://api.henrikdev.xyz/dashboard/)
(free, generated through their Discord). Node is optional and only used to run
the dashboard page's own tests.

```bash
git clone https://github.com/fahranalam04-cmd/valorant-winrate-predictor
cd valorant-winrate-predictor
python -m venv .venv && .venv/Scripts/activate      # source .venv/bin/activate on POSIX
pip install -e .
cp .env.example .env                                 # then fill in HENRIK_API_KEY
python -m valwr.check                                # smoke test: key, network, schema
```

Two optional settings in `.env` move the heavy parts elsewhere.
`DATABASE_PATH` puts the database anywhere -- a second drive, say; it reached
10 GB by 78,000 matches. `MODELS_PATH` does the same for the trained models,
which default to `models/`. Both may be absolute or relative to the repository.

### Collect a dataset

Mine held 215,255 matches and 2,152,500 player records on 27 December 2026. It
stays on my machine; only the code that collects it is here.

Nothing works without match history, and there is no shipped database — it
holds other players' statistics and is not redistributable. You build your own.

```bash
python -m valwr.collect.seed --self          # seed the frontier from your own account
crawl.bat                                    # supervised crawl; Ctrl+C to stop
```

The crawler snowballs outward from your seed: it fetches a player's recent
matches, stores all ten players from each, and queues the ones it has not seen.
It self-limits to the API's 30 requests a minute and collects roughly 1,400
matches an hour. **A few hours gets you a usable model; overnight gets a good
one**, once the training dates are moved (see Train). Progress is logged to `data/crawl.log`. It pauses itself while
VALORANT is running, so the dashboard has the whole API quota for your lobbies,
and picks up again when you close the game.

On Windows, register `watchdog.bat` with Task Scheduler if you want it to
survive closing the window. One default matters: Task Scheduler stops a task
after three days unless you tell it not to.

### Train

**First, move the dates.** Training uses fixed dates so that my locked test
matches stay locked: it ignores every match from 7 December 2026 on. A new
database is mostly newer than that, and training will stop with "too few to
split". Set `TRAIN_END`, `VAL_END` and `HOLDOUT_START` in
`valwr/model/holdout.py` to suit the matches you collected.

```bash
python tools/rebuild.py                      # everything below, in order, or none of it
python tools/improve.py                      # what your own recorded matches say, and what to fix
```

`rebuild.py` runs the steps that depend on one another -- train, the
README charts, both player-score indexes and their measured hit rates (the
dashboard's at the 3,000 teams `docs/SCORE-SPEC.md` quotes), the sandbox
exports, and the metrics tables -- stopping at the first that fails. It refuses
to overwrite a model that was promoted through the gate, unless told to. The
models are backed up first and put back on a failure, so the dashboard never
runs a new model against an old index. It ends by writing
`reports/model_manifest.json` and running the audit.

`train` fits ten candidates, keeps those that give the same answer when the
teams are swapped, picks the simplest that ties for best, and writes
`models/model.joblib` plus a full report to `reports/results.json`. The README
results block above is generated from that file, so it cannot drift.

`models/` is not committed, so the manifest is what says which models the
documented numbers came from: a fingerprint of each file, what it was fitted
on and how it measured, and the commit, database and library versions it was
built from. `dashboard.bat` notes when the models on disk are not the ones it
describes, and `tools/audit.py` checks the reports and docs against it.
`python -m valwr.model.manifest` describes whatever is on disk now.

### Run it

```bash
python tools/fetch_agent_art.py    # agent portraits and map splashes, once (~11 MB)

dashboard.bat                      # live view, localhost only
phone.bat                          # same, readable from a phone on your wifi
python -m valwr.dash --demo        # invented match, to see the page without playing
python -m valwr.dash --demo pregame  # the same, in agent select
python -m valwr.dash --match <id>  # replay a finished game as it would have looked
```

The live view needs VALORANT running on the same machine — it reads the local
client API to learn who is in your lobby. `dashboard.bat` runs a preflight check
first and tells you in plain language if anything is missing.

![A walkthrough of the dashboard](docs/images/dashboard-walkthrough.webp)

Every match also has a page of its own, linked from the live view -- nothing
pops up -- which keeps that lobby as it was predicted and fills in the result a few minutes after the game ends
([what that looks like](docs/images/dashboard-result.jpg)): won or lost, the
final score, whether the call was right, and then a block for every player --
where the 0-100 score ranked them against where they finished, and their career
damage per round, K/D and headshot rate from before the match against what
they did in it.
`/results` scores every match it has recorded, with the interval around each
figure.

What is on the page, and what each number means, is in
[docs/DASHBOARD.md](docs/DASHBOARD.md). In short: both teams' odds and what is
moving them; all ten players by team with rank, party, a 0–100 score scored
against others on the same role, damage per round, K/D,
last-20 K/D and headshot rate, competitive games only; and a card per player
with their record, form and history on this map.

In agent select the page gives the screen to your own team instead, all five
on screen at once without scrolling: the 0-100 rating, last-20 K/D/A
per game, K/D, headshot rate, damage per round and win rate, the agents they
play on this map, their last competitive game, and a badge for anyone on a
run of three or more this session -- with your own best
agents, by how well you play them, in the side panel. Anyone already in the
database appears the moment agent select starts -- the game announces it,
and the page listens -- and the rest fill in as their lookups land, teammates
first. When the match loads, the same tab becomes the scoreboard.

![Agent select: your team as cards](docs/images/dashboard-agent-select.jpg)

The interactive demo is rebuilt with `python tools/build_pages_demo.py`, and
these images with `python tools/capture_dashboard.py`
(`pip install -e ".[images]"`).

### Backups

```bash
backup.bat                         # or: python -m valwr.store.backup
```

A full copy goes to `%USERPROFILE%\valwr-backups` (the last two are kept) and,
when OneDrive is present, a slim one -- every match, player and prediction,
without the raw API responses -- to `OneDrive\valwr-backups` (the last four).
Each copy is checked with SQLite's `quick_check` and its row counts before
older ones are pruned, and the full copy is taken while the crawler and
dashboard keep running. A weekly scheduled task, "valwr weekly backup", runs
the same thing windowless and waits for VALORANT to close first; its log is
`valwr-backups\backup.log`. Remove it with
`Unregister-ScheduledTask -TaskName "valwr weekly backup"` in PowerShell.

To restore, stop the dashboard and the crawler, then copy a backup over the
file `DATABASE_PATH` names. A slim copy restores everything except the raw
responses, which are only needed to re-parse old matches.

### Tests

```bash
pip install -e ".[dev]"
pytest -q                          # 1,399 tests; needs no .env, model or database
python tools/audit.py              # re-derives documented claims, reports drift
```

The audit is worth running after any retrain: it catches figures in the docs
that the new numbers have made stale, artefacts older than the model they
describe, and constants that have drifted apart.

## Scope and limitations

- **NA / PC / competitive queue only.** Regional metas differ enough that a
  model trained on one does not transfer cleanly.
- **The live dashboard predicts at the loading screen.** The in-match models
  run on recorded matches; the live one is off until it passes its gate.
- **The live component only works on the machine running the game**, since it
  reads the local client API.
- **Player data is not redistributed.** The collected database stays local and
  is not committed. Every published image and the demo use invented players.
- **No coaching layer.** Phase 8 was planned and deliberately not built; see
  [docs/ROADMAP.md](docs/ROADMAP.md).

## Documentation

| | |
|---|---|
| [DASHBOARD.md](docs/DASHBOARD.md) | Every element of the live page, and where its numbers come from |
| [MODEL-CHOICE.md](docs/MODEL-CHOICE.md) | Every model and experiment, every metric, and why logistic regression ships |
| [MODELING.md](docs/MODELING.md) | The prediction problem, features, leakage traps and validation protocol |
| [INMATCH.md](docs/INMATCH.md) | The in-match models, and the gate that judges them |
| [FAILURES.md](docs/FAILURES.md) | Every past failure, and the check that now guards against it |
| [DATA.md](docs/DATA.md) | The database, the temporal store, and sampling |
| [API-NOTES.md](docs/API-NOTES.md) | HenrikDev, valorant-api.com and the local client, as verified |
| [SANDBOX.md](docs/SANDBOX.md) | Synthetic scenarios that probe the model's behaviour |
| [ROADMAP.md](docs/ROADMAP.md) | The ten phases as planned, and what was built |
| [ETHICS-AND-TOS.md](docs/ETHICS-AND-TOS.md) | Ban safety, other players' data, attribution |
| [SECURITY.md](SECURITY.md) | What is exposed, how it is contained, reporting a vulnerability |

## Ethics and Terms of Service

The local client integration is strictly read-only — it reads match state and
never writes, never automates agent selection, and never touches process memory.
See [docs/ETHICS-AND-TOS.md](docs/ETHICS-AND-TOS.md), and
[SECURITY.md](SECURITY.md) for what each part of the project exposes, how it is
contained, and how to report a vulnerability.

Not affiliated with or endorsed by Riot Games.

## Licence

MIT
