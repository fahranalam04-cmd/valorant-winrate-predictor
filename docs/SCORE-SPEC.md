# The 0-100 player score: specification

Status: **shipped.** The live view scores players this way; the previous single
formula in `valwr/rating/potential.py` still provides the rest of the card
(career, form, this map, freshness, the above-rank flag).

It first shipped having **failed the criteria in section 10**: 27.7% against
the old score's 29.7%, and worse on the three roles it was built for. That was
a deliberate call -- the score is meant to say what each role is trying to do,
and one match is 84% noise, so the ranking it gives up is small and the thing
it buys is a number that means the same for a Sage as for a Jett. The
measurement stays in this document rather than being quietly dropped.

The tables were replaced on **26 September 2026**, after patch 13.06 (below).
The replacements score **30.0% against the old score's 29.8%** on 3,000 teams,
which passes criterion 1 for the first time. Criterion 2 still fails: within a
role, the old single formula still orders players better. Remeasured after the
October retrain on newer teams, they score **28.8% against 29.8%** -- and the
September tables score the same 28.8% there, so the drop is the newer period,
not the refit (see the end of section 4). After the November retrain, the
first with Hush in the data, they score **29.0% against 29.4%**. On the
larger test period of 19 November, with paired error bars for the first time,
**28.1% against 29.4%** (1.7 standard errors), and the per-role score orders
Sentinels and Initiators measurably worse than the old formula -- see the end
of section 10.

---

## What patch 13.06 changed, and what was measured on the day

VALORANT removed ACS on **22 September 2026**. It is replaced by **Performance
Score**, a 0-500 per-match number, and MVP and scoreboard position are decided
by it. Riot describes it only as measuring "more than just damage and kills";
community reporting adds that it folds in damage, kills, ability usage, trades,
and spike plants and defuses.

Three things were measured before any of this was rewritten:

1. **The API still returns the old `score` field, unchanged.** Matches from the
   22nd and 23rd carry the same distribution as before the patch -- mean around
   210 per round, median around 205. The crawl and the win model were never
   broken; what changed is what the game displays.
2. **No public API exposes Performance Score.** Live responses on the 23rd
   carried only `assists, bodyshots, damage, deaths, headshots, kills,
   legshots, score`. HenrikDev's newest match endpoint is v4 -- the one already
   in use -- and no release note mentions PS. It cannot be ingested.
3. **What PS counts is recoverable.** Damage, kills, assists and ability casts
   were already stored. Plants and defuses were not, but they sit in the raw
   round data with the acting player named: 62% of rounds have a plant, 18% a
   defuse. They are now derived in `rating/components.py` and backfilled.

What follows from that:

- **Combat score stays, out of sight.** It is still delivered and still the most
  predictive column available, so it remains an input to the win model. It is
  no longer shown anywhere, because the game no longer has it. If Riot stops
  populating the field, the win model loses four of its 52 features and will
  need a retrain -- worth watching for.
- **The card shows damage per round** where it showed combat score, and the map
  term is a damage delta rather than a combat-score one. The two correlate
  0.98, so the term means what it always did.
- **"Played best" is the game's own Performance Score where the client has
  given it, and the ten-part match rating otherwise** -- one definition, in the
  comparison table, the recorded pick and the scorecard alike
  (`outcomes.played_best_values`), and never a mix of the two within one
  lobby. This also settles a contradiction this document already carried:
  section "One inconsistency to fix" flagged that `live/review.py` judged it
  by ACS while the validation harness did not.
- **The real Performance Score is read, never invented.** The local client
  exposes it: `pd/match-details` carries it for every player under a scrambled
  field name, `scores.TempValueF`, with decimals (215.10 for a screen that says
  215). Which field it is was settled against the End of Game screen rather
  than guessed -- the guess, the one that topped out at exactly 500, was
  wrong. It is collected after each match you play while the game is open, so
  it covers your lobbies only; the 0-100 is built from history the API holds
  and stays a separate thing. See `valwr/live/client_scores.py`.
- **The role tables no longer use combat score.** They spent 11-23% on it and
  11-20% on ability casts. Candidates that spend it on what Performance Score
  counts instead were written into `tools/ablate_role_score.py` and measured
  once plants and defuses were backfilled for every stored match. The rule was
  set before the run: an ACS-free table ships if it is at least as good as the
  shipped one, within noise. The best of them beat the shipped tables in every
  sample measured -- top-1, 3,000 teams each, noise +/-0.7:

  | sample | tables with ACS | **without ACS** | tables with *more* ACS |
  |---|---|---|---|
  | 1 | 27.9% | **28.3%** | 29.6% |
  | 2 | 27.4% | **28.4%** | 28.7% |
  | 3 | 27.6% | **29.2%** | 29.7% |
  | 42 | 28.5% | **29.4%** | 30.5% |

  The last column is the "evidence-led" candidate, which leans on combat score
  at 27-30%. It ranks about a point higher again: combat score is still the
  most predictive stat stored. It is not what the game shows any more, so it
  is not what this score is built from. Section 4 has the tables that shipped.

---

The current score is one formula for everybody: four components
(`acs` 45%, `rating` 25%, `kd` 15%, `map_edge` 15%), z-scored against the whole
training population, combined, and mapped to a percentile. Two things are wrong
with it. It treats a Sage and a Jett as the same kind of player, and it is
effectively one number wearing three hats -- ACS, the composite rating and K/D
correlate 0.78 to 0.89 with each other, and ACS alone ranks a lobby as well as
all four together.

This replaces it with **four formulas, one per role**, each built from stats
chosen for what that role is actually trying to do.

---

## 1. What the score means

A player's score is their **percentile among players of the same role**.

> 82 means: played better than 82% of the Sentinels in the training
> population.

A Sentinel's 82 and a Duelist's 82 therefore mean the same thing, which the
current score cannot claim. Roles sit at genuinely different levels -- Duelists
average 226 ACS against an Initiator's 197 -- and pooling them means the
scoreboard rewards picking a Duelist.

Rank is handled one step earlier (section 3), so the percentile is taken across
all rank bands pooled. Every input has already had rank removed by then.

---

## 2. The inputs

All of these are already stored for every player in every match, at 100%
coverage, except ability casts (section 7).

| input | definition |
|---|---|
| **ACS** | combat score ÷ rounds played -- weighted by no role since 13.06, still measured |
| **ADR** | damage dealt ÷ rounds played |
| **K/D** | total kills ÷ total deaths |
| **(K+A)/D** | (total kills + total assists) ÷ total deaths |
| **Assists** | assists ÷ rounds played |
| **KAST** | rounds with a kill, assist, survival or a traded death, ÷ rounds |
| **First bloods** | first kills of a round ÷ rounds played |
| **First deaths** | first deaths of a round ÷ rounds played |
| **HS%** | headshots ÷ (headshots + bodyshots + legshots) |
| **Abilities** | ability casts ÷ rounds played, all four slots summed |
| **Trades** | kills that trade a teammate's death ÷ rounds played |
| **Plants** | spike plants ÷ rounds played |
| **Defuses** | spike defuses ÷ rounds played |

Note that HS% is a share of *hits*, not of shots fired. Misses are not in the
data, so this is not an accuracy measure and never can be.

Each is computed over a player's history **strictly before the match starts**.
That rule is enforced by `store/temporal.py` and is not negotiable: a score
shown on the loading screen cannot use the match it is predicting.

---

## 3. What each input is compared against

Every input is turned into a **z-score against players in the same rank band**:
how many standard deviations above or below that band the player sits. So 250
ACS in Iron and 250 ACS in Immortal do not score the same.

Rank bands are the nine already used by `rating/normalize.py`, with the usual
hierarchical shrinkage (global -> band), so a thin band borrows from the
overall population rather than trusting four observations.

Two consequences worth being explicit about, because they look like bugs
otherwise:

- **The comparison group is everyone in the band, not everyone in the role.** A
  Sentinel will have a systematically negative ACS z-score, because Sentinels
  score less than Duelists. That is fine: the percentile in section 1 is taken
  within the role, so a level difference shared by every Sentinel cancels out.
- **Abilities are the exception.** They are z-scored against *the same agent*,
  never the band (section 7).

---

## 4. The weights

Each role's score is a weighted sum of z-scores. Weights are percentages of the
total absolute weight, so a negative weight still consumes its share.

No role scores combat score: patch 13.06 took it off the game's scoreboard.
Each table spends that weight on what Performance Score counts -- trades and
the spike -- and ability casts sit at 3%, about what they were measured to be
worth (section 7). How the tables were chosen is at the top of this document.

### Duelist

| part | weight |
|---|---|
| ADR | 28% |
| K/D | 23% |
| KAST | 15% |
| Trades | 11% |
| First bloods | 10% |
| HS% | 6% |
| Abilities | 3% |
| Plants | 3% |
| Defuses | 1% |
| *(map edge)* | *see section 6* |

Assists are **not** counted for Duelists.

### Controller

| part | weight |
|---|---|
| K/D | 23% |
| ADR | 21% |
| KAST | 21% |
| Assists | 16% |
| Trades | 8% |
| HS% | 6% |
| Abilities | 3% |
| Plants | 1% |
| Defuses | 1% |

### Initiator

| part | weight |
|---|---|
| ADR | 26% |
| (K+A)/D | 26% |
| KAST | 24% |
| Trades | 9% |
| HS% | 7% |
| Plants | 4% |
| Abilities | 3% |
| Defuses | 1% |

### Sentinel

| part | weight |
|---|---|
| (K+A)/D | 25% |
| KAST | 22% |
| ADR | 18% |
| Trades | 9% |
| Defuses | 8% |
| HS% | 7% |
| Plants | 6% |
| Abilities | 3% |
| **First deaths** | **−2%** |

First deaths are negative: dying first repeatedly is the opposite of holding a
site. Defusing is weighted highest here of any role, for the same reason.

### Two deliberate choices that look like mistakes

**Damage is one dial, turned to a different height per role.** Before 13.06
this dial was ACS and ADR together, which correlate 0.98. It is ADR alone now,
and how far it is turned up is the clearest statement each table makes:

| role | ADR |
|---|---|
| Duelist | 28% -- damage is meant to lead for this role |
| Initiator | 26% |
| Controller | 21% |
| Sentinel | 18% -- lowest; its weight went to holding and retaking sites |

The support roles were originally drafted with ACS leading, at 22-24%. That was
wrong for the same reason the whole spec exists: it scored a Controller on the
thing a Duelist is for. Before 13.06 the Controller sat lowest on this dial;
the measured replacement puts the Sentinel there instead, with the difference
spent on defuses.

**Controllers count K/D and assists separately; Initiators and Sentinels fold
assists into (K+A)/D.** So two players with identical stats on different roles
are scored through different shapes, not just different weights. This is as
specified.

---

## 5. Which formula a player gets

The formula follows **the agent they are playing in this match**, since that is
what the live client tells us before the match starts.

**Per-agent exceptions.** Role weights are the default. An agent gets its own
weight set only where the kit genuinely differs from its role:

- **Chamber** — a 50/50 blend of the Duelist and Sentinel weights. His kit is
  gun-based, and he casts 1.67 abilities per round against Cypher's 3.55.

New exceptions need a stated reason, not a hunch. Everything else uses its
role's weights.

**Unknown agent.** In agent select, before players lock in, there is no agent.
The score then uses a role-neutral set: the mean of the four role weight sets,
with assists and first bloods at their average weight. This is a fallback, not
a fifth formula, and the page should mark it as provisional.

---

## 6. History, recency, and thin data

**Recency.** Matches are weighted with a 30-day half-life, matching the rest of
the project. Rates are recency-weighted means; ratios like K/D are
recency-weighted sums (Σw·kills ÷ Σw·deaths), not averages of per-match ratios,
so one 1-death match cannot produce a career K/D of 14.

**Off-role, and the hybrid.** 91% of player-role pairs in the database have
fewer than 5 games on that role; the median is one. A formula that needs role
history would have nothing to work with. So each input is a blend of the
player's history **on this role** and their history **overall**:

```
w_role = n_role / (n_role + 5)
value  = w_role · (value on this role) + (1 − w_role) · (value across all roles)
```

At 5 games on the role the role-specific figure carries half the weight; by 20
it carries 80%. Below that, their overall play fills the gap rather than the
score pretending to know something it doesn't.

**Thin history overall.** After the blend, the value is shrunk toward the
**role average** with a prior weight of 4 games, as the current score does:

```
shrunk = (value · n + role_average · 4) / (n + 4)
```

where `n` is their total prior matches. 53% of players have fewer than 5. Their
score should sit near the middle, not swing on one good game.

**No history at all.** No score. The page shows "—" and says why. Inventing a
number for an unknown player is the failure this project keeps guarding
against.

---

## 7. Abilities

**What the data is.** A count of ability casts per match, split into four slots
(grenade, two abilities, ultimate). It is available for 99.8% of the players in
the stored API responses, but it is **not currently saved as a column** --
ingestion discards it. Populating it means re-parsing the stored responses
(`python -m valwr.store.normalize`, which exists for exactly this). How many of
the 76,956 stored matches that recovers has not been measured yet; the count
needs re-running before this section can be relied on.

**Compared against the same agent, always.** Kits differ far too much for
anything else:

| role | fewest casts/round | most casts/round |
|---|---|---|
| Sentinel | Chamber 1.67 | Cypher 3.55 |
| Controller | Viper 1.73 | Clove 2.82 |
| Initiator | Gekko 1.56 | Fade 2.39 |
| Duelist | Reyna 1.41 | Yoru 2.19 |

Scored against the band, a Cypher would beat a Chamber for picking Cypher.
Agents with fewer than 300 training samples fall back to their role's
distribution, and the fallback is recorded so it can be audited.

**What this measures, stated honestly.** It is a count of presses, not of
effect: a flash that blinds nobody counts the same as one that wins the round.
Within the same agent, casting more does go with winning (+0.13 to +0.19). But
once kills and deaths are accounted for, that drops to **+0.02 to +0.04**. So
most of what abilities measure is *staying alive long enough to use them*.

This is the weakest-evidenced input in the spec. It carried 17-19% on three of
the four roles -- a deliberate choice about what the score should reward, not a
claim the data supported. It was revisited on 26 September 2026 and cut to 3%
everywhere, which is about what the evidence here supports; the candidate that
did so was the best-ranking of the tables measured without combat score.

---

## 8. Map

The map component survives, at a lower threshold: **3 games on the map**, down
from 6. It is the difference between a player's level on this map and their
level overall, shrunk toward "no opinion".

At 6 games it moved 1.3% of players, which is indistinguishable from not
existing. At 3 it fires far more often, and its weight is set accordingly small
-- **5% of the total**, taken proportionally from every other component in the
role. Below 3 games it is exactly zero: no opinion, rather than a guess.

Worth remembering why the gate exists at all: on held-out data this component
measured a Spearman correlation of −0.010 with actual performance, and ungated
it swung a real account 20 points across maps on three games of evidence. It is
in the score because map familiarity is real and readers expect it, not because
it has been shown to predict anything.

---

## 9. What the score does not use

Rank itself, account level, party, win rate, agent pick rate, playtime, and the
opponent-strength adjustment in `rating/adjust.py` (which exists but is switched
off). Rank enters only as the comparison group; it is never a component.

---

## 10. Building it

1. **Recover ability casts.** Add four columns to `match_players`, teach
   `store/normalize.py` to read `ability_casts`, re-parse `raw_response`.
   Measure the resulting coverage before anything depends on it.
2. **Per-agent ability norms**, with the 300-sample fallback.
3. **Role-aware components** in `rating/potential.py`: the blend in section 6,
   then the shrinkage, per role.
4. **Per-role percentile tables** in `PerfIndex` — 4 sets rather than 1. All 40
   (role, band) cells have at least 2,000 player-matches, so there is enough to
   fit on.
5. **Rebuild the index** (`tools/build_perf_index.py`) and re-validate.

**How it gets judged.** `tools/validate_potential.py` measures top-1 rate: how
often the score picks the player who actually had the best game, out of five.
"Best game" is the ten-part match rating from `rating/rating.py`, not raw ACS.
The current score gets **30.5%** against 20% by chance.

Before building anything, it is worth knowing how much room there is. Three
measurements, all on the test period:

**One match is mostly noise.** Across 4,000 players with 8+ matches, only
**16% of the variation** in a single match rating is the player; 84% is the
night they had. A player's own match-to-match spread (sd 0.191) is more than
twice the spread between players (sd 0.085). Per role it is 19-21%.

**So top-1 has a low ceiling.** Simulating a score that knows every player's
true long-run level *exactly*:

| how much of a match is the player | top-1 ceiling |
|---|---|
| 16% (measured, all players) | 35.9% |
| 20% (Duelists, Initiators) | 38.4% |
| 21% (Controllers, Sentinels) | 38.9% |
| 100% (hypothetical, no noise) | 97.9% |

A perfect score gets about 38%. The current one gets 30.5%. The entire prize
for every future improvement, combined, is about eight points.

**But the room is not spread evenly across roles.** Correlation between the
current score and what a player actually did in the next match, against the
ceiling for that role (√ICC):

| role | current | ceiling | share of what is achievable |
|---|---|---|---|
| Duelist | 0.273 | 0.447 | **61%** |
| Sentinel | 0.186 | 0.458 | 41% |
| Controller | 0.150 | 0.458 | 33% |
| Initiator | 0.141 | 0.436 | **32%** |

This is the real case for role-specific formulas, and it is stronger than the
one this spec opened with. A single ACS-led formula already captures most of
what can be captured for Duelists, and roughly a third of it for Initiators and
Controllers. The score is not equally good for everyone -- it is good at
Duelists and weak at supports, which is exactly what you would expect from a
formula built out of fragging stats.

**What to expect per role, stated before building so it cannot be rationalised
afterwards:**

- **Duelist** — no improvement. It is already at 61% of its ceiling on stats
  that suit it. First bloods add a little genuinely new information; the rest is
  re-weighting what is already there.
- **Sentinel** — small improvement plausible. First deaths at a negative weight
  is information the current score does not use at all.
- **Controller, Initiator** — where the gains are, if there are any. Assists and
  KAST are barely represented in the current formula, and Controllers average
  nearly double a Duelist's assists per round.
- **Overall top-1** — flat, within noise. The aggregate is dominated by
  Duelists, who are the most-played role and the one already handled well.

**The measured baseline, before anything changed.** 1,500 teams, test period,
`python tools/validate_potential.py --json`:

| role | players | rho | when they had the best game, named |
|---|---|---|---|
| Duelist | 2,882 | +0.191 | **34.0%** |
| Sentinel | 1,626 | +0.171 | 28.6% |
| Controller | 1,554 | +0.172 | 24.5% |
| Initiator | 1,438 | +0.129 | **19.5%** |

Overall top-1 on this run was 28.8%, against 30.3% for career ACS alone and
20.3% for the shuffled control.

The last column is the one that should be uncomfortable. When an Initiator
genuinely had the best game on their team, the current score names them 19.5%
of the time -- which is what picking at random would do. For Duelists it is
34.0%. The score is not "modestly accurate for everyone"; it is useful for
Duelists and no better than guessing for Initiators, and the aggregate hid
that completely.

**The result, measured once it was built.** 1,500 test-period teams, both
scores on the same teams, ability data 99.3% recovered
(`python tools/compare_role_score.py`):

| | top-1 |
|---|---|
| the old score | 29.7% |
| **the per-role score** | **27.7%** |
| career ACS alone | 29.7% |
| shuffled (control) | 20.5% |

| role | rho old | rho new | named old | named new |
|---|---|---|---|---|
| Duelist | +0.127 | +0.129 | 33.3% | 32.7% |
| Sentinel | +0.162 | +0.136 | 32.2% | 21.6% |
| Controller | +0.115 | +0.067 | 23.4% | 27.8% |
| Initiator | +0.213 | +0.157 | 24.9% | 18.7% |

**It fails criterion 1 and criterion 2.** Two points of top-1 is twice the
standard error, and the three roles the change was built for all got worse. The
weights in section 4 are the ones measured here; they should not ship as they
stand.

**Why, measured rather than guessed.** Two properties of each input, on 3,500
test-period player-matches:

| | ACS | ADR | K/D | KAST | assists | abilities | HS% |
|---|---|---|---|---|---|---|---|
| predicts next match (Controller) | +0.120 | +0.129 | +0.066 | +0.051 | −0.013 | **−0.015** | +0.074 |
| predicts next match (Initiator) | +0.253 | +0.246 | +0.193 | +0.098 | +0.021 | **−0.009** | +0.153 |
| is a stable trait (Controller) | +0.262 | +0.280 | +0.202 | +0.128 | +0.157 | **+0.507** | +0.657 |
| is a stable trait (Initiator) | +0.193 | +0.183 | +0.086 | +0.036 | +0.130 | **+0.508** | +0.629 |

Ability casting is among the *most* stable things about a player -- more stable
than their ACS -- and predicts performance at zero. That combination is worse
than a noisy input. Noise averages out; a stable non-signal ranks the same
players above others every match, for a reason unconnected to how well they
play. At 17-20% of the weight, a fifth of the score was being spent sorting
people by playstyle.

KAST has the opposite problem: it matters inside a match (it is 22% of the
yardstick) but barely persists between them -- +0.036 for Initiators and
Sentinels. There is little stable signal there to weight.

Both findings survive a change of yardstick. Measured against *winning* rather
than against the rating, within the same agent, casts correlate +0.13 to +0.19
raw -- and +0.02 to +0.04 once kills and deaths are accounted for. Cast counts
measure being alive, not contributing, which is what a count of button presses
was always at risk of measuring: a drone that spots three players and a drone
thrown at a wall are identical in this data.

**The lobby is ordered by the raw composite, not by the percentile.** The
0-100 is a percentile within a role, which is what makes a Sentinel's 70 mean
what a Duelist's 70 means -- and exactly what makes it the wrong thing to sort
a mixed lobby by. A Duelist is the best player on their team in 43.5% of
matches and an Initiator in 14.6%; scoring each against their own role erases
that difference on purpose, and sorting by the result throws it away. Measured
on 2,000 teams: ordering by the raw composite scores **29.6%**, ordering by the
percentile **28.3%**. The page displays the percentile and orders by the raw,
and says so, because a reader who sees a 66 above a 71 will otherwise assume a
bug. `rating/role_score.standing` is the single definition of that order, used
by the scoreboard, by the pick that gets recorded, and by the post-match
ranking, so the three cannot disagree. Matches recorded before the raw was
stored fall back to the percentile, which is what they were ordered by at the
time.

**After patch 13.06, measured on the tables in section 4.** 3,000 test-period
teams, both scores on the same teams
(`python tools/compare_role_score.py --teams 3000`):

| | top-1 |
|---|---|
| the old score | 29.8% |
| **the per-role score** | **30.0%** |
| career ACS alone | 30.7% |
| shuffled (control) | 20.0% |

| role | rho old | rho new | named old | named new |
|---|---|---|---|---|
| Duelist | +0.176 | +0.160 | 35.1% | 29.5% |
| Sentinel | +0.172 | +0.142 | 26.8% | 29.6% |
| Controller | +0.151 | +0.122 | 25.4% | 29.0% |
| Initiator | +0.172 | +0.164 | 25.8% | 27.9% |

**Remeasured after the October 2026 retrain** (`tools/rebuild.py`), on the
3,000 newest test-period teams, both scores on the same teams. The win model
doubled its training data; the tables were refitted on it.

| | top-1 |
|---|---|
| the old score | 29.8% |
| **the per-role score** | **28.8%** |
| career ACS alone | 29.9% |
| shuffled (control) | 20.3% |

The September tables, measured on these same teams, also score 28.8%: the
refit lost nothing, and the drop from 30.0% is the newer, harder period. On
this sample the per-role score trails the old one by a point -- more than the
0.7-point standard error -- and is behind it for Sentinels, so criterion 1
fails here where it passed in September. The dashboard quoted the 28.8%
until the November retrain.

| role | rho old | rho new | named old | named new |
|---|---|---|---|---|
| Duelist | +0.176 | +0.173 | 32.6% | 27.4% |
| Sentinel | +0.188 | +0.162 | 30.8% | 28.5% |
| Controller | +0.164 | +0.160 | 26.7% | 31.4% |
| Initiator | +0.159 | +0.152 | 24.3% | 29.0% |

**Remeasured after the November 2026 retrain**, the first with Hush in the
data (Hush scored with the Duelist table, as every Duelist is), on 3,000
test-period teams:

| | top-1 |
|---|---|
| the old score | 29.4% |
| **the per-role score** | **29.0%** |
| career ACS alone | 29.0% |
| shuffled (control) | 19.4% |

The per-role score trails the old one by 0.4 points, inside the 0.7-point
standard error, so criterion 1 passes again. Criterion 2 still fails: the
Initiator and Controller correlations are +0.176 and +0.192 against the
+0.200 asked for. The dashboard quoted the 29.0% until 22 December.

| role | rho old | rho new | named old | named new |
|---|---|---|---|---|
| Duelist | +0.167 | +0.175 | 34.0% | 29.0% |
| Sentinel | +0.202 | +0.182 | 25.4% | 29.4% |
| Controller | +0.203 | +0.192 | 25.1% | 28.4% |
| Initiator | +0.179 | +0.176 | 26.4% | 25.5% |

**With error bars, 19 November 2026.** Every gap above was read without a
standard error, so `compare_role_score.py` now prints a paired bootstrap: the
same 3,000 teams resampled whole, both scores measured on each draw. The test
period had grown with the nightly crawl since the figures above, so this is a
newer sample, and it is less kind:

| | per-role minus old | SE | gap / SE |
|---|---|---|---|
| top-1 | −1.3 points (28.1% vs 29.4%) | 0.8 | −1.7 |
| Duelist rho | −0.004 | 0.005 | −0.8 |
| Sentinel rho | −0.023 | 0.011 | −2.2 |
| Controller rho | −0.020 | 0.010 | −1.9 |
| Initiator rho | −0.030 | 0.011 | −2.7 |

Within a role, the old single formula orders support players better, and for
Sentinels and Initiators that is beyond the noise, not a near-miss. Neither
Initiator (+0.145) nor Controller (+0.182) is within one standard error of the
+0.200 criterion 2 asks for. Overall top-1 is 1.7 standard errors behind:
suggestive, not established, but criterion 1 no longer passes on this sample.
The criteria are left exactly as they were written. Fixing this means refitting
the support-role weights on the training period, which changes the shipped
score, and is recorded in the open items below rather than done in passing.

**Refitted to the promoted model's norms, 22 December 2026.** The rank model
was installed on 19 December, so both indexes were refitted as of its norms
(27,483 role samples) and measured on 3,000 test-period teams:

| | top-1 |
|---|---|
| the old score | 29.7% |
| **the per-role score** | **28.9%** |
| career ACS alone | 29.8% |
| shuffled (control) | 20.4% |

| | per-role minus old | SE | gap / SE |
|---|---|---|---|
| top-1 | −0.8 points | 0.7 | −1.1 |
| Duelist rho | +0.001 | 0.006 | +0.2 |
| Sentinel rho | −0.014 | 0.011 | −1.2 |
| Controller rho | −0.008 | 0.012 | −0.7 |
| Initiator rho | +0.025 | 0.011 | +2.2 |

Both criteria fail on this sample. Top-1 is behind by just over the 0.7-point
tolerance, and neither Initiator (+0.196) nor Controller (+0.149) reaches
+0.200, though Initiator is within one standard error of it. The score is no
better than career ACS alone at naming the best player. The dashboard quotes
the 28.9%.

**On the first tables it passed criterion 1 and failed criterion 2.** Top-1 was level with the
old score, where the first tables were two points behind it. The best game is
now recognised about equally often whichever role had it -- 28-30% for every
role, against 25-35% before -- which is what the per-role score was built to
do. But within a role, the old single formula still orders players better, so
the Initiator and Controller correlations criterion 2 asks for are not reached.

**Success criteria, agreed in advance:**

1. Overall top-1 must not drop by more than one standard error (about 1 point
   at 1,500 teams).
2. Initiator and Controller correlation should rise from 0.14/0.15. Anything
   above 0.20 is a real gain.
3. Per-role top-1 gets reported separately from now on. A single aggregate
   number hid the fact that the score is far weaker for supports than for
   Duelists, and that is the kind of thing this project should not hide.

**One inconsistency to fix while here.** The validation harness judges "who
played best" by the ten-part match rating; the post-match comparison in
`live/review.py` judges it by ACS. Those disagree, most for the roles that frag
least. They should use the same definition, and it should be the rating.

---

## 11. Open items

- **Ability coverage** across the 76,956 stored matches is unmeasured.
- **The per-role yardstick.** Sections above judge every role by the same
  ten-part rating. If that rating undersells what a Controller does, then a
  Controller formula tuned against it inherits the same blind spot. Worth
  deciding whether each role should also be measured against what it is
  supposed to influence -- KAST and assists for the support roles, entry
  success for Duelists.
- **The map weight (5%)** was not specified; it is my proposal.
- **The role-neutral fallback** for agent select was not specified either.
- **Within-role ordering** (criterion 2) still trails the old single formula
  for every role. The per-role tables recognise the best game more evenly
  across roles, but order players inside a role less well -- by 2.2 and 2.7
  standard errors for Sentinels and Initiators on the 19 November sample. The
  next step is refitting the support-role weights on the training period and
  re-running this comparison, with criteria unchanged.
