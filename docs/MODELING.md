# Modelling

This is the document that decides whether the project is credible. The model
itself is the easy part — a gradient booster is twenty lines. Everything that
makes the result *mean* something is here.

---

## What is actually being predicted

`P(team_a wins)` for a competitive match, using only information available at
the loading screen.

**Why this is hard, stated honestly:** matchmaking exists to make matches even.
It is actively working against you. Any signal you find is the residual after
rank-based matchmaking has already equalised the obvious differences. This is
not a problem where more feature engineering eventually yields 90% accuracy —
the ceiling is set by how much matchmaking leaves on the table.

### Expected, then measured

| Metric | Expected before any data | Shipped rank model, 28,670 locked confirmation matches |
|---|---|---|
| AUC-ROC | 0.60 – 0.68 | **0.5534** |
| Accuracy | 58 – 64% | **53.8%** |
| Log loss | ~0.66 – 0.68 | **0.6892** (coin flip 0.6931) |

These are the figures of the model promoted on 2026-12-19 (feature set
`v1+rank`), scored once on the locked confirmation set. Without the rank
features the same model scored 0.5459, 53.0% and 0.6902 there. That is a small
gain, near the ceiling that matchmaking leaves.

The result landed below the expected range, and the write-up says so rather
than moving the goalposts. Matchmaking is better at producing even games than
the estimate assumed; [MODEL-CHOICE.md](MODEL-CHOICE.md) shows every model
lands in the same place.

**Above AUC 0.60, assume leakage — and training refuses to ship.** Not "be
cautious": `train.LEAK_CEILING_AUC` makes a run that crosses it exit without
writing a bundle, and `tools/gate.py` fails a candidate above it. A measured
diagnostic put the realistic pre-match ceiling on this data near 0.56, so 0.60
is headroom, not a target. Every implausibly good result in this problem space
has turned out to be a feature carrying outcome information.

Beating the rank baseline by a few points of log loss, with good calibration, is
a genuinely good result here. Write that up confidently.

---

## The baseline ladder

Climb in order. Each rung must beat the one below on the **held-out time-split
test set** before moving up. `valwr/model/baselines.py` stays in the repo
permanently and every evaluation reports against it.

**1. Coin flip — 50%.** The floor. If anything scores below this, something is
inverted.

**2. Higher average rank wins.** The honest bar, and the one people skip.

**Measured on the shipped model's 38,256-match test slice: 50.3% accuracy, AUC
0.500** — barely
distinguishable from the coin flip. Matchmaking equalises rank so effectively
that rank itself hardly predicts the winner. The room above it is all the room
there is.

No single feature is a shortcut. The strongest correlates with the outcome only
weakly (see the note below the ladder), so any real model has to combine many
weak signals.

**3. Logistic regression, 5–10 features.** Interpretable, fast, and the sanity
check on the whole feature pipeline. If a linear model on shrunk win rates and
rank deltas cannot beat #2, the features are wrong — do not reach for a bigger
model to paper over it.

**4. Gradient boosting on the full feature set.** LightGBM or XGBoost. This is
where map × agent interactions and composition features earn their place, since
trees find interactions that the linear model cannot express.

**5. Calibrated ensemble.** Optional. Only if #4 is solid and there is time.

Report every rung in the README table. Showing the progression is more
persuasive than showing one number, because it demonstrates you know what your
model is being compared against.

**How the ladder came out.** Every rung above rank beats it, and the top four
finish within one standard error of each other. Logistic regression on all 52
features ships, as the simplest of those. The gradient booster did not earn its
place: it scored slightly worse and gives two identical teams different odds.
Both calibrated variants scored worse than the models they wrapped. Every model,
every metric, and why: [MODEL-CHOICE.md](MODEL-CHOICE.md).

---

## Features

All per-player features are computed **only** from matches with
`started_at < this_match.started_at`, via `valwr/store/temporal.py`. See
[DATA.md](DATA.md).

### What the built matrix looks like

2,168 matches x 52 difference features, no missing values, target balance
0.476. The strongest signals, all weak:

| Feature | \|r\| |
|---|---|
| `d_tier_max` (best player's rank) | 0.077 |
| `d_acs_max`, `d_adr_max` | 0.075, 0.074 |
| `d_rating_max`, `d_rating_mean` | 0.072 |
| `d_n_grouped`, `d_n_parties` (**party structure**) | 0.071, 0.069 |

Party structure landing in the top four is worth noting: `party_id` is reported
directly by the API, so stacks are *observed* rather than inferred, and a naive
version of this project would have missed the feature entirely.

Note also that `max` beats `mean` for skill features -- the best player on a
team predicts better than the team average, which is the kind of thing the
spread aggregations were added to catch.

### The rating, validated

Built and measured (`python -m valwr.rating.validate`), re-run on 758,920
player-match rows:

| Check | Result | Reading |
|---|---|---|
| Rank correlation | **r = +0.008** (20,000 rows) | As designed. Near-zero is *correct* — the rating normalises within band on purpose, so it measures performance against peers. A strong r would mean it is a rank proxy, and rank is already a separate feature. |
| Split-half reliability | **r = +0.368**, Spearman-Brown **+0.538** (n = 30,065 with six or more rated matches) | Measuring something stable rather than noise, but only moderately. |
| Beats raw ACS at next match | rating **+0.198** vs ACS **+0.201** (n = 49,511 with four or more) | **No.** The two predictors correlate at 0.90, and the gap is z = −1.36 by the dependent-correlation test: a tie. |

**The first run of this table was wrong in the direction that flattered the
rating.** On 5,680 rows it reported split-half reliability of 0.59 and the
rating beating ACS by +0.345 to +0.304. Re-run on a hundred times the data,
reliability fell to 0.54 and the edge over ACS vanished. The first figures were
small-sample noise, written up as a finding.

The same holds where it matters more, predicting match results. Alone, on the
September model's 10,304-match test set at the time, the team rating difference
scored log loss 0.6914 and the team ACS difference 0.6908: ACS was ahead, by 1.5 standard errors on
a paired comparison, which is not significant either. The rating stays in the
model as one of 52 features, but the claim that it measures something ACS
does not is not supported.

### Per player

**Skill**
- Rating from `valwr/rating/` (see above)
- Rank tier, RR
- Account level, total games played — experience proxies

**History, all shrunk**
- Overall win rate
- Win rate on **this map**, plus games played on it
- Win rate on **this agent**, plus games played on it
- Win rate on **this map × this agent** — the interaction from the original
  brief ("better on Ascent specifically as Jett"). Very sparse; shrink hard.

**Performance detail** — all confirmed derivable from the real v4 response
(see `docs/API-NOTES.md`); the `rounds[].stats` and `kills[]` arrays are much
richer than the published docs suggested
- ACS, and **true ADR** — `rounds[].stats` is per-player per-round, so damage
  divides by the actual round count rather than an estimate
- **KAST** — properly computable, not approximated, from per-round stats plus
  kill timings
- Headshot percentage
- First-blood and first-death rate, from `kills[].time_in_round_in_ms` ordering
- **Trade participation** — a kill within a few seconds of a teammate's death,
  from kill timings and `assistants[]`
- Multi-kill rate, from kills grouped by round and killer
- **Clutch rate** — `rounds[].ceremony` carries direct clutch and ace labels,
  so this needs no inference
- Spike involvement, from `rounds[].plant` / `rounds[].defuse`

**Form**
- Last-N win rate (N ≈ 10, 20)
- Rating trend — is this player improving or sliding
- Session length so far today, as a tilt proxy
- Days since last played — rust

### Per team (aggregations)

- Mean, **max, min, and standard deviation** of player rating.
  The standard deviation matters and is easy to overlook: a team with one smurf
  and four weak players behaves very differently from five average players, and
  the mean erases that distinction entirely.
- Role composition from the agent→role map: duelist count, has-controller,
  has-sentinel, has-initiator, role balance score
- **Off-role count** — players on an agent outside their usual role
- Composition strength **on this specific map** — some comps are map-dependent
- **Party structure** from `party_id`: largest party size, number of distinct
  parties. A five-stack is a large, cleanly-observable signal.
- Rank spread within the team

### Match context

- Map
- Attack or defence first
- Episode/act — absorbs meta shifts rather than learning them as noise
- Region (fixed to `na` for now, but keep the column)

### Team-pair structure

The model sees the **difference** between team vectors, plus symmetric
aggregates. Critically:

**The target must be defined from one fixed perspective and the representation
must be antisymmetric** — otherwise the model can learn "team A wins more
often", which is an artefact of how rows were written, not football. Either
construct features as `team_a - team_b` differences (naturally antisymmetric),
or mirror-augment every training row with its swapped counterpart. Verify by
asserting that swapping the two teams produces exactly `1 - p`.

---

## Leakage: the trap list

Leakage makes results look **better**, which is why it survives. Nobody
investigates a good number. Treat each of these as a specific thing to check,
not a general principle to keep in mind.

**1. No statistic from the match being predicted.** Obvious in the abstract,
easy in practice: a "last 20 games" window computed from a match list that
includes the current match is the classic version. Strict `<` on timestamps,
enforced at the query layer.

**2. No post-match data.** Final score, rounds won, whether the match went to
overtime — all resolved after the prediction point. Excluded.

**3. Time-based splits only. Never random k-fold.** Match data is a time series.
Shuffling trains on the future and tests on the past, and the inflation it
produces is large. Train on the earliest slice, validate on the middle, test on
the latest. Compute that boundary before building the matrix and pass the
train/validation timestamp to `build_all(norms_as_of=...)`. Population norms
and the shrinkage prior are then fitted on training rows and frozen; fitting
them on the full database would leak held-out feature distributions.

**4. Shrink every rate feature.** A player with 3 games at 100% is not a 100%
win rate player. Use empirical-Bayes shrinkage toward the population mean:

```
shrunk = (wins + prior_weight * population_rate) / (games + prior_weight)
```

with `prior_weight` tuned on validation (start around 20–50 for overall win
rate, higher for sparse cells like map × agent). Without this, sparse cells
dominate the model and generalise to nothing. This is the single most common
mistake in projects of this shape.

**5. Match overlap between splits is fatal; player overlap is fine.** The same
player appearing in train and test is realistic — that is what happens live.
The same *match* in both is leakage. Deduplicate by `match_id` before splitting.
Note that the crawler naturally collects the same match via multiple players,
so this is a live risk, not a theoretical one.

**6. The mirror trap.** Covered above: verify `swap(features) → 1 - p`.

**7. Rank at time of match, not current rank.** `match_players.tier` is the rank
during that match. A player's *current* rank reflects everything since,
including the match being predicted. Use the stored per-match tier.

*Is the stored tier the rank entering the match, or leaving it?* Measured,
not assumed (2026-12-17, training slice only, through
`holdout.open_development`). For up to 4,000 players seen in competitive
matches starting between 1792000000 and 1792100000, each row's tier was
paired with the same player's previous row before the training end:

```sql
SELECT mp.puuid, mp.started_at, mp.tier, mp.won,
       LAG(mp.tier) OVER (PARTITION BY mp.puuid ORDER BY mp.started_at) AS pt,
       LAG(mp.won)  OVER (PARTITION BY mp.puuid ORDER BY mp.started_at) AS pw
FROM match_players mp
WHERE mp.puuid IN (...) AND mp.started_at < 1793836800   -- TRAIN_END
```

keeping pairs where both tiers are ranked (> 2) and both results known:
4,385 pairs. The tier change correlates **r = 0.158 with the previous
match's result** and **r = -0.007 with the current one's**; among pairs whose
tier moved, P(up | won the previous match) = 0.86 against 0.48 after a loss.
A stored tier that already included the current result would show the
opposite. So `match_players.tier` is the rank *entering* the match, and using
it is not outcome leakage. It is still a train/serve skew: the live path has
no tier for the match and substitutes the player's latest stored one, which
misses the update after their most recent match (docs/MODEL-CHOICE.md).

### Enforcement

Two mechanical checks in `test/test_leakage.py`, both required to pass:

- **Traceability audit.** Sample matches, rebuild each feature, assert every
  contributing source row has `started_at < target.started_at`.
- **Shuffled-target check.** Shuffle labels, retrain, assert AUC collapses to
  ~0.5 (say, below 0.55). If a model can predict shuffled labels, a feature
  encodes the outcome. This catches leakage that the traceability audit misses,
  and it is cheap to run.

Run both before believing any result.

---

## Validation protocol

**Splits.** Time-ordered, by match start, at fixed calendar boundaries
(`holdout.TRAIN_END`, `VAL_END`, `DEVELOPMENT_END`, named together as
`holdout.EPOCH`):
```
|------ train ------|-- validation --|-- dev test --|== holdouts ==
               2026-11-05       2026-11-29     2026-12-07
```
At epoch 1 that is 84,228 training matches over 518 days, 36,840 validation
matches over 24 days and 40,312 development-test matches over 9 days. The
boundaries used to be a 70/15/15 by match count. That moved with every crawl,
so a feature matrix never matched its reader a week later, and because match
volume is lumpy the validation slice covered only five days. Fixed dates do not
move; the matches inside them still can, when the crawler backfills older
history, so every bundle and matrix records each slice's count and id hash and
the gate compares two models only on the validation ids both were scored on.
The development test slice is touched once per training run and never chooses
anything.

**Selection happens on validation.** The shipped model, the one-standard-error
band and its standard error are all validation quantities; the test slice is
scored and reported and never chooses between models. It can veto: the leak
ceiling is checked on test as well as validation, and a breach on either stops
the run. That is a deliberate exception -- a leak alarm should not be
silenceable by which slice the leak shows on -- and it can only refuse every
model, never pick one. The validation-fitted stages (the calibrators, the
margin link, and the booster's early stopping) are where out-of-fold scoring
applies: calibrators and the margin link are scored on validation out of fold,
and the calibration method itself (none, Platt or isotonic) is chosen on
out-of-fold loss. The booster's early stopping is not cross-fitted; its
validation score is optimistic, and `tools/gate.py` refuses to judge any
candidate that uses it, or the margin link, on that slice.

**Holdouts.** Everything above lives in development data, which ends at
`holdout.DEVELOPMENT_END`. After it sit two sets defined in
`valwr/model/holdout.py`. The *confirmation* set is a stored list of 29,952
match ids (`reports/holdout_confirmation_ids.txt.gz`, pinned by hash): the
eligible matches in its window that the crawler had first seen by the freeze
instant. It is stored rather than re-derived because the window kept growing
as the crawler found older matches, and a later re-parse could change which
matches are eligible; the scorer scores the stored ids that are still eligible
and reports how many dropped, and why. The
*prospective* set is open-ended and still filling; each look records its size
and id hash, and the headline number is scored there once it holds 5,000
matches. Analysis code opens the database through `holdout.open_development`,
a read-only connection that cannot return a holdout row. The scorer,
`tools/score_holdout.py`, is the only evaluation code that reads holdout
outcomes (serving code opens the database unrestricted too, below, but never
fits or scores a model), and it writes a ledger line to `reports/holdout_ledger.jsonl` before it reads any
outcome, then a result line -- including for a look that finds nothing or
crashes. Its paired mode (`--incumbent`, `--candidate`, their required
`--incumbent-sha256` and `--candidate-sha256`, `--confirm-rule`) compares two
bundles in one look. Before the look line it checks each file against its
sha256 and loads the bundle from the bytes it hashed. It then rehearses the
whole comparison on 50 development matches, so a bundle that would crash the
scoring is refused rather than spending the look. A second paired look at the
same set in an epoch needs `--repeat-look`. The single look line names both
bundles, the rule and the sha256 of the deciding code. Both builds read one
database snapshot. Each bundle builds its own features, and both are scored on the
matches both kept. The result holds each model's metrics on those matches and
the paired per-match log-loss gain (incumbent minus candidate). The gain's
day-cluster and 7-day moving-block standard errors come from `tools/gate.py`'s
own `paired_decision`. The tool prints CONFIRMED or NOT CONFIRMED by the rule
named on the command line. `gain-over-2se` confirms only when both standard
errors are computable and the gain exceeds twice the larger of them. A window
under 8 calendar days cannot be confirmed by it. Paired mode writes and
prints aggregates only, never a per-match value. If any day has fewer than 30
matches, every day's gain is withheld, since one hidden day could be recovered
by subtraction from the others. Code outside that boundary
still exists: the dashboard and its live
review read every recorded prediction, by design, and the in-match extraction
(`valwr/inmatch/`) stores every match, holdouts included, with a development
flag that its loader uses to refuse the rest. Two looks are recorded as
contamination. Look #0: one exploratory diagnostic ran over the confirmation
window before the freeze. Look #1: while probing the raw format, before its
loader existed, the in-match builder printed one holdout-period match. It also
tallied results, sides and roles over about 2,700 matches from mixed periods
and counted the 30,523 matches past the development end by month. Nothing was
fitted or tuned on either. Epoch-roll validation ignores contamination lines.

**Threat model.** The guards below stop accident and carelessness: a
developer or an agent writing an ordinary query, loader or tool that would
otherwise touch holdout rows. They are not a sandbox against someone
determined to leak holdout data who can run code on the connection. Limits of
that kind are kept as tested, documented limits rather than fixed at a cost to
every query. For example, SQLite can evaluate a caller's filter on a child
table before the development filter, so a query written to raise an error on a
holdout value reads that value one bit at a time (ledger H18).

**Serving is not evaluation.** Two read-only connections, enforced by
`test/test_holdout.py`:

- `holdout.open_development` is for everything that fits, tunes, selects or
  scores a model. It sees development rows only. The model bundle and its
  norms are built through it, and so are the evaluation tools. It refuses any
  statement containing `WITH`, because a common table expression named like
  one of its views would pass its checks. It also refuses the methods that read
  below them (`backup`, `serialize`, `blobopen`, `iterdump`) and registering
  SQL functions, which would be called with holdout values. Outside a short
  allow-list, no module opens SQLite itself or calls the `sqlite3` base
  classes on a connection (tested).
- `holdout.open_serving` sees everything. It may be called only from
  `valwr/live/`, `valwr/dash/` and the two index builders
  (`tools/build_role_index.py`, `tools/build_perf_index.py`), and never from
  training, analysis or the gate. Predicting the match being played now needs
  every player's history up to now. The index builders still fit at
  `TRAIN_END` by their own choice, so the role-score comparisons can test them
  on later data. Serving modules may not import training, evaluation or
  analysis code (tested). Nothing traces the connection itself past that, so
  it could still reach shared feature code (ledger H17, partial).

**Rolling the evaluation epoch.** An epoch is spent once its prospective set
has been scored. Rolling is a deliberate code change, never automatic:

1. Give the prospective window an end: set `holdout.PROSPECTIVE_END` in code.
   Then score the closed window through
   `tools/score_holdout.py --set prospective` with the shipped model. That look
   is ledgered like any other, and its number is the epoch's headline.
2. Propose the next epoch's constants. The confirmation and prospective data
   fold into development: new `TRAIN_END`, `VAL_END` and `DEVELOPMENT_END`,
   and a new confirmation window and `PROSPECTIVE_START` after them.
   `holdout.validate_epoch` must return no problems. It checks that the
   boundaries increase, that validation is at least 21 days, and that
   development moves forward. It also needs step 1's look in the ledger:
   from this epoch, on the prospective set, with status `scored`. That look
   must have at least 5,000 matches actually scored, use the closed window,
   and use the shipped model's sha256. The proposed development end may not
   pass the last match that look scored.
3. In the same change, bump `EPOCH`, freeze the new confirmation id list, and
   append a ledger line of kind `"epoch_roll"` naming the old and new
   constants. Matrices and bundles from the old epoch stop matching their
   readers, so a retrain follows.

**Acceptance.** A candidate replaces the shipped model only through
`tools/gate.py`. It must meet every requirement:

- nothing fitted on the validation slice it is judged on, and a bundle that
  records this epoch and a train slice ending before that slice;
- a clean shuffled-target check that refits its own learner;
- exact mirror symmetry, with exemptions only from a fixed list in the code;
- under the leak ceiling;
- on the validation matches both models were scored on, with the two
  matrices agreeing on every shared match's target, over at least 21
  days, a per-match log-loss gain of more than twice the larger of two
  standard errors (one resamples whole days, one resamples 7-day blocks);
- a positive gain in at least three of the window's four chronological
  quarters.

Train's own selection applies the same mirror rule and the same standard
error, so it never ships what the gate would refuse. In practice only the
no-intercept logistic regression is symmetric, so it is the only model train
can ship today. Every gate run is appended to `reports/gate_ledger.jsonl`, and
the gate prints how many attempts this incumbent has faced.

The rule is not as strict as two standard errors suggests. In simulation with
zero true gain it passes 2.3% of candidates when days are independent (7 of 300
simulations), 14.3% when day effects persist from day to day (AR 0.7, 43 of 300)
and 24.3% at AR 0.9 (73 of 300). These are `FALSE_PASS_COUNTS` in
`tools/gate.py`, which the gate prints and a test checks this paragraph
against. Twenty-four
days hold too few 7-day blocks for any block bootstrap to see that persistence.
The gate prints these rates with every verdict, and more validation days (a
later epoch) is the remedy. Players also recur across days, which neither
bootstrap sees.

**Metrics.** Report all four:

- **Log loss** — the primary. Punishes confident wrong answers, which is what
  matters for a probability product.
- **Brier score** — mean squared error on probabilities.
- **AUC-ROC** — ranking quality, threshold-independent.
- **Accuracy** — least informative, but it is what people ask about.

**Calibration is the priority here.** The product displays "58%". That number
has to *mean* something: of matches predicted at 58%, roughly 58% should be won.
A model can have good AUC and useless calibration.

- Fit isotonic and Platt calibration on the validation slice, never on test,
  and keep whichever -- including no calibration -- scores best out of fold
  there. **As built, neither ships:** the
  better of the two, isotonic, made held-out log loss worse (0.6899 against
  0.6890). The raw logistic model is already calibrated to within a point.
- Produce a **reliability diagram** — predicted probability vs observed
  frequency, in bins of equal count. It is in the README.
- Report expected calibration error (ECE): **0.0085** on the shipped rank model's
  38,256-match test slice, and 0.0127 on the locked confirmation set.
- Precision, recall and PR-AUC are reported too, with *Blue wins* as the
  positive class — but for a problem with two symmetric sides they add little
  beyond AUC and accuracy, and are read with that caveat.

**Attribution.** SHAP was planned; it is not used, because the shipped model is
linear. A linear model's attribution is exact: each feature contributes its
weight times its standardised value, and the contributions sum to the
prediction's log-odds. Those are what the dashboard shows as "what moves the
prediction". The README's global chart measures something different on purpose
— how much held-out log loss rises when a *family* of related features is
shuffled — because correlated features split credit, and raw weights give the
player rating a negative sign beside ACS.

---

## Things worth checking, beyond the headline number

- **Does it beat the rank baseline where ranks are equal?** Filter to matches
  where average ranks are within half a tier of each other. This is the
  interesting subset — where matchmaking did its job and the residual signal is
  all there is. **Answered: yes.** On 4,132 such test matches the model scores
  AUC 0.568 and 54.6% ± 1.5%, while rank scores AUC 0.493.
- **Which features actually matter?** If map × agent contributes nothing, say
  so in the README. **Answered: it contributes close to nothing,** and the
  README says so. Combat performance — ACS, the rating, damage — carries most of
  the signal.
- **Does performance decay over time?** Train on early data, test on progressively
  later slices. Meta shifts should show up as degradation, and quantifying it
  tells you how often the model needs retraining.
- **Where is it most wrong?** Errors clustered on a map, a rank band, or a comp
  point at a missing feature.
