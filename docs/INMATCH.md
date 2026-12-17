# In-match win probability

The pre-match model is near its ceiling (AUC ~0.55): matchmaking makes games
even before they start. Once a match is under way the score, the sides and
the economy carry real information. This subsystem estimates win probability
*during* a match. Stage 1, documented here, covers only data extraction, the
match/time split, honest baselines and the evaluation harness. It has no
learned model yet.

Code: `valwr/inmatch/` (`extract.py`, `split.py`, `features.py`,
`baselines.py`, `synthetic.py` for test fixtures), `tools/inmatch_extract.py`,
`tools/inmatch_baselines.py`, tests in `test/test_inmatch_*.py`.

---

## What was extracted

Source: `raw_response` in the crawler's database, opened read-only
(`mode=ro`, `PRAGMA query_only`), read in raw-id order in small batches with
no cursor held between batches. Output goes to `D:/valwr/data/inmatch/`, one
Parquet part per flush, with `_checkpoint.json` recording the last raw id
read. An interrupted run resumes from there. Re-running later processes only
rows the crawler added since, and a part written after the last checkpoint is
deleted on resume.

**Two physically separate areas.** Rows of development matches
(`started_at < DEVELOPMENT_END`) are written under
`D:/valwr/data/inmatch/development/`. Every other row is written to a
separate sealed directory beside it. See "Split rules" for who may read
which.

| dataset | grain | what it holds |
|---|---|---|
| `match_index` | one per match | start time, map, development flag, final winner and score, eligibility, surrender/overtime flags, side evidence and violation counts, data-quality counts, kept raw id, content hash |
| `dedup.parquet` | one per match | kept raw id, number of copies seen, last raw id, whether any later copy differed |
| `rounds` | one per (match, round) | **Round-start columns:** attacker, score before the round (played rounds only), and per-team economy after the buy phase (loadout, remaining credits, rifles, Operators, heavy armour, any armour, players with economy data). **Same-round columns, all prefixed `post_`:** played/valid-state flags, winner, result (inferred and raw), plant/defuse flags, times and site, first blood, kill count, distinct attackers and defenders killed, AFK players during the round. |
| `events` | one per kill / plant / defuse | round time, match time, kind, actor and victim team and 0-9 roster slot, whether the actor attacked, weapon, assist count, site |

**Round start vs. same round.** A `post_` column describes what happened
*in* that round. It is a leak in any model predicting that round.
`valwr/inmatch/features.py` holds the allow-list `ROUND_START_FEATURES`, and
`round_start_frame` raises `LeakError` on anything else. The one exception is
a lag of a `post_` column from earlier rounds of the same match
(`lag_post(..., k>=1)`, named `lag{k}_post_*`). The baselines take their
inputs through it. AFK is `was_afk` *during* the round, so it is a `post_`
column and not a round-start total.

**Deduplication.** A match appears once in each of its players' match lists,
so the same match sits in several responses. The first copy (lowest raw id)
is kept, and its raw id is recorded in `match_index.raw_id`. Every later
copy is hashed on its round winners in order plus the final score.
`dedup.parquet` records the number of copies, the last raw id seen, and
whether any later copy's hash differed from the kept one. `split.load` joins
these columns onto `match_index`.

**Quarantine.** If extraction raises anything other than the parser's
expected `ParseError`, the match is logged with its raw id to
`quarantine.jsonl` and skipped. An expected `ParseError` is only counted.

**Eligibility** reuses `valwr.store.normalize.parse_match`, the parser behind
the `matches` table: competitive queue, `data_quality` NULL (single winner,
completed, ten players with unique puuids), winner Blue or Red. On top of
that it requires exactly five players per team and at least one played round.

**Phantom rounds and inferred labels:**

* **Surrender padding.** A surrendered match lists extra rounds with
  `result = 'Surrendered'` after the last real round. `teams[].rounds.won`
  counts only real rounds. Phantom rounds are stored with `played = False`
  and never add to the score. Only the first of them is a valid score state
  (the moment of surrender).
* **Empty results.** `result = ''` is always a defender win: no
  empty-result round was won by the rule's attackers (table below). It does
  *not* say how the round was won. The first version of this extractor
  called every such round a timeout, which was wrong for roughly a third of
  them. The kind is now inferred from the round itself:
  * a plant and a defuse give `Defuse`;
  * a plant with no defuse gives `UnknownPostPlant` (the defenders won after
    a plant, by a kill or a detonation that did not count; the data cannot
    tell);
  * every attacker on the roster killed at least once gives `Elimination`
    (distinct victims, so a revived player who dies twice counts once);
  * anything else gives `TimeExpired`.

  `post_result_inferred = True` marks all four, and `post_result_api` keeps
  the raw string. A revived attacker who then survived cannot be seen, so a
  few `Elimination` labels may really be timeouts.
* **Revives.** A victim can die twice in one round (Sage resurrection,
  Clove's "Not Dead Yet"). The API has no revive event, so alive counts
  rebuilt from `events` are approximate in those rounds. They are counted
  below.

## Side assignment, and how it was verified

Nothing assumes which team attacks. The rule is that the first-half
attackers attack rounds 0-11, the other team attacks 12-23, and overtime
alternates every round starting with the first-half attackers. Each match is
anchored by evidence only one side can produce:

* plants are made by attackers;
* defuses are made by defenders;
* `Detonate` is an attacker win;
* an empty-result round is a defender win.

The first-half attacker is the majority vote of that evidence. Every clue
that disagrees with the rule is counted per match. The API's own
`winning_team_role` appears only on newer rows, so it is a cross-check and
never an input. Otherwise feature availability would track fetch date.

Measured on development matches. The extraction counters cover every
development match; the by-phase tally was recounted from `events` through
the loader.

| check (development matches) | count | disagreeing with the rule |
|---|---|---|
| plants, rounds 0-11 | 1,232,151 | 0 |
| plants, rounds 12-23 (after the half swap) | 887,464 | 0 |
| plants, overtime (24+, alternating) | 42,591 | 0 |
| defuses, rounds 0-11 | 347,103 | 0 |
| defuses, rounds 12-23 | 256,549 | 0 |
| defuses, overtime | 13,583 | 0 |
| detonations / empty results (part of the 2,924,571 clues voted on) | — | 0 / 0 |
| API `winning_team_role`, non-surrender rounds (newer rows only) | 1,740,286 | 0 |
| matches whose evidence says Red attacked first | 163,724 | — |
| matches whose evidence says Blue attacked first | 0 | — |
| matches with no side evidence at all (defaulted to Red, flagged) | 165 | — |

The rule holds without exception: Red attacks rounds 0-11, Blue attacks
12-23, and overtime alternates starting with Red. The extractor still
derives the starting side per match rather than hardcoding Red. A test
gives it a Blue-first match and checks that it follows.

`Surrendered` rounds are left out of the role check. The exploratory
probe disclosed under "Split rules" found that their `winning_team_role`
carries a stale first-half label.

## Data quality

Development matches (`started_at < DEVELOPMENT_END`), from the extraction
counters (`tools/inmatch_extract.py --summary`). Nothing later is
tabulated.

| count | value |
|---|---|
| distinct competitive matches | 163,889 |
| eligible (competitive, clean `data_quality`, 5 v 5, Blue/Red winner) | 161,374 |
| ... the `matches` table's equivalent count, for comparison | 161,389 |
| not exactly 5 v 5 | 0 |
| matches without rounds | 0 |
| played rounds | 3,410,065 |
| played rounds with no economy for anyone | 0 |
| played rounds with economy for only 1-9 players | 0 |
| rounds where per-player kill stats != `kills[]` count | 354 (in 338 matches) |
| kills pointing at a round that does not exist | 13 |
| second deaths of a player in one round (revives; alive counts approximate) | 507,124 |
| surrendered matches (a `Surrendered` round) | 5,936 |
| phantom surrender rounds | 29,677 |
| matches whose final score never reaches 13 | 5,940 (surrenders + 4 others: 2 no-winner, 2 Red wins) |
| matches reaching overtime | 18,625 (11.4%) |
| played rounds with an empty result (all defender wins) | 25,318 |
| ... planted, no defuse: `UnknownPostPlant` | 2,899 |
| ... every attacker killed: `Elimination` | 5,249 |
| ... neither: `TimeExpired` | 17,170 |
| ... planted and defused: `Defuse` | 0 |
| score from played rounds != `teams[].rounds.won` | 0 |
| score from all listed rounds != `teams[].rounds.won` | 5,936 (= the surrenders) |

Raw layer, all responses read (no outcomes): 54,762 match-bearing
responses, 494,417 match objects, 195,670 distinct competitive matches,
298,704 duplicate copies (0 whose round winners or final score differ from
the kept copy), 43 non-competitive objects and 0 quarantined matches.
Output: `match_index` 195,670 rows, `rounds` 4,107,210, `events` 33,829,688,
about 430 MB of Parquet in all. Of those, `development/` holds 163,889,
3,439,742 and 28,323,435; the rest is sealed. The run read
raw ids 1-55,933, the table's maximum when it started. A re-run extracts
only what the crawler has added since.

The 15-match gap from the `matches` table is consistent with backfilled
older matches that arrived after the extraction's raw-id snapshot. It was
not investigated further.

Crawl density is very uneven. Most matches start in August-September 2026
or November-December 2026; October holds only 4,294. That shapes the
split below.

## Split rules

`valwr/inmatch/split.py`. Splits are by match start time, so a match is
never divided across slices: every round row carries its match's
`started_at`.

The windows belong to the project's shared holdout module,
`valwr/model/holdout.py`. This package never names a holdout set and never
labels rows with one. It asks only `DEVELOPMENT_END`, `is_development`,
`assert_development`, `HoldoutViolation` and the epoch constants, and
`test/test_holdout.py` fails any module that does otherwise.

* **Development** is everything before `DEVELOPMENT_END`. It is split by
  the project's fixed calendar epoch, shared with the pre-match model
  (`EPOCH`, `TRAIN_END`, `VAL_END` in `valwr/model/holdout.py`): train is
  `started_at < TRAIN_END`, validation `[TRAIN_END, VAL_END)`, dev-test
  `[VAL_END, DEVELOPMENT_END)`. These are constants, not quantiles, so the
  slices do not move as the crawl grows.
* Everything at or after `DEVELOPMENT_END` is off limits here, both holdout
  windows and the unused gap between them included.

Extraction stores later rows too, in a physically separate directory, and
flags them `match_index.development = False`. Their quality counters sit in
a separate bucket and are never tabulated.

* **Reading development rows.** `split.load` is the only sanctioned reader.
  It reads `development/` and nothing else; the name of the sealed directory
  appears nowhere in `split.py`. It filters `started_at < DEVELOPMENT_END`
  again at read time (and, when one split is asked for, that split's days)
  and runs `assert_development` on what comes back. Asked for any split but
  train/val/test, it raises `HoldoutError`, a `HoldoutViolation`.
* **Reading the sealed directory.** Only a scorer listed in
  `holdout.READERS` may read it. No in-match scorer exists yet, so none is
  listed. `extract.py`, as the writer, does touch it in two narrow ways:
  * on resume it reads the sealed `match_index` key columns (match id, start
    time, raw id, content hash) to rebuild the set of matches already
    extracted;
  * `row_counts` reads Parquet metadata to count rows (no rows read).
* **The extractor and the database.** The extractor reads `raw_response`
  directly, which the guarded connection refuses by design. It is exempt as
  extraction only: it fits and scores nothing.

`test/test_inmatch_sealed.py` enforces the file rules by scanning every
module in `valwr/`, `tools/` and `test/`:

* any module that reads Parquet and points at the in-match extraction fails,
  unless it is `split.py` or `extract.py`;
* any module that names the sealed directory fails, unless it is
  `extract.py`, a `holdout.READERS` scorer, or an in-match test on a
  synthetic extraction in a temporary directory;
* planted offenders prove that the scanner fires.

`test/test_holdout.py` covers the restricted holdout names, and
`test/test_inmatch_split.py` covers the loader. That is static and fixture
coverage of the code in this repository. It cannot stop someone opening the
files by hand.

The first (v3) extraction wrote development and later rows into the same
flat directories. That copy was moved, unread, to `sealed/_v3_flat/` and is
due for deletion once approved. No analysis reads it.

Nothing in this document was fitted, tuned or tabulated on holdout matches.

**Exploratory exposure, disclosed.** Before the loader existed, ad-hoc
probes read raw responses without a time filter. Nothing was fitted or
tuned from them, but they did look at holdout-period data:

* One script printed a December 2026 match (raw id 55000) in full, round
  winners included.
* Two scripts tallied result types, side evidence and `winning_team_role`
  agreement over about 2,700 matches sampled across raw ids 1,000-55,000,
  a mix of development and holdout matches.
* Two counts were taken on the `matches` table: matches at or after
  `DEVELOPMENT_END` (30,523), and a monthly histogram of match counts that
  runs through December 2026.

Those probes were the first sign that Red always attacks first, that empty
results are defender wins and that surrender rounds are padding. Every number in
this document was then recomputed from development data through the
loader.

Epoch 1 (eligible development matches):

| split | started_at | matches | calendar days with matches | pre-round states | played rounds |
|---|---|---|---|---|---|
| train | < `TRAIN_END` (2026-11-05) | 84,228 | 518 | 1,740,469 | 1,737,119 |
| val | [`TRAIN_END`, `VAL_END` = 2026-11-29) | 36,840 | 24 | 767,713 | 766,553 |
| dev-test | [`VAL_END`, `DEVELOPMENT_END`) | 40,306 | 9 | 834,943 | 833,517 |

Dev-test spans only **9 calendar days**. The 7-day block bootstrap has
barely two blocks to resample there, so its SEs are rough. Treat the
dev-test column as a check on val, not as an independent estimate.

## Baselines

`valwr/inmatch/baselines.py`, run by `tools/inmatch_baselines.py`. Every
model is fitted on train and reported on val and dev-test. Smoothing
constants were fixed before seeing any results.

**Match outcome**, scored from the state before each round:

* **B0** always predicts 0.5.
* **B1** is a smoothed table of (own score, opponent score, own side next
  round, map). Each map cell shrinks toward its all-maps cell (pseudo-count
  200). Each all-maps cell shrinks toward a no-intercept logistic prior on
  features that flip sign with the perspective (pseudo-count 20). Overtime
  scores collapse onto 12-12 (14-15 becomes 12-13). The table is fitted on
  both teams' view of every state. B1 is therefore exactly symmetric:
  p(a, b, attacking) = 1 - p(b, a, defending). A table keyed on Blue/Red
  would not be, because Red attacks first in every match and team colour
  would stand in for side. Evaluation uses one fixed, arbitrary team per
  match, chosen by a hash of the match id.
* **B2**, B1 with the pre-match model's probability as a prior, is **not
  built**. No out-of-sample pre-match probability exists per development
  match. Scoring `models/model.joblib` on matches inside its own training
  window would leak its in-sample fit into B2. Doing B2 properly needs the
  pre-match builder's walk-forward or holdout predictions. With a pre-match
  AUC of ~0.55 its expected contribution is small.

**Round outcome**, predicted from the attackers' side:

* **R0** is the attacker win rate by map, shrunk toward the global rate.
* **R1** is a logistic regression on the round-start loadout difference
  and remaining-credit difference (both in thousands), the loadout
  difference times a pistol-round flag, the pistol flag, a missing-economy
  flag and map. The side is the perspective itself.

**Uncertainty.** A match contributes about 20 rows, so rows are not
independent. Every ± below is the larger of two calendar bootstraps from
`valwr.model.evaluate`, the same ones the pre-match gate uses: one resamples
whole days, the other is a 7-day moving block. All of a match's rows share
its start time, so resampling days keeps each match whole and also keeps
the day-level dependence. The test suite checks that repeating every row
twenty times leaves the SE unchanged. The `B1-B0` and `R1-R0` columns are
paired: they are the clustered SE of the per-row difference. Log loss,
Brier and accuracy use 1,000 draws; AUC and ECE use 100, because each draw
re-sorts. Every table prints its day count.

**Read the per-state tables, not the pooled line.** Pooled metrics are
inflated by late, lopsided states that any table gets right.

### Summary

| | val log loss | dev-test log loss | val AUC | dev-test AUC |
|---|---|---|---|---|
| B0 (0.5), match | 0.6931 | 0.6931 | 0.500 | 0.500 |
| B1 (score table), match | 0.5237 ± 0.0035 | 0.5250 ± 0.0025 | 0.811 ± 0.003 | 0.809 ± 0.002 |
| R0 (attacker rate by map), round | 0.6929 ± 0.0000 | 0.6928 ± 0.0000 | 0.514 ± 0.001 | 0.515 ± 0.001 |
| R1 (economy logistic), round | 0.6512 ± 0.0004 | 0.6515 ± 0.0002 | 0.657 ± 0.001 | 0.657 ± 0.000 |

How to read these:

* **B1's pooled 0.81 AUC is mostly late, lopsided states.** At 0-0 B1
  equals B0 (AUC 0.501 val, 0.502 test). Then:
  * 1-3 rounds played: 0.66 / 0.65;
  * 10-12 played: 0.84;
  * 16-18 played: 0.90;
  * score difference 6 or more: 0.98.

  At a level score (difference 0) the table is barely better than a coin:
  log loss 0.6928 against 0.6931, AUC 0.52. That is where a better model
  has room.
* **The side and the map alone say almost nothing about a round.**
  Attackers win 49.5% of train rounds, and R0's AUC is 0.51.
* **Round-start economy is a real signal: R1 reaches AUC 0.66.**
  * It is strongest right after a pistol round (rounds 1-3, AUC 0.75) and
    right after the half (13-15, AUC 0.74), when buys diverge most.
  * It is weakest in overtime (0.52-0.53), where both teams get the same
    credits.
  * R1's ECE (about 0.01-0.025 within score states) shows mild
    miscalibration that a later model should fix.
* **B1 is well calibrated:** ECE of 0.003 to 0.012 in every state group.

### Full tables

#### match outcome, val, by pooled

| group | matches | days | rows | B0 log_loss | B0 brier | B0 auc | B0 accuracy | B0 ece | B1 log_loss | B1 brier | B1 auc | B1 accuracy | B1 ece | B1-B0 log_loss |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 36,840 | 24 | 767,713 | 0.6931 ± 0.0000 | 0.2500 ± 0.0000 | 0.5000 ± 0.0000 | 0.5000 ± 0.0000 | 0.0003 ± 0.0023 | 0.5237 ± 0.0035 | 0.1771 ± 0.0014 | 0.8105 ± 0.0030 | 0.7231 ± 0.0029 | 0.0029 ± 0.0023 | -0.1695 ± 0.0035 |

#### match outcome, val, by rounds_played

| group | matches | days | rows | B0 log_loss | B0 brier | B0 auc | B0 accuracy | B0 ece | B1 log_loss | B1 brier | B1 auc | B1 accuracy | B1 ece | B1-B0 log_loss |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 36,840 | 24 | 36,840 | 0.6931 ± 0.0000 | 0.2500 ± 0.0000 | 0.5000 ± 0.0000 | 0.5000 ± 0.0000 | 0.0002 ± 0.0019 | 0.6932 ± 0.0001 | 0.2500 ± 0.0000 | 0.5007 ± 0.0033 | 0.5008 ± 0.0037 | 0.0030 ± 0.0028 | 0.0000 ± 0.0001 |
| 1-3 | 36,840 | 24 | 110,520 | 0.6931 ± 0.0000 | 0.2500 ± 0.0000 | 0.5000 ± 0.0000 | 0.5000 ± 0.0000 | 0.0002 ± 0.0019 | 0.6538 ± 0.0019 | 0.2308 ± 0.0009 | 0.6567 ± 0.0034 | 0.6245 ± 0.0031 | 0.0052 ± 0.0029 | -0.0394 ± 0.0019 |
| 4-6 | 36,840 | 24 | 110,244 | 0.6931 ± 0.0000 | 0.2500 ± 0.0000 | 0.5000 ± 0.0000 | 0.5000 ± 0.0000 | 0.0003 ± 0.0019 | 0.5963 ± 0.0020 | 0.2049 ± 0.0009 | 0.7441 ± 0.0023 | 0.6781 ± 0.0023 | 0.0061 ± 0.0022 | -0.0969 ± 0.0020 |
| 7-9 | 36,557 | 24 | 109,510 | 0.6931 ± 0.0000 | 0.2500 ± 0.0000 | 0.5000 ± 0.0000 | 0.5000 ± 0.0000 | 0.0003 ± 0.0019 | 0.5403 ± 0.0033 | 0.1818 ± 0.0015 | 0.8011 ± 0.0030 | 0.7251 ± 0.0029 | 0.0058 ± 0.0028 | -0.1528 ± 0.0033 |
| 10-12 | 36,399 | 24 | 109,096 | 0.6931 ± 0.0000 | 0.2500 ± 0.0000 | 0.5000 ± 0.0000 | 0.5000 ± 0.0000 | 0.0003 ± 0.0018 | 0.4867 ± 0.0040 | 0.1613 ± 0.0016 | 0.8438 ± 0.0029 | 0.7584 ± 0.0028 | 0.0035 ± 0.0026 | -0.2065 ± 0.0040 |
| 13-15 | 35,923 | 24 | 105,420 | 0.6931 ± 0.0000 | 0.2500 ± 0.0000 | 0.5000 ± 0.0000 | 0.5000 ± 0.0000 | 0.0002 ± 0.0020 | 0.4323 ± 0.0058 | 0.1417 ± 0.0023 | 0.8792 ± 0.0037 | 0.7911 ± 0.0036 | 0.0038 ± 0.0017 | -0.2608 ± 0.0058 |
| 16-18 | 32,722 | 24 | 90,980 | 0.6931 ± 0.0000 | 0.2500 ± 0.0000 | 0.5000 ± 0.0000 | 0.5000 ± 0.0000 | 0.0009 ± 0.0035 | 0.4012 ± 0.0060 | 0.1298 ± 0.0022 | 0.8978 ± 0.0034 | 0.8111 ± 0.0037 | 0.0047 ± 0.0017 | -0.2919 ± 0.0060 |
| 19-21 | 24,489 | 24 | 62,088 | 0.6931 ± 0.0000 | 0.2500 ± 0.0000 | 0.5000 ± 0.0000 | 0.5000 ± 0.0000 | 0.0026 ± 0.0040 | 0.4238 ± 0.0058 | 0.1366 ± 0.0020 | 0.8859 ± 0.0032 | 0.8042 ± 0.0036 | 0.0041 ± 0.0024 | -0.2693 ± 0.0058 |
| 22-23 | 12,589 | 24 | 20,799 | 0.6931 ± 0.0000 | 0.2500 ± 0.0000 | 0.5000 ± 0.0000 | 0.5000 ± 0.0000 | 0.0034 ± 0.0043 | 0.5116 ± 0.0059 | 0.1673 ± 0.0025 | 0.8224 ± 0.0052 | 0.7521 ± 0.0065 | 0.0063 ± 0.0070 | -0.1815 ± 0.0059 |
| OT | 3,784 | 24 | 12,216 | 0.6931 ± 0.0000 | 0.2500 ± 0.0000 | 0.5000 ± 0.0000 | 0.5000 ± 0.0000 | 0.0082 ± 0.0073 | 0.5883 ± 0.0037 | 0.2013 ± 0.0016 | 0.7340 ± 0.0055 | 0.6566 ± 0.0056 | 0.0115 ± 0.0050 | -0.1048 ± 0.0037 |

#### match outcome, val, by abs_score_diff

| group | matches | days | rows | B0 log_loss | B0 brier | B0 auc | B0 accuracy | B0 ece | B1 log_loss | B1 brier | B1 auc | B1 accuracy | B1 ece | B1-B0 log_loss |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 36,840 | 24 | 113,214 | 0.6931 ± 0.0000 | 0.2500 ± 0.0000 | 0.5000 ± 0.0000 | 0.5000 ± 0.0000 | 0.0008 ± 0.0022 | 0.6928 ± 0.0002 | 0.2498 ± 0.0001 | 0.5158 ± 0.0031 | 0.5103 ± 0.0022 | 0.0035 ± 0.0022 | -0.0003 ± 0.0002 |
| 1 | 36,840 | 24 | 181,904 | 0.6931 ± 0.0000 | 0.2500 ± 0.0000 | 0.5000 ± 0.0000 | 0.5000 ± 0.0000 | 0.0020 ± 0.0023 | 0.6595 ± 0.0011 | 0.2337 ± 0.0005 | 0.6409 ± 0.0022 | 0.6143 ± 0.0023 | 0.0036 ± 0.0024 | -0.0336 ± 0.0011 |
| 2 | 36,835 | 24 | 142,384 | 0.6931 ± 0.0000 | 0.2500 ± 0.0000 | 0.5000 ± 0.0000 | 0.5000 ± 0.0000 | 0.0024 ± 0.0024 | 0.6064 ± 0.0028 | 0.2087 ± 0.0013 | 0.7231 ± 0.0035 | 0.6946 ± 0.0033 | 0.0047 ± 0.0025 | -0.0868 ± 0.0028 |
| 3 | 36,034 | 24 | 104,926 | 0.6931 ± 0.0000 | 0.2500 ± 0.0000 | 0.5000 ± 0.0000 | 0.5000 ± 0.0000 | 0.0010 ± 0.0033 | 0.5097 ± 0.0062 | 0.1655 ± 0.0026 | 0.8138 ± 0.0049 | 0.7853 ± 0.0046 | 0.0038 ± 0.0035 | -0.1835 ± 0.0062 |
| 4-5 | 32,655 | 24 | 135,928 | 0.6931 ± 0.0000 | 0.2500 ± 0.0000 | 0.5000 ± 0.0000 | 0.5000 ± 0.0000 | 0.0008 ± 0.0048 | 0.3696 ± 0.0075 | 0.1094 ± 0.0028 | 0.9013 ± 0.0036 | 0.8712 ± 0.0037 | 0.0030 ± 0.0031 | -0.3235 ± 0.0075 |
| 6+ | 19,857 | 24 | 89,357 | 0.6931 ± 0.0000 | 0.2500 ± 0.0000 | 0.5000 ± 0.0000 | 0.5000 ± 0.0000 | 0.0059 ± 0.0040 | 0.1516 ± 0.0040 | 0.0363 ± 0.0012 | 0.9777 ± 0.0010 | 0.9614 ± 0.0013 | 0.0004 ± 0.0012 | -0.5415 ± 0.0040 |

#### match outcome, test, by pooled

| group | matches | days | rows | B0 log_loss | B0 brier | B0 auc | B0 accuracy | B0 ece | B1 log_loss | B1 brier | B1 auc | B1 accuracy | B1 ece | B1-B0 log_loss |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 40,306 | 9 | 834,943 | 0.6931 ± 0.0000 | 0.2500 ± 0.0000 | 0.5000 ± 0.0000 | 0.5000 ± 0.0000 | 0.0057 ± 0.0026 | 0.5250 ± 0.0025 | 0.1778 ± 0.0010 | 0.8090 ± 0.0023 | 0.7216 ± 0.0020 | 0.0053 ± 0.0014 | -0.1681 ± 0.0025 |

#### match outcome, test, by rounds_played

| group | matches | days | rows | B0 log_loss | B0 brier | B0 auc | B0 accuracy | B0 ece | B1 log_loss | B1 brier | B1 auc | B1 accuracy | B1 ece | B1-B0 log_loss |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 40,306 | 9 | 40,306 | 0.6931 ± 0.0000 | 0.2500 ± 0.0000 | 0.5000 ± 0.0000 | 0.5000 ± 0.0000 | 0.0053 ± 0.0026 | 0.6931 ± 0.0001 | 0.2500 ± 0.0000 | 0.5023 ± 0.0038 | 0.5003 ± 0.0025 | 0.0053 ± 0.0022 | -0.0000 ± 0.0001 |
| 1-3 | 40,306 | 9 | 120,918 | 0.6931 ± 0.0000 | 0.2500 ± 0.0000 | 0.5000 ± 0.0000 | 0.5000 ± 0.0000 | 0.0053 ± 0.0026 | 0.6549 ± 0.0014 | 0.2314 ± 0.0007 | 0.6544 ± 0.0025 | 0.6220 ± 0.0023 | 0.0074 ± 0.0016 | -0.0383 ± 0.0014 |
| 4-6 | 40,306 | 9 | 120,538 | 0.6931 ± 0.0000 | 0.2500 ± 0.0000 | 0.5000 ± 0.0000 | 0.5000 ± 0.0000 | 0.0053 ± 0.0027 | 0.5970 ± 0.0021 | 0.2053 ± 0.0009 | 0.7431 ± 0.0025 | 0.6775 ± 0.0021 | 0.0071 ± 0.0018 | -0.0961 ± 0.0021 |
| 7-9 | 39,912 | 9 | 119,501 | 0.6931 ± 0.0000 | 0.2500 ± 0.0000 | 0.5000 ± 0.0000 | 0.5000 ± 0.0000 | 0.0055 ± 0.0028 | 0.5403 ± 0.0031 | 0.1819 ± 0.0012 | 0.8009 ± 0.0028 | 0.7253 ± 0.0026 | 0.0061 ± 0.0017 | -0.1529 ± 0.0031 |
| 10-12 | 39,701 | 9 | 118,963 | 0.6931 ± 0.0000 | 0.2500 ± 0.0000 | 0.5000 ± 0.0000 | 0.5000 ± 0.0000 | 0.0056 ± 0.0028 | 0.4889 ± 0.0032 | 0.1622 ± 0.0013 | 0.8421 ± 0.0025 | 0.7578 ± 0.0028 | 0.0052 ± 0.0016 | -0.2043 ± 0.0032 |
| 13-15 | 39,112 | 9 | 114,592 | 0.6931 ± 0.0000 | 0.2500 ± 0.0000 | 0.5000 ± 0.0000 | 0.5000 ± 0.0000 | 0.0057 ± 0.0027 | 0.4343 ± 0.0031 | 0.1426 ± 0.0012 | 0.8777 ± 0.0021 | 0.7894 ± 0.0024 | 0.0062 ± 0.0012 | -0.2589 ± 0.0031 |
| 16-18 | 35,391 | 9 | 98,414 | 0.6931 ± 0.0000 | 0.2500 ± 0.0000 | 0.5000 ± 0.0000 | 0.5000 ± 0.0000 | 0.0057 ± 0.0026 | 0.4051 ± 0.0040 | 0.1315 ± 0.0014 | 0.8953 ± 0.0023 | 0.8059 ± 0.0028 | 0.0045 ± 0.0012 | -0.2880 ± 0.0040 |
| 19-21 | 26,465 | 9 | 66,895 | 0.6931 ± 0.0000 | 0.2500 ± 0.0000 | 0.5000 ± 0.0000 | 0.5000 ± 0.0000 | 0.0077 ± 0.0024 | 0.4228 ± 0.0044 | 0.1362 ± 0.0015 | 0.8867 ± 0.0024 | 0.8035 ± 0.0027 | 0.0059 ± 0.0012 | -0.2704 ± 0.0044 |
| 22-23 | 13,437 | 9 | 22,210 | 0.6931 ± 0.0000 | 0.2500 ± 0.0000 | 0.5000 ± 0.0000 | 0.5000 ± 0.0000 | 0.0086 ± 0.0041 | 0.5076 ± 0.0046 | 0.1656 ± 0.0019 | 0.8254 ± 0.0030 | 0.7547 ± 0.0025 | 0.0107 ± 0.0020 | -0.1856 ± 0.0046 |
| OT | 3,955 | 9 | 12,606 | 0.6931 ± 0.0000 | 0.2500 ± 0.0000 | 0.5000 ± 0.0000 | 0.5000 ± 0.0000 | 0.0001 ± 0.0048 | 0.5845 ± 0.0058 | 0.1997 ± 0.0024 | 0.7400 ± 0.0052 | 0.6610 ± 0.0035 | 0.0077 ± 0.0034 | -0.1086 ± 0.0058 |

#### match outcome, test, by abs_score_diff

| group | matches | days | rows | B0 log_loss | B0 brier | B0 auc | B0 accuracy | B0 ece | B1 log_loss | B1 brier | B1 auc | B1 accuracy | B1 ece | B1-B0 log_loss |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 40,306 | 9 | 123,258 | 0.6931 ± 0.0000 | 0.2500 ± 0.0000 | 0.5000 ± 0.0000 | 0.5000 ± 0.0000 | 0.0024 ± 0.0019 | 0.6929 ± 0.0001 | 0.2499 ± 0.0001 | 0.5141 ± 0.0027 | 0.5086 ± 0.0024 | 0.0052 ± 0.0023 | -0.0003 ± 0.0001 |
| 1 | 40,306 | 9 | 197,633 | 0.6931 ± 0.0000 | 0.2500 ± 0.0000 | 0.5000 ± 0.0000 | 0.5000 ± 0.0000 | 0.0026 ± 0.0020 | 0.6595 ± 0.0008 | 0.2337 ± 0.0004 | 0.6406 ± 0.0017 | 0.6141 ± 0.0015 | 0.0037 ± 0.0016 | -0.0337 ± 0.0008 |
| 2 | 40,301 | 9 | 154,581 | 0.6931 ± 0.0000 | 0.2500 ± 0.0000 | 0.5000 ± 0.0000 | 0.5000 ± 0.0000 | 0.0040 ± 0.0024 | 0.6075 ± 0.0021 | 0.2092 ± 0.0010 | 0.7219 ± 0.0028 | 0.6930 ± 0.0025 | 0.0067 ± 0.0019 | -0.0857 ± 0.0021 |
| 3 | 39,447 | 9 | 113,958 | 0.6931 ± 0.0000 | 0.2500 ± 0.0000 | 0.5000 ± 0.0000 | 0.5000 ± 0.0000 | 0.0062 ± 0.0023 | 0.5145 ± 0.0042 | 0.1677 ± 0.0018 | 0.8099 ± 0.0033 | 0.7811 ± 0.0033 | 0.0084 ± 0.0025 | -0.1786 ± 0.0042 |
| 4-5 | 35,732 | 9 | 147,618 | 0.6931 ± 0.0000 | 0.2500 ± 0.0000 | 0.5000 ± 0.0000 | 0.5000 ± 0.0000 | 0.0109 ± 0.0030 | 0.3755 ± 0.0057 | 0.1117 ± 0.0022 | 0.8988 ± 0.0029 | 0.8680 ± 0.0030 | 0.0068 ± 0.0016 | -0.3177 ± 0.0057 |
| 6+ | 21,700 | 9 | 97,895 | 0.6931 ± 0.0000 | 0.2500 ± 0.0000 | 0.5000 ± 0.0000 | 0.5000 ± 0.0000 | 0.0102 ± 0.0046 | 0.1497 ± 0.0042 | 0.0358 ± 0.0011 | 0.9785 ± 0.0011 | 0.9619 ± 0.0012 | 0.0029 ± 0.0011 | -0.5434 ± 0.0042 |

#### round outcome, val, by pooled

| group | matches | days | rows | R0 log_loss | R0 brier | R0 auc | R0 accuracy | R0 ece | R1 log_loss | R1 brier | R1 auc | R1 accuracy | R1 ece | R1-R0 log_loss |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 36,840 | 24 | 766,553 | 0.6929 ± 0.0000 | 0.2499 ± 0.0000 | 0.5136 ± 0.0008 | 0.5116 ± 0.0007 | 0.0013 ± 0.0005 | 0.6512 ± 0.0004 | 0.2300 ± 0.0002 | 0.6571 ± 0.0007 | 0.6057 ± 0.0005 | 0.0091 ± 0.0005 | -0.0416 ± 0.0004 |

#### round outcome, val, by rounds_played

| group | matches | days | rows | R0 log_loss | R0 brier | R0 auc | R0 accuracy | R0 ece | R1 log_loss | R1 brier | R1 auc | R1 accuracy | R1 ece | R1-R0 log_loss |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 36,840 | 24 | 36,840 | 0.6930 ± 0.0002 | 0.2499 ± 0.0001 | 0.5095 ± 0.0032 | 0.5104 ± 0.0025 | 0.0184 ± 0.0033 | 0.6909 ± 0.0004 | 0.2489 ± 0.0002 | 0.5297 ± 0.0042 | 0.5272 ± 0.0030 | 0.0020 ± 0.0021 | -0.0022 ± 0.0004 |
| 1-3 | 36,840 | 24 | 110,520 | 0.6928 ± 0.0001 | 0.2498 ± 0.0001 | 0.5149 ± 0.0021 | 0.5106 ± 0.0017 | 0.0108 ± 0.0018 | 0.5966 ± 0.0016 | 0.2046 ± 0.0007 | 0.7471 ± 0.0021 | 0.6798 ± 0.0014 | 0.0219 ± 0.0019 | -0.0962 ± 0.0016 |
| 4-6 | 36,756 | 24 | 109,961 | 0.6930 ± 0.0001 | 0.2499 ± 0.0001 | 0.5115 ± 0.0022 | 0.5099 ± 0.0018 | 0.0030 ± 0.0013 | 0.6621 ± 0.0011 | 0.2349 ± 0.0005 | 0.6404 ± 0.0018 | 0.5972 ± 0.0014 | 0.0207 ± 0.0011 | -0.0308 ± 0.0010 |
| 7-9 | 36,504 | 24 | 109,352 | 0.6929 ± 0.0001 | 0.2499 ± 0.0000 | 0.5133 ± 0.0021 | 0.5122 ± 0.0020 | 0.0010 ± 0.0017 | 0.6647 ± 0.0007 | 0.2362 ± 0.0003 | 0.6337 ± 0.0015 | 0.5931 ± 0.0012 | 0.0140 ± 0.0012 | -0.0282 ± 0.0007 |
| 10-12 | 36,361 | 24 | 108,755 | 0.6930 ± 0.0001 | 0.2499 ± 0.0000 | 0.5106 ± 0.0014 | 0.5102 ± 0.0013 | 0.0081 ± 0.0014 | 0.6802 ± 0.0006 | 0.2436 ± 0.0003 | 0.5860 ± 0.0019 | 0.5580 ± 0.0015 | 0.0138 ± 0.0013 | -0.0128 ± 0.0006 |
| 13-15 | 35,721 | 24 | 105,104 | 0.6928 ± 0.0001 | 0.2498 ± 0.0001 | 0.5157 ± 0.0029 | 0.5127 ± 0.0021 | 0.0091 ± 0.0013 | 0.6032 ± 0.0013 | 0.2076 ± 0.0006 | 0.7387 ± 0.0018 | 0.6746 ± 0.0014 | 0.0187 ± 0.0013 | -0.0896 ± 0.0013 |
| 16-18 | 32,695 | 24 | 90,925 | 0.6928 ± 0.0001 | 0.2498 ± 0.0000 | 0.5138 ± 0.0018 | 0.5126 ± 0.0013 | 0.0007 ± 0.0012 | 0.6657 ± 0.0009 | 0.2366 ± 0.0004 | 0.6333 ± 0.0018 | 0.5934 ± 0.0013 | 0.0213 ± 0.0014 | -0.0271 ± 0.0009 |
| 19-21 | 24,487 | 24 | 62,082 | 0.6926 ± 0.0002 | 0.2497 ± 0.0001 | 0.5184 ± 0.0036 | 0.5159 ± 0.0019 | 0.0060 ± 0.0023 | 0.6743 ± 0.0010 | 0.2408 ± 0.0005 | 0.6097 ± 0.0021 | 0.5739 ± 0.0019 | 0.0252 ± 0.0023 | -0.0182 ± 0.0009 |
| 22-23 | 12,589 | 24 | 20,798 | 0.6925 ± 0.0002 | 0.2497 ± 0.0001 | 0.5198 ± 0.0034 | 0.5143 ± 0.0031 | 0.0043 ± 0.0027 | 0.6790 ± 0.0013 | 0.2430 ± 0.0006 | 0.5971 ± 0.0031 | 0.5655 ± 0.0026 | 0.0235 ± 0.0027 | -0.0135 ± 0.0013 |
| OT | 3,784 | 24 | 12,216 | 0.6932 ± 0.0003 | 0.2500 ± 0.0001 | 0.5066 ± 0.0055 | 0.5057 ± 0.0035 | 0.0093 ± 0.0026 | 0.6907 ± 0.0007 | 0.2488 ± 0.0004 | 0.5241 ± 0.0054 | 0.5170 ± 0.0056 | 0.0100 ± 0.0044 | -0.0025 ± 0.0007 |

#### round outcome, val, by abs_score_diff

| group | matches | days | rows | R0 log_loss | R0 brier | R0 auc | R0 accuracy | R0 ece | R1 log_loss | R1 brier | R1 auc | R1 accuracy | R1 ece | R1-R0 log_loss |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 36,840 | 24 | 113,209 | 0.6931 ± 0.0001 | 0.2500 ± 0.0000 | 0.5095 ± 0.0016 | 0.5081 ± 0.0012 | 0.0048 ± 0.0011 | 0.6663 ± 0.0006 | 0.2371 ± 0.0003 | 0.6181 ± 0.0017 | 0.5775 ± 0.0012 | 0.0079 ± 0.0011 | -0.0268 ± 0.0006 |
| 1 | 36,840 | 24 | 181,887 | 0.6929 ± 0.0001 | 0.2499 ± 0.0000 | 0.5129 ± 0.0019 | 0.5108 ± 0.0015 | 0.0021 ± 0.0014 | 0.6277 ± 0.0009 | 0.2192 ± 0.0004 | 0.6981 ± 0.0014 | 0.6331 ± 0.0010 | 0.0183 ± 0.0010 | -0.0652 ± 0.0010 |
| 2 | 36,828 | 24 | 142,344 | 0.6929 ± 0.0001 | 0.2499 ± 0.0001 | 0.5124 ± 0.0019 | 0.5101 ± 0.0017 | 0.0031 ± 0.0015 | 0.6674 ± 0.0009 | 0.2375 ± 0.0004 | 0.6262 ± 0.0020 | 0.5856 ± 0.0014 | 0.0182 ± 0.0014 | -0.0255 ± 0.0009 |
| 3 | 35,997 | 24 | 104,864 | 0.6926 ± 0.0001 | 0.2498 ± 0.0001 | 0.5179 ± 0.0023 | 0.5147 ± 0.0017 | 0.0017 ± 0.0013 | 0.6429 ± 0.0011 | 0.2261 ± 0.0005 | 0.6747 ± 0.0022 | 0.6199 ± 0.0016 | 0.0136 ± 0.0021 | -0.0497 ± 0.0012 |
| 4-5 | 32,500 | 24 | 135,540 | 0.6928 ± 0.0001 | 0.2498 ± 0.0000 | 0.5152 ± 0.0015 | 0.5131 ± 0.0013 | 0.0017 ± 0.0011 | 0.6572 ± 0.0007 | 0.2327 ± 0.0003 | 0.6470 ± 0.0016 | 0.6004 ± 0.0015 | 0.0079 ± 0.0015 | -0.0355 ± 0.0008 |
| 6+ | 19,735 | 24 | 88,709 | 0.6928 ± 0.0001 | 0.2498 ± 0.0001 | 0.5144 ± 0.0025 | 0.5143 ± 0.0022 | 0.0053 ± 0.0016 | 0.6550 ± 0.0009 | 0.2316 ± 0.0004 | 0.6540 ± 0.0020 | 0.6094 ± 0.0026 | 0.0039 ± 0.0016 | -0.0378 ± 0.0009 |

#### round outcome, test, by pooled

| group | matches | days | rows | R0 log_loss | R0 brier | R0 auc | R0 accuracy | R0 ece | R1 log_loss | R1 brier | R1 auc | R1 accuracy | R1 ece | R1-R0 log_loss |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 40,306 | 9 | 833,517 | 0.6928 ± 0.0000 | 0.2498 ± 0.0000 | 0.5147 ± 0.0008 | 0.5114 ± 0.0007 | 0.0015 ± 0.0007 | 0.6515 ± 0.0002 | 0.2301 ± 0.0001 | 0.6569 ± 0.0003 | 0.6057 ± 0.0003 | 0.0080 ± 0.0006 | -0.0414 ± 0.0002 |

#### round outcome, test, by rounds_played

| group | matches | days | rows | R0 log_loss | R0 brier | R0 auc | R0 accuracy | R0 ece | R1 log_loss | R1 brier | R1 auc | R1 accuracy | R1 ece | R1-R0 log_loss |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 40,306 | 9 | 40,306 | 0.6931 ± 0.0001 | 0.2500 ± 0.0001 | 0.5069 ± 0.0023 | 0.5093 ± 0.0024 | 0.0206 ± 0.0019 | 0.6907 ± 0.0003 | 0.2488 ± 0.0001 | 0.5282 ± 0.0024 | 0.5270 ± 0.0026 | 0.0019 ± 0.0015 | -0.0024 ± 0.0003 |
| 1-3 | 40,306 | 9 | 120,918 | 0.6929 ± 0.0001 | 0.2499 ± 0.0001 | 0.5138 ± 0.0022 | 0.5099 ± 0.0022 | 0.0085 ± 0.0015 | 0.5984 ± 0.0009 | 0.2054 ± 0.0004 | 0.7453 ± 0.0012 | 0.6801 ± 0.0009 | 0.0230 ± 0.0010 | -0.0945 ± 0.0009 |
| 4-6 | 40,210 | 9 | 120,144 | 0.6928 ± 0.0001 | 0.2498 ± 0.0000 | 0.5157 ± 0.0016 | 0.5118 ± 0.0014 | 0.0035 ± 0.0013 | 0.6631 ± 0.0006 | 0.2354 ± 0.0003 | 0.6383 ± 0.0011 | 0.5955 ± 0.0011 | 0.0211 ± 0.0010 | -0.0297 ± 0.0007 |
| 7-9 | 39,826 | 9 | 119,291 | 0.6927 ± 0.0001 | 0.2498 ± 0.0001 | 0.5167 ± 0.0020 | 0.5136 ± 0.0017 | 0.0041 ± 0.0007 | 0.6640 ± 0.0005 | 0.2358 ± 0.0002 | 0.6349 ± 0.0010 | 0.5937 ± 0.0009 | 0.0118 ± 0.0009 | -0.0287 ± 0.0005 |
| 10-12 | 39,652 | 9 | 118,527 | 0.6929 ± 0.0001 | 0.2499 ± 0.0000 | 0.5127 ± 0.0014 | 0.5103 ± 0.0010 | 0.0046 ± 0.0007 | 0.6799 ± 0.0004 | 0.2435 ± 0.0002 | 0.5878 ± 0.0012 | 0.5578 ± 0.0011 | 0.0132 ± 0.0012 | -0.0130 ± 0.0004 |
| 13-15 | 38,912 | 9 | 114,250 | 0.6929 ± 0.0001 | 0.2499 ± 0.0001 | 0.5138 ± 0.0021 | 0.5097 ± 0.0021 | 0.0105 ± 0.0021 | 0.6055 ± 0.0008 | 0.2087 ± 0.0004 | 0.7357 ± 0.0012 | 0.6717 ± 0.0011 | 0.0181 ± 0.0009 | -0.0874 ± 0.0007 |
| 16-18 | 35,375 | 9 | 98,376 | 0.6928 ± 0.0001 | 0.2498 ± 0.0001 | 0.5154 ± 0.0021 | 0.5119 ± 0.0015 | 0.0031 ± 0.0010 | 0.6666 ± 0.0009 | 0.2370 ± 0.0004 | 0.6311 ± 0.0017 | 0.5901 ± 0.0017 | 0.0236 ± 0.0015 | -0.0262 ± 0.0009 |
| 19-21 | 26,460 | 9 | 66,889 | 0.6926 ± 0.0001 | 0.2497 ± 0.0001 | 0.5188 ± 0.0020 | 0.5146 ± 0.0018 | 0.0018 ± 0.0011 | 0.6706 ± 0.0010 | 0.2390 ± 0.0005 | 0.6185 ± 0.0021 | 0.5821 ± 0.0015 | 0.0161 ± 0.0015 | -0.0220 ± 0.0009 |
| 22-23 | 13,437 | 9 | 22,210 | 0.6926 ± 0.0002 | 0.2497 ± 0.0001 | 0.5178 ± 0.0044 | 0.5139 ± 0.0030 | 0.0042 ± 0.0021 | 0.6775 ± 0.0013 | 0.2423 ± 0.0006 | 0.5988 ± 0.0040 | 0.5683 ± 0.0044 | 0.0188 ± 0.0044 | -0.0151 ± 0.0012 |
| OT | 3,955 | 9 | 12,606 | 0.6927 ± 0.0002 | 0.2498 ± 0.0001 | 0.5172 ± 0.0049 | 0.5119 ± 0.0028 | 0.0058 ± 0.0030 | 0.6898 ± 0.0008 | 0.2483 ± 0.0004 | 0.5346 ± 0.0068 | 0.5208 ± 0.0059 | 0.0048 ± 0.0034 | -0.0029 ± 0.0007 |

#### round outcome, test, by abs_score_diff

| group | matches | days | rows | R0 log_loss | R0 brier | R0 auc | R0 accuracy | R0 ece | R1 log_loss | R1 brier | R1 auc | R1 accuracy | R1 ece | R1-R0 log_loss |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 40,306 | 9 | 123,247 | 0.6930 ± 0.0000 | 0.2499 ± 0.0000 | 0.5099 ± 0.0008 | 0.5086 ± 0.0009 | 0.0044 ± 0.0009 | 0.6683 ± 0.0006 | 0.2380 ± 0.0003 | 0.6140 ± 0.0011 | 0.5745 ± 0.0013 | 0.0097 ± 0.0014 | -0.0248 ± 0.0006 |
| 1 | 40,306 | 9 | 197,612 | 0.6928 ± 0.0001 | 0.2498 ± 0.0000 | 0.5142 ± 0.0010 | 0.5114 ± 0.0008 | 0.0015 ± 0.0009 | 0.6271 ± 0.0006 | 0.2189 ± 0.0003 | 0.6994 ± 0.0010 | 0.6345 ± 0.0009 | 0.0167 ± 0.0009 | -0.0657 ± 0.0006 |
| 2 | 40,291 | 9 | 154,532 | 0.6929 ± 0.0001 | 0.2499 ± 0.0000 | 0.5146 ± 0.0010 | 0.5101 ± 0.0009 | 0.0035 ± 0.0013 | 0.6676 ± 0.0003 | 0.2376 ± 0.0001 | 0.6261 ± 0.0007 | 0.5864 ± 0.0007 | 0.0154 ± 0.0006 | -0.0252 ± 0.0003 |
| 3 | 39,390 | 9 | 113,871 | 0.6928 ± 0.0001 | 0.2498 ± 0.0000 | 0.5160 ± 0.0016 | 0.5125 ± 0.0010 | 0.0007 ± 0.0009 | 0.6427 ± 0.0011 | 0.2260 ± 0.0005 | 0.6753 ± 0.0017 | 0.6206 ± 0.0010 | 0.0102 ± 0.0014 | -0.0500 ± 0.0011 |
| 4-5 | 35,560 | 9 | 147,148 | 0.6927 ± 0.0001 | 0.2498 ± 0.0001 | 0.5172 ± 0.0021 | 0.5133 ± 0.0017 | 0.0004 ± 0.0010 | 0.6584 ± 0.0003 | 0.2333 ± 0.0001 | 0.6443 ± 0.0008 | 0.5980 ± 0.0011 | 0.0098 ± 0.0011 | -0.0343 ± 0.0003 |
| 6+ | 21,534 | 9 | 97,107 | 0.6927 ± 0.0001 | 0.2498 ± 0.0000 | 0.5171 ± 0.0017 | 0.5131 ± 0.0017 | 0.0036 ± 0.0012 | 0.6537 ± 0.0008 | 0.2310 ± 0.0004 | 0.6574 ± 0.0018 | 0.6117 ± 0.0011 | 0.0060 ± 0.0011 | -0.0390 ± 0.0008 |

## What can be served live

The local Riot client integration this project uses (`valwr/live/`) exposes
neither economy nor alive counts. The client's presence channel is
*believed* to carry the live round score, as `partyOwnerMatchScoreAllyTeam`
and `partyOwnerMatchScoreEnemyTeam`. This project does not read those
fields yet, and nothing here verifies that they exist, update per round, or
are accurate.

* **Score-state model (B1 and successors):** candidate for live serving
  once the score feed is wired up and checked against real matches. It
  needs only the score, the map and which side the user's team is on next
  round. The side follows from the round number and the starting side.
* **Economy and within-round models (R1, anything built on `events`):**
  offline replay analysis until a live source of economy and alive counts
  is shown to exist. Do not present them as live features.

## Reproducing

```
.venv/Scripts/python.exe tools/inmatch_extract.py            # full run; resumes
.venv/Scripts/python.exe tools/inmatch_extract.py --summary  # counts + QC
.venv/Scripts/python.exe tools/inmatch_baselines.py          # ~5 min, peak ~1.3 GB; tables -> baselines.md/json
.venv/Scripts/python.exe -m pytest test/test_inmatch_*.py
```
