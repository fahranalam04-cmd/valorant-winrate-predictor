# In-match win probability

The pre-match model is near its ceiling (AUC ~0.55): matchmaking makes games
even before they start. Once a match is under way the score, the sides and
the economy carry real information. This subsystem estimates win probability
*during* a match. This document covers data extraction, the match/time
split, honest baselines, the learned models (Model A for the match, Model
B for the round; "The models") and the acceptance gate that judges them
("How in-match models are judged").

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
separate sealed directory beside it. `split.DEFAULT_DIR` names the
development directory itself; the extractor and its CLI take that directory
too (`--out`), and the sealed path is built in one private function in
`extract.py`, so no public constant names the root that holds both. The
on-disk layout is unchanged. See "Split rules" for who may read which.

| dataset | grain | what it holds |
|---|---|---|
| `match_index` | one per match | start time, map, development flag, final winner and score, eligibility, surrender/overtime flags, side evidence and violation counts, data-quality counts, kept raw id, content hash |
| `dedup.parquet` | one per match | kept raw id, number of copies seen, last raw id, whether any later copy differed |
| `rounds` | one per (match, round) | **Round-start columns:** attacker, score before the round (played rounds only), and per-team economy after the buy phase (loadout, remaining credits, rifles, Operators, heavy armour, any armour, players with economy data). **Same-round columns, all prefixed `post_`:** played/valid-state flags, winner, result (inferred and raw), plant/defuse flags, times and site, first blood, kill count, distinct attackers and defenders killed, AFK players during the round. |
| `events` | one per kill / plant / defuse | round time, match time, kind, actor and victim team and 0-9 roster slot, whether the actor attacked, weapon, assist count, site |

**Round start vs. same round.** A `post_` column describes what happened
*in* that round. It is a leak in any model predicting that round.
`valwr/inmatch/features.py` holds the allow-list `ROUND_START_FEATURES` and
owns the feature frame: callers pass feature *names* to `features.load`
(which reads through `split.load`) or `features.from_matches` (raw match
objects, through the extractor), and get back a `RoundFrame` with keys,
features and same-round labels kept apart. A name outside the allow-list
raises `LeakError`. The one exception is a lag of a `post_` column from
earlier rounds of the same match (`lag{k}_post_*`, k >= 1), computed by the
builder. No function accepts a caller's frame, so a column assigned or
renamed onto the rounds cannot reach a model, and a duplicated
(match_id, round_no) raises `DuplicateRoundError` rather than letting a lag
return the same round's value. The baselines take only a `RoundFrame`. AFK is `was_afk` *during* the round, so it is a `post_`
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
responses, 298,704 duplicate copies (0 whose round winners or final score
differ from the kept copy), 43 non-competitive objects and 0 quarantined
matches. `development/` holds `match_index` 163,889 rows, `rounds` 3,439,742
and `events` 28,323,435. The run read raw ids 1-55,933, the table's maximum
when it started. A re-run extracts only what the crawler has added since.

Totals that include later matches (all match objects, all distinct
matches, rows per dataset across both areas) are no longer reported: each,
minus a development count, is a count of sealed matches. An earlier version
of this section printed them once. `--summary` now prints development row
counts and the raw-layer counters above only; the later-match quality
counters and raw totals live in the sealed directory, not in
`_checkpoint.json`. The real checkpoint still holds the old
`not_development` bucket until the extractor next runs, which moves it.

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
flags them `match_index.development = False`. Their quality counters, and
the raw totals that would give their count away, are kept in the sealed
directory rather than the shared checkpoint, and are never tabulated.

* **Reading development rows.** `split.load` is the only sanctioned reader
  (`features.load` calls it). Its `base` is the development directory, and
  it refuses the extraction root; the name of the sealed directory appears
  nowhere in `split.py`. It filters `started_at < DEVELOPMENT_END`
  again at read time (and, when one split is asked for, that split's days)
  and runs `assert_development` on what comes back. Asked for any split but
  train/val/test, it raises `HoldoutError`, a `HoldoutViolation`.
* **Reading the sealed directory.** Only a scorer listed in
  `holdout.READERS` may read it. No in-match scorer exists yet, so none is
  listed. `extract.py`, as the writer, does touch it in two narrow ways:
  * on resume it reads the sealed `match_index` key columns (match id, start
    time, raw id, content hash) to rebuild the set of matches already
    extracted;
  * it keeps the later matches' quality counters in the sealed directory.
  Its public `row_counts` covers the development directory only. Two
  private helpers count the sealed area's rows and read its counters, for
  tests on a synthetic extraction; they are allow-listed by name.
* **The extractor and the database.** The extractor reads `raw_response`
  directly, which the guarded connection refuses by design. It is exempt as
  extraction only: it fits and scores nothing.

`test/test_inmatch_sealed.py` enforces the file rules by scanning every
module in `valwr/`, `tools/` and `test/`. The rule is inverted: in-match
code and tests get rows only through `split.load`.

* Any module that references the in-match data (names `DEFAULT_DIR`,
  `DEV_SUBDIR`, `development_dir` or an extract helper returning the sealed
  path, calls `extract.run`, or holds the in-match path as a string, folded
  so `'in' + 'match'` counts) and reads Parquet fails, unless it is
  `split.py` or `extract.py`. Reading Parquet includes any pandas, pyarrow
  (`pyarrow.dataset` via a bare `import pyarrow` too), polars, duckdb or
  fastparquet reader, and calling any function in the tree that reads one.
  Those reader helpers are resolved across modules, so a helper defined
  elsewhere and called with the in-match directory is caught. Tests get no
  exemption.
* Any module that names the sealed directory fails: a string that folds to
  it (`'seal' + 'ed'` counts), an identifier containing it, or an extract
  helper that returns its path. `extract.py` and `holdout.READERS` may, and
  two tests are allow-listed by name, each with its reason.
* Climbing out of the development directory (`.parent`, `dirname`, `..`)
  fails outside `extract.py`.
* A test that points at the real extraction fails.
* Planted offenders prove that every rule fires.

The scan is static. A path or reader reached through values it cannot fold
(a computed `getattr`, `eval`, a path read from a file) is not seen.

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
and `partyOwnerMatchScoreEnemyTeam`. `valwr/live/score.py` reads
them and `tools/probe_score.py` watches a real match for them; until that has
been run, nothing here verifies that they exist, update per round, or are
accurate.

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
.venv/Scripts/python.exe tools/inmatch_baselines.py --report-dir D:/valwr/data/inmatch  # ~5 min, peak ~1.3 GB; tables -> baselines.md/json
.venv/Scripts/python.exe -m pytest test/test_inmatch_*.py
```

## The models

Two models, built on the train slice only (matches before `TRAIN_END`).
None of their numbers come from the gate's validation or dev-test slices. The
designs, the inner split and the selection rule were written to
`D:/valwr/data/inmatch-models/PREREGISTRATION.txt` before anything was
fitted. Each model has one candidate in `valwr/inmatch/candidates/`
(`match_ma2.py`, `round_mb2.py`). The candidates are ready for the gate but
the builder did not run them through it.

### Inner split and the selection rule

* **inner-train:** train matches with `started_at` < 2026-09-07 00:00 UTC
  (1788739200), 75,939 matches.
* **inner-val:** train matches in [2026-09-07, `TRAIN_END`), 8,289 matches.
  This window is 59 days. The 3 weeks suggested in the brief would hold too
  few matches because train is dense only in mid-August to early September.
* **fit()'s own hold-out:** every fit keeps the last 10% of its matches by
  start time as a calibration and early-stopping window. The window is set
  by position in time, so shifting all start times by whole weeks does not
  move it.
* **Known overlap:** in the final fit on all of train, that window is the
  last 10% of train, which lies inside inner-val, the data that chose MA-2
  and MB-2. It fits one temperature (Model A) or Platt pair and the stopping
  round (Model B). This was documented rather than moved (addendum 1 of the
  pre-registration).
* **Selection rule:** prefer the more complex design only if its paired
  inner-val log-loss gain beats 2 SE. For Model A the gain is measured on
  close states (|score difference| ≤ 2); for Model B, on all states. The SE
  is the larger of the day-clustered and 7-day-block bootstrap SEs, 1000
  draws.

### The pre-match prior

The prior comes from `valwr/inmatch/prior.py` and
`tools/inmatch_prior.py build|table`. The table is
`D:/valwr/inmatch-candidates/prior.parquet`, with
`prior.manifest.json` beside it. The manifest records the command, the
commit, the table's sha256 and each fold's `fitted_through`. Every
development match has exactly one row, with p strictly inside (0, 1).

* **Train matches:** pre-match features are rebuilt with the committed
  pipeline (`valwr/features/build.py`, feature set v1, min coverage 5),
  using norms as of 2026-08-17. Expanding folds have cutoffs 08-17, 08-24,
  08-31, 09-07 and 10-01. Fold k fits `valwr.model.train.fit_logistic` on
  train matches that started before cutoff - 60 min, and predicts matches
  from its cutoff up to the next one. Its `fitted_through` is
  cutoff - 3601 s.
* **The 60-minute gap:** a match that starts just before a cutoff can end
  after it. The gap keeps such matches out of the fold that predicts the
  matches after the cutoff. It was added in the review follow-up and moved
  priors by at most 0.104 (train-era folds) and 0.0034 (the val/dev-test
  model).
* **Validation and dev-test matches:** the same logistic, fitted on the
  committed epoch-1 matrix's train rows that started before
  `TRAIN_END` - 60 min (66,985 rows; norms as of `TRAIN_END`), with
  `fitted_through` = `TRAIN_END` - 3601 s.
* **No prior:** matches before 2026-08-17, or with too little player
  history, get p = 0.5 and `fitted_through` = 0. That is 24,619 of 161,374
  matches.
* **Known weakness:** the train folds are thin (fold 1 is fitted on about
  1,000 matches). A logistic on B1's logit and the prior's logit gives the
  prior a weight of only 0.46 on inner-train. So the train-era prior is
  over-confident, and Model A learns to shrink it. The val/dev-test prior
  comes from a model fitted on 67,000 rows and may be less over-confident.
  If so, Model A shrinks it more than it should there. That would cost a
  little accuracy on validation; it does not leak anything.
* **The tested fix, rejected:** daily folds with a 5,000-row minimum
  (smaller folds emit p = 0.5). This was pre-registered as addendum 1
  before it was run. It raised the prior's weight to 0.62 but did not help
  MA-2. Paired gain of daily over weekly folds, ×10⁻³ ± SE:
  close states -0.009 ± 0.145, all states -0.029 ± 0.104. That is short of
  the 2 SE bar, so the weekly folds stay (`prior.SCHEME`; the daily scheme
  is `tools/inmatch_prior.py --arm B`). Both arms give inner-val the same
  priors.

### Model A: P(Blue wins the match) at the start of each round

Implemented in `valwr/inmatch/match_model.py`.

**Inputs.** Only what is known when the round starts:

* the score and side;
* the map;
* the round-start economy of both teams (loadout, remaining credits,
  rifles, Operators, armour);
* aggregates over completed rounds only (kill/death rate, first bloods,
  plants, defuses, clutches, streak);
* the prior.

The model is trained on match outcomes only. It has no round sub-model
fitted on round winners.

**Surrendered matches.** A surrender leaves "phantom" rounds after the
last played round. All have `post_played` false; the first, the moment of
surrender, also has `post_state_valid` true. On train there are 3,350 surrenders (Blue surrendered 1,759 times,
Red 1,591) and 16,963 phantom rows. At the moment of surrender, every
phantom row looks the same for both teams: 5 + 5 economy rows with zero
loadout, remaining credits, rifles, Operators and armour. So the phantom
economy is a marker of "a surrender happened" and says nothing about who
surrendered. Who surrendered does show at the last played round:

| team, at the last played round | loadout | remaining credits |
|---|---|---|
| surrendered | 14,597 | 5,849 |
| won | 19,546 | 16,626 |

**What a match model sees now.** No unplayed round at all. The gate
removes every round with `post_played` false (the moment of surrender and
the padding after it) from everything a match candidate is given and from
every state it judges (`gate.PHANTOM_FILTER`). Those rounds are not
prediction points live. The builder's loader does the same through
`match_model.played_rounds`, and a test checks that it keeps exactly the
rows the gate's one-line filter keeps. Training (rounds, states and
labels), inner-val scoring and the prediction file all use played rounds
only. On train that leaves 1,737,119 states for 84,228 matches.

**How we got here.** The first models saw the moment-of-surrender row,
and MA-3 learned to use it. Its `tot_loadout` input, zero only at phantom
rounds, worked as a "match is over" flag: on inner-val, MA-3's log loss at
the 285 surrender states was 0.058, against 0.161 for MA-2. A model cannot
know this at round start. The first fix was an economy rule, and the gate
then added a check that overwrote the phantom round's economy. No rule
that cannot read `post_played` can pass such an overwrite, because made-up
economy that looks valid is indistinguishable from a played round. A
probe of MA-2 against that check failed in 3.6% of random draws. The gate
removed the rounds instead, which is why that check is gone.

**The economy rule** (`match_model._round_economy`) is kept as defence in
depth. A round's own economy is used only if it has 10 economy rows and
the two teams do not both have zero loadout. Otherwise each economy input
comes from the latest earlier usable round of the match, or is zero with
`econ_missing` set if there is none. With unplayed rounds removed, it is
dead code on the current data. On train, every played round passes the
test. In validation and dev-test, the 2,586 rows that failed it were
exactly the 2,586 phantom states the filter now removes. It reads no
`post_` column.

**Before and after the economy rule**, with surrender states still in the
data (MA-3 vs MA-2, ×10⁻³ ± SE):

| | close states | all states |
|---|---|---|
| before the rule | +0.657 ± 0.362 | +0.712 ± 0.206 |
| before, surrender states excluded | +0.586 ± 0.360 | +0.542 ± 0.204 |
| after the rule | +0.576 ± 0.382 | +0.567 ± 0.223 |
| after, surrender states excluded | +0.573 ± 0.382 | +0.564 ± 0.223 |

**Structure.** Logit = B1's score-state logit + a learned adjustment.

* B1's logit is symmetrised as (logit B1(Blue's view) - logit B1(Red's
  view)) / 2. For the fitting rows, B1 is cross-fitted over 5 time blocks.
* Every input to the adjustment is odd under a team swap and there is no
  intercept, so P(Blue) = 1 - P(Red) holds exactly.
* At round 0 the prediction is the prior itself. Later rounds use
  sigmoid(T · logit), where the temperature T is fitted on fit()'s
  hold-out window.
* **How MA-2 uses the prior.** At round 0 it returns the raw prior
  exactly; nothing fitted touches it. From round 1 on, the prior logit
  enters as three terms (alone, × rounds played / 24, and × its square).
  Their weights are fitted on train with B1's logit and the other inputs
  (L2 logistic, C = 1), then scaled by the temperature (T = 1.038 in the
  final model). The final model's effective prior weight falls from about
  0.63 at round 1 to 0.41 at round 12 and 0.25 at round 24.

**Designs.**

* **MA-1:** B1 logit + prior logit, with prior × rounds-played and
  prior × rounds-played² terms.
* **MA-2:** MA-1 + economy differences + completed-round performance +
  side × map. Fitted with an L2 logistic, C = 1.
* **MA-3:** MA-2's terms in a LightGBM model, antisymmetrised as
  ½(g(x) - g(swap x)), with init score ±B1 logit and early stopping.

**Inner-val results**, played rounds only, with the candidate's prior
(weekly folds plus the gap). B1 and B1 + prior are fitted on inner-train
played rounds too, as the gate fits them. Log loss is shown with its
day-clustered SE.

| states | model | n | log loss | AUC | ECE |
|---|---|---|---|---|---|
| all | B1 | 171,219 | 0.5128 ± 0.0042 | 0.8205 | 0.0066 |
| all | B1 + prior | 171,219 | 0.5120 ± 0.0043 | 0.8214 | 0.0069 |
| all | B1 + prior at weight 1 | 171,219 | 0.5127 ± 0.0045 | 0.8207 | 0.0061 |
| all | MA-1 | 171,219 | 0.5122 ± 0.0043 | 0.8214 | 0.0093 |
| all | **MA-2** | 171,219 | 0.5092 ± 0.0043 | 0.8239 | 0.0079 |
| all | MA-3 | 171,219 | 0.5089 ± 0.0042 | 0.8240 | 0.0080 |
| close | B1 | 95,786 | 0.6471 ± 0.0019 | 0.6687 | 0.0083 |
| close | B1 + prior | 95,786 | 0.6461 ± 0.0021 | 0.6712 | 0.0105 |
| close | B1 + prior at weight 1 | 95,786 | 0.6470 ± 0.0023 | 0.6694 | 0.0089 |
| close | MA-1 | 95,786 | 0.6461 ± 0.0020 | 0.6712 | 0.0108 |
| close | **MA-2** | 95,786 | 0.6423 ± 0.0020 | 0.6774 | 0.0081 |
| close | MA-3 | 95,786 | 0.6421 ± 0.0019 | 0.6774 | 0.0078 |

**Paired log-loss gains**, ×10⁻³ ± SE (the larger of the day and block
SEs):

| comparison | close states | all states |
|---|---|---|
| B1 + prior vs B1 | +1.07 ± 0.47 | +0.80 ± 0.34 |
| MA-1 vs B1 + prior | -0.07 ± 0.11 | -0.13 ± 0.11 |
| MA-2 vs B1 + prior | +3.71 ± 0.46 | +2.81 ± 0.38 |
| MA-2 vs B1 + prior at weight 1 | +4.61 ± 0.74 | +3.53 ± 0.55 |
| MA-1 vs B1 + prior at weight 1 | +0.83 ± 0.58 | +0.59 ± 0.42 |
| MA-2 vs B1 + prior, oracle weight | +3.70 ± 0.47 | +2.81 ± 0.38 |
| MA-1 vs B1 + prior, oracle weight | -0.08 ± 0.14 | -0.13 ± 0.13 |
| MA-3 vs B1 + prior | +3.91 ± 0.49 | +3.12 ± 0.40 |
| MA-2 vs MA-1 | +3.78 ± 0.44 | +2.94 ± 0.35 |
| MA-3 vs MA-2 | +0.21 ± 0.25 | +0.31 ± 0.20 |

**About the "B1 + prior" reference.** It is a logistic on B1's logit and
the prior's logit, with no intercept, fitted on all inner-train states. It
was added after the pre-registration because the gate now judges a match
model that declares a prior against that baseline. Two small differences
from the gate's version: the gate fits on its own perspective-team logit of
B1, and it uses Newton's method instead of C = 10⁴.

**The gate's three baselines.** A match model that declares a prior must
beat all three. Each is logit B1 + w × logit prior, both logits for the
perspective team:

1. **Fitted weight:** w (and B1's coefficient) fitted on train. This is
   the "B1 + prior" reference above.
2. **Weight 1:** nothing fitted on train-era priors. On inner-val it is
   worse than the fitted version (+0.17 ± 1.01 over B1 on close states,
   against +1.07 ± 0.47), because the prior is over-confident there.
3. **Oracle weight:** w fitted on the judged validation close states
   themselves, an oracle in the baseline's favour. Fitted the same way on
   the inner-val close states, w = 0.520 (0.464 on inner-train). MA-2
   beats it by +3.70 ± 0.47 ×10⁻³ on close states and +2.81 ± 0.38 on
   all states. MA-1 does not (-0.08 ± 0.14).

**Chosen: MA-2.**

* MA-2 beats MA-1 by 8.6 SE on close states, B1 + prior by 8.0 SE and
  B1 + prior at weight 1 by 6.2 SE and B1 + prior at the oracle weight by
  7.9 SE.
* MA-3 beats MA-2 by only 0.8 SE on close states (block SE 0.25), and
  1.5 SE on all states. The rule needs more than 2 SE, so MA-2 stands.
  With surrender states in the data the close-state gap was 1.8 SE (first
  models) and 1.5 SE (after the economy rule); most of MA-3's former edge
  came from them.
* At round 0, MA-2 is the prior by construction: log loss 0.6922, against
  0.6918 for B1 + prior, and ECE 0.019. Its gain comes from rounds ≥ 1.

**The prediction file** was regenerated with played rounds only: 1,600,070
rows for validation and dev-test. The 2,586 moment-of-surrender rows of
the earlier file are gone. On the rows both files share, it differs from
the file before this follow-up by at most 0.0070 (99th percentile 0.0026),
from the prior gap and the refit on played rounds.

### Model B: P(attackers win the round) on the gate's 10 s grid. Offline only.

Implemented in `valwr/inmatch/round_model.py`, which sets
`OFFLINE_ONLY = True`. It reads alive counts, the spike plant and the
economy, which the live client integration does not expose.

**Inputs.**

* alive counts, from `gate.state_situation`;
* whether the spike is planted, time since the plant, and the site;
* elapsed time and first blood (±1/0);
* round-start economy of attackers and defenders;
* the score, the map, and pistol and overtime flags.

**Fitting.** fit() keeps a deterministic third of the states, selected by
(t_ms // 10000 + round_no) mod 3 = 0. It needs no ids or random draws. The
last 10% of matches are held out for Platt scaling and early stopping.

**Surrendered matches.** Model B's states come from the gate's grid, which
covers played rounds only, so no state ever fell on an unplayed round. Its
inputs now also lose the unplayed rounds and any events on them, as the
gate's do (`round_model.drop_unplayed`, the gate's filter). A test checks
that this keeps the gate's rows and leaves MB-2's predictions unchanged.

**Designs.**

* **MB-1:** logistic on one-hot alive cells plus 12 terms.
* **MB-2:** LightGBM on the raw inputs plus map one-hots, deterministic and
  single-threaded.

**Reference:** the gate's situation table + R1, refitted on inner-train.

**Inner-val results** on all 1,034,958 states of 8,289 matches:

| model | log loss | AUC | ECE |
|---|---|---|---|
| table + R1 | 0.5268 ± 0.0006 | 0.8007 | 0.0028 |
| MB-1 | 0.5115 ± 0.0008 | 0.8182 | 0.0046 |
| **MB-2** | 0.5061 ± 0.0007 | 0.8223 | 0.0044 |

**Paired log-loss gains of MB-2**, ×10⁻³ ± SE:

| comparison | all | t = 0 | 0–30 s | 30–60 s | 60–90 s | 90 s+ |
|---|---|---|---|---|---|---|
| MB-2 vs table + R1 | +20.7 ± 0.5 | +4.0 ± 0.3 | +30.0 ± 0.6 | +13.6 ± 0.6 | +17.4 ± 1.0 | +65 ± 5 |
| MB-2 vs MB-1 | +5.4 ± 0.3 | | | | | |

**Chosen: MB-2**, 20 SE better than MB-1. MB-1 was slightly worse than the
reference at t = 0 (-1.2 ± 0.1 ×10⁻³).

### Departures from the pre-registration

Every way the built models differ from
`D:/valwr/data/inmatch-models/PREREGISTRATION.txt`:

**Split and selection**

* None in the split or the rule. (The 59-day inner-val was itself
  pre-registered.)
* The "B1 + prior" reference was added for Model A (see above).

**Model A**

* One signed streak, clipped to ±5, instead of a signed win streak plus a
  loss streak.
* "Rounds won with one survivor" became "clutch": a round won while at
  least 4 distinct players of the winning team died (at most one
  survivor).
* Running kills, first bloods, plants and defuses are divided by the
  number of played rounds.
* B1's logit for the fitting rows is cross-fitted over 5 time blocks.
* MA-3 has extra even-under-swap inputs: rounds 24+, overtime, pistol,
  `econ_missing`, total loadout, absolute score difference and map
  one-hots. Total loadout was the channel through which MA-3 read the
  surrender marker.
* Unplayed rounds removed from every input and judged state, as the gate
  does. The economy carry-forward rule is kept as defence in depth.

**Model B**

* MB-1 uses continuous time since the plant and its square, with
  interactions (t², t × planted, loadout difference × round start,
  loadout difference × pistol, first blood × not planted), instead of time
  buckets. Its economy differences are loadout, remaining credits, rifles
  and heavy armour; there is no total-armour difference.
* MB-2 has no explicit man-advantage or economy-difference inputs; the
  trees see the raw counts and amounts. Map one-hots were added.

**Prior**

* The 60-minute gap at fold boundaries (addendum 1).
* Daily folds were tested under addendum 1 and rejected (see above).

### Cost

Peak working set and wall time on this machine; the fit and predict peaks
include the inputs the tool loads. All fits pin BLAS and
OpenMP to one thread (`threadpoolctl`), and LightGBM runs single-threaded
and deterministic.

| step | time | peak |
|---|---|---|
| prior features (build) | 16.2 min | 0.34 GB |
| prior table | 0.1 min | 0.53 GB |
| select, match (3 designs) | 2.2 min | 2.55 GB |
| select, round (2 designs)* | 9.9 min | 4.23 GB |
| final MA-2 fit, all train | 0.51 min | 1.63 GB |
| final MA-2 predict, val + dev-test (1.6 M states) | 0.17 min | 0.83 GB |
| final MB-2 fit, all train | 2.8 min | 2.92 GB |
| final MB-2 predict, val + dev-test (9.5 M states) | 2.1 min | 3.14 GB |

**Memory changes in the follow-up.** The design matrices are now built
straight into one preallocated float32 array: Model B a block of 4,000
matches at a time, with rows assigned to blocks once through the
categorical codes. Map one-hots come from integer codes. Fits slice the
matrix, not a data frame. Scaling is done in chunks into float32, with no
float64 copy. B1 gets only the columns it needs. These changes leave the
predictions as they were: refactored code against the old files gave
max |Δp| = 2.3e-12 for MA-2 (1.6 M predictions) and 0 for MB-2 (9.5 M),
with identical training ids, before the economy rule was switched on.
The final MB-2 run with the finished code, unplayed rounds removed,
rewrote its files with the same predictions (max |Δp| = 0 over 9.5 M) and
the same training ids.

**Gate refit, rehearsed without judging.** For each candidate, a fresh
process did the following:

1. loaded the candidate with `gate.load_candidate`;
2. built its training inputs with `gate.training_inputs` from a train-only
   `DevData`;
3. disguised them with `gate.disguise`;
4. called `CANDIDATE.fit`;
5. predicted a random set of validation matches (no labels, no metric)
   with the refit and with the pickled model, and compared both to the
   prediction file.

| candidate | training inputs | refit | max \|refit - file\| |
|---|---|---|---|
| MA-2 | 1.74 M states (played rounds), 1.39 GB | 0.5 min, 1.63 GB | 0 (3,000 matches) |
| MB-2 | 10.4 M states and 14.4 M events, 0.8 min, 3.16 GB | 2.8 min, 3.07 GB | 0 (1,500 matches) |

The "training inputs" peak includes the 1.34 GB the rehearsal itself uses
to load train with `split.load` and `features.load`. The rest is the gate's
own `training_inputs` and `disguise`, run as the final gate has them
(unplayed rounds removed, every development id kept as a category). The
MB-2 refit itself peaked 1.04 GB above the inputs it was handed (2.03 GB;
1.75 GB when unused categories were dropped first). Before the follow-up its
peak was 4.28 GB. Most of the gap came from looking up 14.4 M event rows'
match ids as Python objects; the block assignment now goes through the
categorical codes.

\* Measured before the memory changes; not rerun.

**Half refit, rehearsed as the gate's rule.** Fitted on a seeded random
half of the training matches (42,114 of 84,228), disguised, through the
same path:

* MB-2 moved 100% of 182,933 checked states by more than 1e-9; peak
  2.24 GB.
* MA-2 moved 95.2% of 62,413 checked states; peak 1.06 GB. The ones that
  did not move are the round-0 states, where MA-2 is the prior itself.

The gate needs at least 1%.

**Dry judgement, synthetic data.** A test
(`test_the_real_candidate_modules_pass_the_gates_contract_on_synthetic_data`)
runs the real modules `match_ma2.py` and `round_mb2.py` through
`gate.judge`:

* loaded as the gate loads them;
* on the gate tests' synthetic world, with surrenders;
* with a time-forward prior table and a manifest from `prior.write_manifest`;
* with their files written by `tools/inmatch_models.write_candidate`, the
  code path of the real files;
* with the modules' paths pointed at a temporary folder.

Every requirement runs. None of predictions, surrender, slice, declared,
consistency, no-future, antisymmetry, refit, half-refit, opening or sanity
fails. The primary and calibration are not asserted on a synthetic world.

**Static check of the real files**, keys only, with the gate's own state
builders:

* The MA-2 file holds exactly the gate's 1,600,070 required states
  (766,553 val + 833,517 dev-test, after the 2,586 surrender states are
  removed). The MB-2 file holds exactly 9,509,152 (4,532,895 +
  4,976,257).
* No file has a duplicate, a NaN, or a p outside (0, 1).
* The declared training ids are exactly the gate's 84,228 eligible train
  matches.
* The prior passes `_check_prior` (manifest at e103a91, not dirty).
* Every declared column exists in the data.

### Live serving

* **MA-2 is not live-servable as it stands.** It reads round-start economy
  and completed-round kills, plants and defuses, which the live
  integration does not expose.
* **MA-1 is live-capable.** It needs only the score, side, map
  and the pre-match prior. On inner-val it adds nothing over B1 + prior.
* **ML-1 is the live candidate** (`valwr/inmatch/live_model.py`). It adds the
  order of the round wins to MA-1's inputs: the last three results, momentum,
  streaks, the rounds after a pistol, the first-half margin and each side's
  record. It reads `LIVE_COLUMNS` only. The attacking side follows from the
  round number: Red attacks the first half, Blue the second, and overtime
  alternates starting with Red. That holds on all 1,737,119 played train
  rounds. Inner-val results, the gate conditions and the known gaps are in
  addendum 3 of `reports/inmatch_preregistration.md`.
  The page adds a "strong call" label when the live number shows 80% or more
  for either team. On inner-val, ML-1 calls at that bar were right 90.7% of
  the time, in 36.0% of rounds; B1 + prior does the same (90.6%). It is a
  reading aid, not a gain, and no gate has judged it.
* **MB-2 is offline only.**

### Reproducing

```
bash D:/tools/bin/with-bench-lock.sh .venv/Scripts/python.exe tools/inmatch_prior.py build   # ~16 min, resumable
bash D:/tools/bin/with-bench-lock.sh .venv/Scripts/python.exe tools/inmatch_prior.py table   # + manifest
bash D:/tools/bin/with-bench-lock.sh .venv/Scripts/python.exe tools/inmatch_models.py select --kind match
bash D:/tools/bin/with-bench-lock.sh .venv/Scripts/python.exe tools/inmatch_models.py select --kind round
bash D:/tools/bin/with-bench-lock.sh .venv/Scripts/python.exe tools/inmatch_models.py final --kind match --design MA-2   # or ML-1
bash D:/tools/bin/with-bench-lock.sh .venv/Scripts/python.exe tools/inmatch_models.py final --kind round --design MB-2
.venv/Scripts/python.exe -m pytest test/test_inmatch_models.py
```

Results go to `D:/valwr/data/inmatch-models/select_*.json` and
`final_*.json`. Candidate files go to `D:/valwr/inmatch-candidates/`.

## How in-match models are judged

`tools/inmatch_gate.py` (logic in `valwr/inmatch/gate.py`, tests in
`test/test_inmatch_gate.py`) is the acceptance gate for in-match models.
It exists so that the people who build a model are not the ones who judge
it:

* the gate fits its own baseline on train;
* it loads its own labels through `split.load` and `features.load`;
* it recomputes every metric from the candidate's predictions;
* it re-runs the candidate's code, and refits its learner, on inputs it cuts
  and disguises itself.

**Threat model.** The gate protects against carelessness and honest
mistakes, the same stance as the pre-match guards. It does not protect
against a determined adversary. Candidate code runs in the gate's own
process with full access to it: it could patch the gate, the ledger writer
or the data in memory. Nothing here sandboxes it.

```
.venv/Scripts/python.exe tools/inmatch_gate.py --kind match --candidate tools/candidates/x.py
.venv/Scripts/python.exe tools/inmatch_gate.py --kind round --candidate tools/candidates/x.py
.venv/Scripts/python.exe tools/inmatch_gate.py --kind match --baseline-only [--null-study]
.venv/Scripts/python.exe tools/inmatch_gate.py --kind match --known-answer --candidate valwr/inmatch/candidates/known_answer_baseline_match.py
```

Arguments are never abbreviated (`--k` is not `--kind`). The run is ledgered
under the kind and candidate the parser reads; if a plain scan of the
arguments finds different ones (a repeated `--kind`, say), the run is
refused before anything is loaded.

`--baseline-only` judges nothing. It loads development data through the same
code path and prints the gate's own baseline numbers; `--null-study` adds
the shuffled-label refits of honest reference learners (rule 5's reported
diagnostic). `--known-answer` judges a known-answer candidate (below). Both
are ledgered as kind `smoke`, never as an attempt of a model kind.

**One token, one judgement.** `load_development` needs a run token, which
only `start_run` makes, after writing the run's started line. `judge` on
data from `load_development` consumes the token and writes the verdict line
itself, before it returns (an ERROR line if it raises). After that the token
opens nothing: a second `judge`, a `prepare`, a reload or a second verdict
line are all refused. `prepare` and `baseline_report` need an unconsumed
token too. Synthetic data, as in the tests, needs no token, and data marked
synthetic is refused if it looks real: 20,000 matches or more, or Riot match
ids (UUIDs); so are `prepared` tables that look real when no token comes
with the data. What remains: hand-built data that is smaller than that and has
had its ids renamed would still be judged unledgered (see "What the gate
cannot do").

**The two kinds.**

* **match** (A): P(Blue wins the match) at the start of every round. It is
  scored at the start of every played round of every eligible validation
  match (`baselines.score_states`, with the moments of surrender removed;
  see "Phantom rounds are removed"). The baseline is B1.
* **round** (B): P(the attackers win this round) at states inside a round.
  The baseline is the empirical table of (alive attackers, alive defenders,
  spike planted, time bucket), shrunk level by level toward coarser cells
  (pseudo-count 50 each). At the round start (t = 0) it is R1 instead.

The gate, not the builder, defines kind B's states.
`gate.round_state_grid(rounds, events)` returns them: every played round, at
t = 0, 10 s, 20 s and so on up to 150 s of round time, for as long as the
round is not visibly over by what has happened up to t. The round is over
when:

* one side has lost all five players;
* the spike has been defused;
* the spike was planted 45 s ago or more;
* there has been no plant by t and t is past 100 s.

Each condition uses only events at or before t, so cutting a round after t
never changes the states at or before it. The time buckets are 0, 0-30 s,
30-60 s, 60-90 s and 90 s+. `gate.state_situation(events, states)` is the
gate's own alive/planted computation, safe to call inside a model.

**The input contract.** A candidate file is Python that defines `CANDIDATE`,
a `gate.Candidate`. It must live under `tools/candidates/` or
`valwr/inmatch/candidates/`, where `test/test_inmatch_sealed.py` scans it like
any other module; the gate refuses a candidate file anywhere else. Relative
paths in it resolve against the file's folder. Every file it names (the
predictions, the training ids, the prior table) must be in the repository or
under `D:/valwr/`, and never under `D:/valwr/data/`, which holds the database
and the extraction.

| field | what it is |
|---|---|
| `kind`, `name` | `"match"` or `"round"`; a label |
| `predictions` | one file per model, `.csv` or `.parquet`. A: `match_id, round_no, p`, where p = P(Blue wins the match). B: `match_id, round_no, t_ms, p`, where p = P(attackers win the round). One row per state; every validation state covered; development match ids only. Dev-test rows are optional and only reported. Any other column is ignored, and the run lists it. |
| `predict(inputs)` | the trained model that wrote the file: takes an `Inputs` and returns a DataFrame of the state keys plus `p` |
| `fit(inputs, labels)` | the learner: returns a new `predict`-like callable trained on `inputs`, with its targets from `labels` (it may also use the training rounds' own outcome columns, e.g. a round sub-model trained on `post_winner`). It must be deterministic and must not depend on match-id values or row order beyond sorting. |
| `train_match_ids`, `train_end` | every match the model was trained on (a list, or a file with one id per line), all eligible development matches before `TRAIN_END`, and the cutoff the builder used |
| `validation_fitted` | must be empty. Anything fitted on validation (calibrator, blend, stacker) is **refused in this epoch**: fit everything inside the training slice. |
| `prior` | match models only: `{"table": .csv or .parquet file with match_id, p, fitted_through; "scheme": "time-forward"}`, with its manifest `<table stem>.manifest.json` beside it (below) |
| `artifacts` | paths of any other files the model reads (weights, lookup tables); hashed into the ledger |
| `columns` | `{"rounds": [...], "events": [...]}`: what the code reads, so the gate loads less (default: everything) |
| `stochastic` | informational only. The refit must reproduce the file either way, so a learner that draws random numbers fixes its seed inside `fit`. |

**The prior manifest.** A declared prior table must have
`<table stem>.manifest.json` next to it (the format
`tools/inmatch_prior.py` writes). The gate requires in it: `sha256`, equal to
the table file's own sha256; a non-empty `command` and `commit`; and `folds`,
each with an integer `fitted_through` (and optionally `fitted_through_min`).
Every row's `fitted_through` must be one of those fold boundaries and earlier
than its match's start. Every validation and training match must have
exactly one prior, strictly inside (0, 1). The table's and the manifest's
sha256 go into the ledger.

`Inputs` has four parts, always cut by the gate:

* `rounds`: rows of the `rounds` dataset;
* `events`: rows of the `events` dataset for the same rounds;
* `matches`: `match_id`, `started_at`, `map`, plus `prior_blue` when a prior
  is declared. Never the winner or the final score;
* `states`: the keys to predict.

`labels` has `match_id, y` for A (y = Blue won the match) and
`match_id, round_no, y` for B (y = the attackers won the round). A model
receives the whole match and must restrict itself; the no-future check
enforces that.

**Every re-run is disguised.** Whenever the gate runs the candidate's code
(the consistency check, the opening check, every truncation and team swap,
the refit and the shuffled refits), each match gets a fresh random id, and
every start time moves earlier by the same whole number of weeks (1 to 52,
drawn per check). Order, gaps, day of week and time of day are kept, and so
is the order of match ids: the sorted fresh ids are given to the sorted old
ids, so a learner that sorts its rows by match id sees them in the same
order. (With random fresh ids, a symmetric gradient-boosted learner sorted by
match id missed its own refit by 0.16 in review.) A model may use ids to
join tables and times to order matches and measure gaps. A model that looks
something up by match id or by calendar time gives different predictions on
disguised input, and fails. That covers a side table of outcomes, a cached
per-match prior and a stray dictionary keyed by `(match_id, round_no)`.
Every truncated and team-swapped call gets fresh ids of its own, so a cache
filled by one call cannot answer the next.

Builders can check reproduction before submitting:
`gate.training_inputs(data, kind, train_match_ids, prior=None)` returns
exactly the `(inputs, labels)` the refit hands `fit`, and
`gate.disguise(inputs, labels, seed)` applies a disguise like the gate's.
`fit` on both must give the same predictions.

**What the candidate declares, and how each declaration is checked.** No
metric, label or feature column the candidate supplies is read; `notes` is
never read. The declarations are read, and none is taken on trust:

| declaration | read for | checked by |
|---|---|---|
| `kind` | which rules apply | must equal `--kind` |
| `predictions` | the keyed `p` | coverage and range; consistency and refit must reproduce it |
| `predict` | re-runs | consistency, no-future, antisymmetry, opening |
| `fit` | refits | must reproduce the file (refit), and must move it when fitted on half the training matches or on shuffled outcomes (half_refit); the shuffled-label refits' gains are reported (rule 5) |
| `train_match_ids` | what the refit trains on | each must be an eligible development match starting before `TRAIN_END` by the gate's own index; one that is not is named, never silently dropped; the refit trains on exactly these, so a wrong list does not reproduce the file |
| `train_end` | nothing else | must be at or before `TRAIN_END` |
| `validation_fitted` | nothing | any entry is an immediate FAIL; nothing else is run. An undeclared component fitted on validation does not fail the refit by itself, which proves only that fit is deterministic. A fit that returns such a component frozen, whatever it is handed, fails half_refit. A component fitted on validation and combined with a part that is fitted on the training matches can pass both: the gate cannot see it, and the builder's honesty covers it |
| `prior` (table, manifest, scheme) | `matches.prior_blue`; the baseline | the manifest checks above; `fitted_through` must precede each match's start by the gate's index (a declared date, which the gate cannot verify further); the 0-0 prediction must equal the prior; the primary test is decided against three baselines, B1 + prior at a weight fitted on train, at weight 1, and at the weight fitted on the validation primary states themselves, and must pass all three (rule 1); calibration and the rule-8 tables use the train-fitted-weight one |
| `artifacts` | the ledger | hashed with the candidate file, its training ids, the prior table and manifest, and every module under `valwr/inmatch/` or a candidate folder that was loaded with it |
| `columns` | what to load | a column the code needs but did not declare is missing, and the code fails |

**The pass rules.** They were fixed before any model existed. After a
second independent review, and before any candidate was judged on real
data, four changed: rule 1's baseline includes a declared prior, rule 5 is
reported only, rule 6 refuses anything fitted on validation, and rule 7's
ceiling went from 0.60 to 0.58. After a model review, phantom rounds were
removed from what candidates get and what is judged (below). After the
final independent review:
* rule 3 gained `half_refit`, where a state counts as moved under the half
  refit or under any of rule 5's shuffled-label refits;
* with a declared prior, rule 1 is decided against three prior baselines,
  and calibration and the rule-8 tables use the train-fitted one;
* the 0.58 opening ceiling decides for match models only;
* round candidates get unplayed rounds removed too.

Each is a named constant in `gate.py`, and any FAIL exits non-zero.

**Phantom rounds are removed.** A surrendered match is
padded with rounds that were never played (`post_played` false). The first
of them is still a valid score state: the moment of surrender. Nobody
bought in them. In development validation every one of the 1,160
surrender states has all ten players' economy entries (`econ_n` 5 a side),
but every other economy column is 0 for both teams: loadout, remaining
credits, rifles, operators, armor. Of the 766,553 played rounds none has
both loadouts at 0 (Blue's lowest is 300). So these columns say the match
ends there. They are not prediction points.

An earlier version overwrote the phantom round's economy and required
the same prediction. It was dropped: an honest model that reads round-start
economy failed the random overwrite in about 58% of runs (a random
`econ_n` can look like a real buy), and no model could be immune without
reading `post_played`.

Instead, the gate removes every unplayed round, with any events of that
round, from everything a candidate of either kind receives:
* the training inputs of `fit` (rounds, events, states);
* every `predict` input (the file's own check, consistency, the no-future
  and opening cuts, the refit, rule 5's refits);
* `training_inputs`.

For match models the moments of surrender also leave every state the gate
judges: the required prediction rows, primary, calibration, the rule-8
tables and the no-future cuts. The baseline B1 is fitted on the same states. Training
outcome labels (the match winner) are unchanged.

A prediction file may hold rows for removed states. They are ignored, not
failed, as is any row for a state the gate does not judge. The run
reports the removed counts per split as `surrender` (status INFO).

To reproduce the gate's training rows, a candidate author applies this one
line to the rounds (`gate.PHANTOM_FILTER`):

    rounds = rounds[rounds["post_played"].astype("boolean").fillna(True).to_numpy(bool)]

The line is for building training rows. `predict` never needs it: the gate
has already removed those rounds from every input it hands over. It is
null-safe all the same. On a cut input the cut round's `post_played` is
null, and the line keeps that round. An earlier form,
`rounds[rounds["post_played"].astype(bool)]`, raised on a nullable boolean
("cannot convert float NaN to bool") and silently dropped the cut round on
object dtype (review). On whole data the two keep exactly the same rows.

Round candidates apply the same line. For match models the states are then
exactly the rounds that remain, since every played round is a valid state.
Round states were always built from played rounds only, so no round state
is removed. Before this change a round candidate's inputs still held the
unplayed rounds (review, E2: 540 of 964 unplayed rows reached one).

| rule | requirement | decides? |
|---|---|---|
| 1 | Primary. A: the paired validation log-loss gain over the baseline on close states (abs(score difference) <= 2) must exceed 2 x the larger of the day-bootstrap and 7-day moving-block SEs. The baseline is B1. When a prior is declared there are three baselines, and the rule must hold against each. One is B1 + prior at a fitted weight: a logistic fitted by the gate on train, inputs the B1 logit and the prior logit for the perspective team, no intercept (so it stays antisymmetric), predicted on validation. The second is B1 + prior at weight 1: the B1 logit plus the prior logit. The third is B1 + prior at the validation-fitted weight: the B1 logit plus w x the prior logit, with the single weight w fitted (no intercept) on the validation primary states themselves, the close states the rule is judged on; the weight fitted on all validation states is reported beside it. All three gains, SEs and weights are printed. The gain over plain B1 is reported, not decided on. B: the same on all states against table + R1, and no time bucket's gain below -2 of its own SE (one-sided). Whole matches resample together: all rows of a match share its start day. 2,000 draws. | yes |
| 2 | Pooled validation ECE (10 equal-count bins) may exceed the baseline's by 0.005; it fails only when the excess over that margin is more than 2 SE of (candidate ECE - baseline ECE), whole matches resampled (200 draws). Both ECEs and the SE are printed; ECE is reported per score state (A) and per time bucket (B). The baseline is B1 (A) or table + R1 (B); with a declared prior it is B1 + prior at the fitted weight, named in the output. | yes |
| 3 | `consistency`: `predict` re-run on every validation match, disguised, reproduces the file to 1e-9 (also on a sample with null-capable dtypes). `no_future`: cut at the start of every round (A; 12 matches), or after every state of every round (B; 8 matches), each call with fresh match ids, the predictions at or before the cut must not move by more than 1e-9. A cut keeps earlier rounds whole, nulls the cut round's `post_` columns and keeps its events only up to t. `refit`: `fit` on the declared training matches with their true labels, disguised, then run on all of validation (in chunks, like consistency), reproduces the file to 1e-9. `half_refit`: `fit` on a seeded random half of the declared training matches (disguised), then run on 2,000 sampled validation matches; the predictions of rule 5's shuffled-label refits on the same states are kept. A state counts as moved if it moves under the half refit OR under any shuffled-label refit; at least 1% of those states must move by more than max(1e-9, 2 x the refit's error) when that error is at most 1e-3, and by more than 1e-9 otherwise (a missing or non-finite prediction counts as moved). A candidate with no fitted part at all (hand-set parameters) fails by design. The refit only proves that fit is deterministic: a fit that ignores its inputs and returns a frozen model (fitted on validation, say) reproduces the file and fails here, since it moves under neither refit. An honest learner whose fitted state is coarse (coefficients rounded to 0.5, say) can learn the same model from half the data, but not from shuffled outcomes, so it passes. `refit` misses up to 1e-3 are reported as a determinism problem (row order, threads, an unseeded draw); a larger one as a lookup, an undeclared component or wrong training ids. A candidate that raises (or exits) on any of these fails. | yes |
| 4 | A: Blue and Red swapped everywhere (columns, values, and the prior made 1 - prior) gives 1 - p to 1e-9 | yes |
| 5 | Reported only (status INFO). `fit` refitted on train with outcomes permuted within day, and on the permutation's complement (one pair); each refit's log-loss gain on the primary states over the applicable baseline and over a constant, and its AUC. | no |
| 6 | Every declared training match is an eligible development match starting before `TRAIN_END`, and `train_end` is at or before it. Nothing is fitted on validation (any `validation_fitted` entry fails). A declared prior passes the manifest checks, satisfies `fitted_through` < the match's start (else in-sample: FAIL), and equals the model's 0-0 prediction to 1e-9. Opening check: the 0-0 prediction of every validation match must not move when the match is renamed and its start shifted. | yes |
| 7 | A: AUC at 0-0 above 0.58 fails (the pre-match ceiling). B: the AUC at the start of round 0 is reported only (INFO), because the label there is the pistol round's winner, not a pre-match quantity. Pooled AUC above 0.90 (A) or 0.88 (B) is FLAGGED, not failed. | partly |
| 8 | Pooled tables, close states, per score difference, per rounds played (OT is its row), per time bucket (B), and dev-test, against the baseline named in each header (B1 + prior at the fitted weight when a prior is declared) | no |

**What may vary at 0-0.** Before round 0 is played, the inputs hold the map,
which side attacks first, the round-0 buy (each team's economy after the buy
phase), the declared prior and the match's id and start time. A no-prior
model may use the first three; the id and the calendar must not matter. The
earlier check grouped validation matches by the 14 round-start columns and
required one prediction per group. On real development validation it was
nearly vacuous: of 36,840 matches, the round-0 start states form 32,378
groups, only 2,757 of them shared by two or more matches (7,219 matches,
20%). The disguise check replaces it and covers every validation match. Its
messages say which part moved the prediction: the id (declare a prior) or
the calendar (a calendar-dependent opening is a pre-match prior too; the
gate shifts start times in every re-run, so it cannot be judged otherwise).
When a prior is declared and the opening still moves with the id, the
message says the model joined its own copy of the prior by match id instead
of reading `matches.prior_blue`, which the gate carries through every
disguise.

**Why the opening ceiling is 0.58.** The pre-match model's own validation
AUC measured 0.547 to 0.553, so an honest pre-match prior sits near 0.56 at
most. In review, B1 with a planted leaky prior passed every rule at opening
AUC about 0.57 and 0.59; a stronger one (opening AUC 0.615) failed only the
ceiling, while gaining 0.0176 in log loss at 4 SE over plain B1. With the
ceiling at 0.58 and the prior inside the baseline, the 0.59 case fails the
ceiling, and the gain a prior brings is no longer a gain over the baseline.

**Where the rules were interpreted, and why.** None of these makes a rule
easier to pass than written, except rule 5 (now reported only) and the
bucket floor, both explained below.

* **Rule 5 is reported, not decided on.** Its purpose was to catch a
  learner that gets its outcomes from somewhere other than the labels it is
  handed. In-match training inputs carry the outcomes themselves: the score
  before every round is the running count of round winners, the final score
  names the match winner, and the training rounds' `post_winner` is a
  legitimate target for a round sub-model inside a match model. Shuffling
  the labels handed to `fit` cannot take those out, and shuffling the inputs
  too would leave nothing true to learn. The previous version (every
  shuffled refit's gain at most 0.5 x the true refit's gain + 0.002) failed
  an honest match model that trains a round sub-model on training
  `post_winner`, and it caught only learners that ignore their labels. A
  rule that wrongly fails honest designs is worse than none, so rule 5 now
  reports one shuffled pair (gain over the applicable baseline and over a
  constant, and AUC) and decides nothing. The leak detection is rule 3: the
  disguised refit, consistency on every validation match, and the no-future
  cuts with fresh ids per call. For the record, the null study behind the
  old thresholds (`--baseline-only --null-study`, 5 pairs per learner, 20,000
  training matches) found the largest shuffled gain over a constant of any
  honest reference learner was 0.0071 (match) and 0.0020 (round), against
  true gains of 0.12 to 0.17 and 0.035 to 0.148.
* **Validation-fitted components are refused.** In review, an in-sample
  stacker fitted on validation and declared `grouped-k-fold` passed every
  rule at 14 SE (+0.0183 ± 0.0013), while the same stacker fitted honestly,
  early validation to late, lost 0.0142. The gate cannot tell a declared
  out-of-fold scheme from an in-sample one, so in this epoch anything
  fitted on validation is refused.
* **The bucket floor is -2 SE, one-sided.** Written as -1 SE, it failed a
  model with zero true gain in one bucket (and real gain elsewhere) 17.1% to
  29.5% of the time. At -2 SE, simulated as for the false-PASS rates below,
  that wrong FAIL happens in 32 of 1,000 (3.2%) simulated independent-day
  slices and 136 of 1,000 (13.6%) under AR(0.7) day effects. These rates
  are per bucket. The simulation uses the whole validation shape; a bucket
  holds fewer states, but its own SE scales with them, so the per-bucket
  rate is about the same. Kind B has five buckets, so a model with zero true
  gain in several of them is wrongly failed more often: up to about five
  times these rates if the buckets were independent, less since they share
  matches and days.
* **Calibration fails only beyond 2 SE of the margin.** ECE is noisy on a
  slice whose rows share each match's outcome. The margin of 0.005 stands;
  the SE only stops noise from deciding.
* **Rule 1 adds a minimum of 21 calendar days** (`MIN_VALIDATION_DAYS`,
  as in the pre-match gate). With fewer, the day bootstrap has too few
  clusters to trust. Validation has 24 days, so it does not bind.
  Per-row log-loss differences below 1e-12 count as zero, so rounding noise
  against an identical baseline is not a gain.
* **Rule 2 decides on pooled validation ECE**, as written. Pooled ECE is
  dominated by late, lopsided states. The close-state and per-state figures
  are printed beside it but do not decide.
* **Kind B's baseline is as specified**, so mid-round it ignores economy,
  which R1 shows is a real signal. A round model can beat it mid-round just
  by carrying round-start economy forward. Read a B gain by time bucket.
* **A prior is defined for match models only.** A round model's opening
  state is held to the disguise check.
* **With a prior, the third baseline's weight is fitted on validation, on
  purpose.** In review, with the prior's calibration drifting between eras
  (reported +-0.45 on train, +-0.15 on validation), the train-fitted weight
  (0.07) and weight 1 missed the validation-optimal weight on opposite
  sides. A B1 table + the prior at a hand-set weight of 0.5, with no in-match
  skill, passed both, at 6.0 and 7.8 SE: anything between the two weights
  was scored as in-match gain. The third baseline gets the one weight that
  fits the validation primary states best: an oracle in the baseline's
  favour, one parameter, no intercept, antisymmetric. It is deliberate and
  conservative. It can only make the rule harder to pass, never easier. An
  honest model with real in-match skill still passes all three: tested
  with no drift, and in the reviewer's two drift worlds a model whose
  prior weight was learned on train still cleared the validation-fitted
  baseline by 13.5 to 29.2 SE (its in-match gain there is about 0.15).
  Under drift such a model starts behind that baseline by the gap between
  its weight and the validation-optimal one, so a small honest in-match
  gain can be failed wrongly. That is the accepted cost.
  Weight 1 is one of the weights it could pick, so on the primary states
  its mean log loss is never worse than the weight-1 baseline's: the
  weight-1 baseline now decides only through a difference in SE. It stays,
  printed and deciding, as the review asked.
* **With a prior, the 0-0 rows count in the primary.** The declared check
  pins the candidate's 0-0 prediction to the raw prior, while the fitted
  baselines may weight it. 0-0 is a close state, so those rows stay in the
  primary rows. Each costs the candidate about 0.0004 log loss (review's
  estimate), again in the baseline's favour.
* **The widened tolerance of `half_refit` does not change a verdict.** It
  widens above 1e-9 only when the refit missed the file by more than
  0.5e-9. Above 1e-9 the refit itself fails, so the verdict is FAIL anyway.
  Between 0.5e-9 and 1e-9 the tolerance is at most 2e-9; it could matter
  only for a model whose every refit, halved or shuffled, moves 99% of the
  checked states by less than 2e-9, which is rounding noise on a frozen
  model.
* **The checked matches, permutations and disguises are drawn from a random
  seed** that is recorded in the ledger. A builder cannot special-case them
  in advance, and a run can still be reproduced.

**How often the primary test passes a model that is not better.** These
are simulated, not measured on data. The test
`test_the_simulated_rates_are_the_constants_the_gate_prints` simulates zero
true gain at the real validation shape: 24 days with the real per-day counts
of eligible validation matches (210 to 5,307 a day, 36,840 in all), one
paired gain per match. Each gain is an AR(rho) day effect with stationary sd
0.002 plus per-match noise with sd 0.03; those two numbers are assumptions.
Over 1,000 simulations per row:

| day effects | false PASS (gain > 2 SE) | bucket floor wrong FAIL (gain < -2 SE) |
|---|---|---|
| independent days | 38 of 1,000 (3.8%) | 32 of 1,000 (3.2%) |
| AR(0.7) day effects | 160 of 1,000 (16.0%) | 136 of 1,000 (13.6%) |

Independent days come out above the nominal 2.3%. With 24 very unequal days
(the largest holds 14% of the matches), the day bootstrap underestimates
the SE. Persistent day effects are worse: 24 days hold about three and a
half 7-day blocks, too few for any block bootstrap to see the persistence.
The remedy is more validation days, a later epoch, not a tuned multiplier.
With a declared prior the rule must hold against three baselines at
once, so the chance of a false PASS can only be lower than these rates;
the simulation is unchanged.
Every run prints the false-PASS rates as a standing caveat, from
`gate.FALSE_PASS_COUNTS`; the test re-runs the simulation, requires the same
counts (and `gate.BUCKET_WRONG_FAIL_COUNTS`), and checks that this section
quotes them.

**How often a sampled check misses.** Consistency and the refit cover every
validation match, so a lookup or a mismatch anywhere in validation is seen.
Truncation (no-future) and the team swap are costlier and use a random
sample: 12 matches for A, 8 for B, each cut at every round (A) or after every
state of every round (B). A no-future leak present in a fraction f of
matches is missed with probability (1 - f)^12 (A) or (1 - f)^8 (B): 3.2%
and 10.0% for f = 25%, and never for a leak present in every match, however
few of its rounds the leak touches. (Kind B used to cut only 3 of about 21
rounds per sampled match, so a leak in one round of every match was missed
about 29% of the time.) A leak the prediction file carries but `predict`
hides from cut inputs shows up in consistency, which runs `predict` on
whole, uncut matches.

**The ledger.** `reports/inmatch_gate_ledger.jsonl` in the gate's own
repository, whatever the working directory; the gate refuses to run from
another repository, and there is no option to write the ledger anywhere
else. A run writes two lines:

1. a **started** line, before the candidate file is even imported: a run id,
   the attempt number for that kind, the parsed arguments' kind and
   candidate, the sha256 of the candidate file, of `gate.py` and of
   `tools/inmatch_gate.py`, the git commit and dirty flag;
2. a **verdict** line referencing the run id, written by `judge` itself on
   development data and always before anything is printed: candidate name
   and sha256 (code, imported candidate modules, artifacts, predictions,
   training ids, prior table and manifest, declarations), the sha256 of each
   loaded module, the prior table's and manifest's sha256, the check seed,
   the baseline's numbers, every requirement's status, detail and numbers,
   run time and peak working set, the verdict, and the error if there was
   one.

Exactly what is recorded on each way out:

* a PASS, a FAIL, an exception, a usage error, Ctrl-C, and a candidate that
  calls `sys.exit` (at import, in `predict` or in `fit`): both lines, the
  verdict line before any output;
* `os._exit`, a kill, a crash of the interpreter, a power cut: the started
  line only.

A started line with no verdict counts as a FAIL attempt of its kind, and the
next run of that kind lists it. A damaged earlier line never stops a run
from being recorded; it counts as an attempt.

**The gate's numbers on real data.** `--baseline-only` through the bench
lock (attempts are in the ledger as kind `smoke`):

Run on 2026-12-18, after phantom rounds are removed (`--kind match` and
`--kind round`, each with `--null-study`; attempts 28 and 29 of kind
`smoke`). Development validation holds 36,840 eligible matches over 24
days. The match column judges 766,553 states: the 767,713 valid states
less the 1,160 moments of surrender, which the gate removes (see "Phantom
rounds are removed"). Round states are played rounds only, so the round
column is unchanged.

| | match (B1) | round (table, R1 at t = 0) |
|---|---|---|
| validation states | 766,553 | 4,532,895 |
| pooled log loss / AUC / ECE | 0.5243 / 0.8100 / 0.0028 | 0.5293 / 0.7984 / 0.0034 |
| close states (A), round starts (B) | 437,440: log loss 0.6509, AUC 0.6612 | 766,553: R1 log loss 0.6512, AUC 0.6571 |
| round log loss by time bucket | - | 0: 0.651; 0-30 s: 0.562; 30-60 s: 0.428; 60-90 s: 0.407; 90 s+: 0.425 |
| load and prepare | 13 s | 71 s |
| whole run, null study included | 146 s | 558 s |
| peak working set through prepare (logged) | 1.07 GB | 3.05 GB |

The whole-run peak of a `--baseline-only` run is not logged; the judged
known-answer runs below record theirs.

Round-0 start states across the 36,840 validation matches: 32,378 distinct,
2,757 of them shared by two or more matches (7,219 matches); the figures
behind "What may vary at 0-0".

**Known answers.** Seven candidates in `valwr/inmatch/candidates/`, prefixed
`known_answer_`, show that the gate gives the answers it should on real
data. They are not models. Their prediction file is the gate's own fit of
their learner on every eligible training match (`predictions =
gate.GATE_REFIT`, `train_match_ids = gate.ALL_TRAIN`, both refused outside
smoke runs), and `--known-answer` ledgers them as kind `smoke`, never as an
attempt.

* `known_answer_baseline_match` and `known_answer_baseline_round`: the
  gate's own baseline (B1; table + R1) wrapped as a candidate. Each must
  fail the primary test with a gain of zero and pass every other rule.
* `known_answer_keyed_leak_match` and `known_answer_keyed_leak_round`: the
  baseline plus a planted leak, a memory keyed by match id (by match id and
  round) of the outcome the inputs showed. Each must fail. The memory
  survives consistency and the refit, which see whole matches; it is
  caught by the no-future cuts, which give every call fresh ids. For the
  round model it is also caught by the declared opening check (its 0-0
  prediction moves with the match id, since round 0's result is in the
  memory). Its round-0 AUC is now reported only.
* `known_answer_surrender_leak_match`: the match baseline plus a planted
  surrender leak. When the state's own round (after round 0) shows a zero
  loadout for both teams, it pushes the prediction toward the team ahead.
  The gate removes the phantom rounds it would read, so it is the
  baseline. It must fail the primary test alone, with a gain of exactly
  zero.
* `known_answer_frozen_fit_match`: B1 trained at the first call of `fit`,
  then returned whatever `fit` is handed, as a model fitted elsewhere and
  baked in would be. The refit reproduces the file, since the model never
  changes. It must fail `half_refit` (none of its predictions move) and
  the primary test (it is B1).
* `known_answer_prior_only_match`: B1 + the real declared prior
  (`D:/valwr/inmatch-candidates/prior.parquet` and its manifest, declared
  as `match_ma2` declares it) at weight 1, at every state. It is there so
  the prior branch (the join, the manifest checks, and the three prior
  baselines) runs on real data before a real attempt. Expected, written
  before any real run: FAIL on `primary` with a gain of exactly 0 against
  the weight-1 baseline, and no positive verdict against the other two (the
  prior is over-confident, so weight 1 is worse than either); FAIL on
  `declared` for one stated reason, since its 0-0 prediction is B1 + prior,
  not the prior, off by B1's own 0-0 logit; every other rule PASS.

Run through the bench lock on development validation (36,840 matches, 24
days; 84,228 training matches), 2026-12-18, smoke attempts 30 to 35, all
on the final gate (three prior baselines; half_refit counting the
shuffled-label refits). Phantom rounds were removed for both kinds: 1,160
surrender states and 5,542 phantom rounds from validation, 3,350 and
16,963 from train, 1,426 and 7,172 from dev-test (round states: none, as
they are played rounds only). The half refit fitted on 42,114 of the
84,228 training matches and checked 2,000 validation matches; rule 5's
two shuffled-label refits fit on 20,000. Memory figures are the peak
working set and, in brackets, the peak commit (private bytes).

| candidate | verdict | failed | primary gain (SE) | half_refit moved (half alone / shuffled alone) | judge / wall | peak working set (commit) |
|---|---|---|---|---|---|---|
| baseline, match | FAIL | primary only | 0 (0) | 100% (100% / 100%) | 82 s / 93 s | 1.83 GB (3.35 GB) |
| keyed leak, match | FAIL | no_future (moved 0.635), calibration (ECE 0.0974 vs 0.0028) | +0.41378 (0.0009) | 100% | 100 s / 112 s | 1.97 GB (3.47 GB) |
| surrender leak, match | FAIL | primary only | exactly 0 (0) | 100% | 87 s / 99 s | 1.85 GB (3.33 GB) |
| frozen fit, match | FAIL | half_refit (0.0% moved), primary | 0 (0) | 0% (0% / 0%) | 78 s / 88 s | 1.81 GB (3.32 GB) |
| baseline, round | FAIL | primary only | 0 (0) | 100% (100% / 100%) | 530 s / 560 s | 4.54 GB (5.99 GB) |
| keyed leak, round | FAIL | declared (3.57e-01), no_future (moved 0.358), calibration (0.1091 vs 0.0034) | +0.36151 (0.0002) | 100% | 551 s / 584 s | 4.76 GB (6.28 GB) |
| prior only, match | not yet run on real data (expected: FAIL, declared and primary; gain exactly 0 against weight 1) | | | | | |

The round leak no longer fails `opening`, which is reported only for round
models (AUC at round 0: baseline 0.5297, leak 1.0000); the declared check
and the no-future cuts catch it. Every other requirement passed, including
refit and consistency to 0 for all six that ran. The baseline and surrender-leak
gains were exactly zero, not merely small. Keeping the shuffled refits'
predictions on the checked states costs nothing measurable: the shuffled
stage took 13.3 s against 13.6 s before (match) and 88.8 s against 85.2 s
(round).

**The half-refit threshold on real data.** Every honest learner here (B1,
the round table + R1) moved 100% of its checked states, under the half
refit alone and under the shuffled refits alone; the frozen fit moved 0%
under both. The threshold, 1% of
checked states moving by more than the tolerance, sits far from both. It
is low on purpose, and the half refit is not the only refit that counts.
A small table re-estimated from half the data moves nearly every state by
more than 1e-9, but a learner whose whole fitted state is coarse can learn
exactly the same model from half the data. In review, a logistic with its
coefficients rounded to 0.5 moved 0% under the half refit and was failed
as frozen. Such a learner does move under shuffled outcomes, so a state
counts as moved under the half refit OR under any of rule 5's
shuffled-label refits. Those refits run anyway, and their predictions on
the checked states are kept, so no extra fit is needed. A frozen model
ignores matches and outcomes alike and moves under none.

**Memory.** The peak working set is the whole process's. For the round
kind it went from 5.73 GB to 4.24 GB in the memory work, then to 4.5 GB
(4.8 GB with the round leak) in the runs after the half refit was added,
and 4.54 GB (4.76 GB) in the final runs. The peak is reached during
the full disguised refit's `fit`, before the half refit, which takes about
23 s and does not raise it; the gate held 2.41 GB (2.71 GB) just before
the refit inputs were built. The cause of the rise is not isolated: the
phantom removal now also runs inside `training_inputs` for round models,
and the working set varies with how much Windows has trimmed. That is
above the 4 GB target; the coordinator accepted 4.24 GB, with round runs
made while nothing else runs, and the rise needs the same decision.
Peak commit is 5.99 GB, but commit already reads
1.21 GB right after the match index is read (working set 0.23 GB), so
commit overstates what the run needs.

* Loading: the events are read a split at a time through `split.load`,
  with the columns limited. Each part is shrunk before the next is read.
  The load peaks at 2.56 GB, down from 4.78 GB, and leaves 1.72 GB held
  with the rounds and baseline frames. No change to `split.py` was needed.
* Prepare: `match_id` becomes a categorical over the index's ids
  internally, with integers in their smallest lossless dtype. The events'
  `started_at` is dropped (it equals the match start) and rebuilt at the
  edge. The grid is built per split and per 50,000 played rounds from
  only those matches' events. Prepared: 2.1 GB working set, peak 2.98 GB.
* The gate's holding just before the disguised refit is 2.0 to 2.4 GB
  working set (3.8 to 4.1 GB commit), at or just above the 2 GB target.
  The working-set figure varies with how much Windows has trimmed.
* The disguised refit is the whole-run peak. Building the candidate's
  training inputs adds about 1.5 GB of working set: `fit` gets them in
  the dtypes `split.load` gave (`started_at` restored, original integer
  widths), disguised. The frames account for about 0.7 GB: training
  events 402 MB, training state keys 239 MB, training rounds 72 MB. The
  rest is temporaries and allocator slack not yet returned. The lean
  candidate's own fit then reached 4.24 GB (4.54 GB in the final runs, at
  the same stage; cause not isolated).

At the candidate boundary nothing changed: candidates get plain keys and
the dtypes they loaded. The only visible difference is that the state
keys' `match_id` is now `object` (Python strings, one per match) rather
than pandas' Arrow `str`, which copied every row's bytes.

What remains above 4 GB is the candidate's training inputs, about 1.5 GB,
on top of the gate's ~2.2 GB. Handing `fit` compact dtypes (categorical
ids, small integers) should bring the peak under 4 GB. That is an
estimate, not measured, and it changes the candidate contract, so it is a
decision for the coordinator. A real round
model that fits all its training states at once adds its own peak on top.

So a real round judgement is not yet safe on this 16 GB machine while
other jobs run. A run killed for memory leaves a started line and counts
as a FAIL attempt.

**What the gate cannot do.**

* It cannot defend against a deliberate attacker: candidate code runs
  in-process with full access and could patch the gate itself.
* Its token guard stops an unledgered run through its own entry points and
  refuses data that looks real, not hand-built data under 20,000 matches
  with renamed ids (see above). Candidate code could also call `finish_run`
  or patch `_STATE` itself; it runs in-process.
* It reads only development data. Validation is the slice a builder tunes
  against, so a PASS margin is optimistic when the candidate was chosen by
  looking at it.
* It cannot verify a prior's `fitted_through` beyond comparing it with the
  match's start and the manifest's fold boundaries; the manifest itself is
  the builder's record.
* Nothing checks whether a learner gets its outcomes from its inputs rather
  than its labels (rule 5 is reported only); rule 3 catches leaks that read
  the future or a key.
* `--known-answer` judges only the seven `known_answer_*` files beside
  `gate.py`, but nothing stops someone editing one of them into a real
  model and getting a `smoke` verdict for it. Its verdict line, with the
  file's sha256, is in the ledger like any other.
* The candidate digest covers the modules loaded with the candidate; a
  module first imported inside `fit` or `predict` is listed, with its
  sha256, in the verdict line but is not in the digest.
* Truncation and team swaps run on a sample (see the miss probabilities
  above).
* Swapping teams does not renumber roster slots.
