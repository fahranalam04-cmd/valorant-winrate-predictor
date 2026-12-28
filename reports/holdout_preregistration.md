# Confirmation holdout: pre-registration of the single look

**Status: adopted 2026-12-18, before any look at the confirmation set by
either model below.** The three decisions the draft left open are settled in
the next section. Where the body of this file says "draft", "DECISION" or
"proposed", the next section is what holds.

## Adopted decisions

1. **How the comparison is run:** the paired mode, one invocation, one look,
   with `--confirm-rule gain-over-2se`. It was reviewed by an independent
   reviewer, fixed, and is committed together with this file.
2. **Which bundles are scored:** the exact bundles the gate judged, so the
   gate PASS needs no transfer and no further gate run is spent:

   | role | bundle | sha256 |
   |---|---|---|
   | incumbent (`v1`) | `D:/valwr/models-epoch1/incumbent/model.joblib` | `480cfb530864341f9da750b0e3b9c9618aec23122509cbec1c655f6a58f1e3c8` |
   | candidate (`v1+rank`) | `D:/valwr/models-epoch1/cand-rank/model.joblib` | `93bbf320ebce2de25670f73d4efa57e8166a0fd2b3693b3414dfc1145b3af805` |

   The stamped retrains described under "The bundles" are reproduction
   evidence only (coefficients within 0.004, reported log losses within
   1.0e-4). **Fallback, fixed now:** if the scorer refuses the gated pair
   before the look line for a reason that does not depend on holdout data (a
   bundle-format check or the rehearsal), the stamped pair in the table under
   "The bundles" is scored instead, with the same rule. A refusal writes
   nothing and is not a look. The reserve gate run is not used: the old
   pre-registration allows it only for a run that failed mechanically.
3. **Low power is accepted, and the consequences are fixed now.** The window
   is about 10 days; the chance of confirming a true gain of the validation
   size is roughly 0.4 to 0.73.
   - **CONFIRMED:** the rank model becomes eligible to replace the shipped
     model through a production retrain that is gated again. Reported as
     confirmation, not as the headline.
   - **NOT CONFIRMED, directionally consistent** (gain positive, not above
     2 SE): the rank model is not promoted now. It is decided by one paired
     look at the prospective set once that holds at least 5,000 matches, with
     the same rule.
   - **NOT CONFIRMED, contradicted** (gain zero or negative), or an SE not
     computable, or a look spent on an error: the rank model is rejected for
     this epoch. Recorded in the failure ledger with the numbers, not softened.
   - In every case the confirmation set is spent for this epoch: no other
     candidate or variant is scored on it.
4. **What this does not measure:** the scorer uses training-path features.
   The live path now differs from it by under one standard error on
   validation (`docs/LIVE-SKEW.md`), but that is a validation replay, not a
   holdout measurement.

Every statement about what the scorer does is taken from `tools/score_holdout.py`
and `valwr/model/holdout.py`:

- The single-bundle mode is as of commit `9b99841`.
- The paired mode was added on top of that commit and is **not yet
  committed**. It was run only on the synthetic fixtures in
  `test/test_holdout.py`. It has never been run against the real database or
  the real holdout, in any mode.

## What is being confirmed

On development validation, `tools/gate.py` passed the rank candidate
(feature set `v1+rank`) against the epoch-1 incumbent (`v1`). The gate ledger
line is in `reports/gate_ledger.jsonl` (candidate sha256 `93bbf320…`,
incumbent `480cfb53…`, commit `66cc3b8`). The figures: a paired per-match
log-loss gain of **+0.00104**, SE 0.00040 (the larger of day-cluster and
7-day block), over 32,587 matches and 24 days, positive in 4 of 4 quarters.

Under persistent day effects the gate's simulated false-PASS rate is 14-24%
(`tools/gate.py::FALSE_PASS_COUNTS`). It was also one of five pre-registered
looks (`D:/valwr/models-epoch1/PREREGISTRATION.txt`).

That file's rule: if exactly one of runs 1-4 passes, recommend it only if its
paired gain also clears 2 SE on every quarter-sign check and the combination
(run 5) passes too; otherwise report it as unconfirmed and leave the decision
to the holdout scorer.

- Rank was the only one of 1-4 to pass.
- The combination `v1+lobby+rank+depth+raw` also passed: +0.00094, SE 0.00043,
  4/4 quarters.
- Whether the "every quarter clears 2 SE" clause holds was not checked here.

The combination model is **not** scored on the holdout by this plan. One
candidate keeps the comparison single.

The old pre-registration names the incumbent's matrix as
`D:/valwr/data/epoch1/v1/features-v1.parquet`, which does not exist. The old
incumbent's recorded slice hashes match `D:/valwr/data/epoch1/all/features-v1.parquet`.

## The bundles

The bundles scored are the ones **retrained from code-stamped matrices without
`--allow-code-drift`**, not the ones that went through the gate:

| role | bundle | sha256 | trained from |
|---|---|---|---|
| incumbent (`v1`, 52 features) | `D:/valwr/models-epoch1-stamped/incumbent/model.joblib` | `97a72143e519cce5aa625b65542224d21f08d85afb46b97f94a4ef313321d5b7` | `D:/valwr/data/epoch1-stamped/features-v1.parquet` |
| candidate (`v1+rank`, 55 features) | `D:/valwr/models-epoch1-stamped/cand-rank/model.joblib` | `ba56a874061f6f0de48b627c1434f3573a73d9f77e37ff57bae5ce3659ca45fc` | `D:/valwr/data/epoch1-stamped/features-v1+rank.parquet` |

Both bundles share the following:

- matrix code digest and training code digest
  `4efb25df08daee21caba079bd0c8bcf578a836e49c950809539427e305be9f6c`;
- `code_drift_allowed: False`;
- `norms_as_of` = `TRAIN_END` = 1793836800, and `min_coverage` 5;
- norms/prior/roles `fit_digest` `5b24ca99…`, equal to the stamped build's
  checkpoint;
- DB fingerprint at build time: 164,080 matches, `sum_ingested_at`
  294215847651608.

These are not the bytes the gate judged. Those are
`D:/valwr/models-epoch1/{incumbent,cand-rank}/model.joblib` (`480cfb53…`,
`93bbf320…`). The retrained bundles differ from them as follows:

- standardised coefficients by at most 0.0036 (incumbent) and 0.0039 (rank),
  against coefficients of up to 0.18;
- every log loss that train.py reports by at most 1.0e-4 on validation and
  5.3e-5 on development test.

The cause is data drift (backfill), not code. See the reproduction note. The
gate was **not** re-run on the stamped bundles: its budget is nearly spent and
every run is ledgered.

Neither bundle is the shipped model. `reports/model_manifest.json` records
`models/model.joblib` as sha256 `5180dc10…` with `norms_as_of` 1788379502.
In single-bundle mode `score_holdout.py` defaults `--bundle` to that shipped
file. Paired mode has no default bundle: `--incumbent` and `--candidate` must
both be given, and `--bundle` alongside them is refused.

## What the scorer does, as written (single-bundle mode)

This is the single-bundle mode. The paired mode runs the same steps, once per
look, with steps 1, 3, 5 and 6 extended to two bundles. Its own behaviour is
described after this list.

`python tools/score_holdout.py --set confirmation --bundle <path> --note "<text>"`

1. **Bundle checks.** It loads the bundle and refuses (writing no ledger line)
   if `norms_as_of`, `boundaries.train_end` or `boundaries.val_end` is missing,
   or if any of them is past the development end.
2. **The frozen list.** It loads `reports/holdout_confirmation_ids.txt.gz` into
   a temp table and refuses unless the list hashes to
   `holdout.CONFIRMATION_IDS_SHA256`, which is the 29,952 pinned ids.
3. **The look line.** Before reading any winner, it appends a `look` line to
   `reports/holdout_ledger.jsonl`. The line holds:
   - the candidate count and hash, the window and the candidates' start range;
   - `n_frozen`, the git commit and `git_dirty`;
   - the model name and model sha256, `norms_as_of`, and the note.

   The look number is assigned under a lock. The ledger already holds looks #0
   and #1, both contamination lines, so the first scorer look will be **#2**.
4. **Eligibility and drops.** After the look line, it keeps the frozen ids that
   still satisfy `split.TARGET_SQL`: a recorded Blue/Red winner, competitive,
   no data-quality flag, exactly 5v5. Every dropped frozen id gets one reason,
   and the reasons must sum to `n_frozen - n_eligible` or the look errors.
5. **Features.** It builds them with `fb.build_rows` over the eligible matches,
   using **the bundle's own** `norms`, `prior_rate` and `roles`, at
   `--min-coverage 5` by default. Matches where fewer than 5 of the 10 players
   have prior history are skipped. Duplicate `match_id`s are dropped.
   - The scored n will therefore be **below 29,952**. The result line records
     `n_eligible`, the drop reasons and `n`.
   - This is the **training path**, `build_match` on stored roster rows. Tier
     and account level come from the target match's own `match_players` row,
     and party ids come from the stored roster.
   - It is **not** the live path, which uses the last-seen tier and account
     level (the same roster's known players' value for a player never seen,
     under the lobby fallback) and `party_id = None`. A confirmation result says nothing directly
     about how the model does live (see "Train/serve skew" below).
   - The connection is a plain read-only `sqlite3.connect`, not the guarded
     one. Each match's history is every stored row strictly before its start,
     so history can include earlier confirmation-window matches.
6. **Metrics.** It computes `serving.probabilities(bundle, df)` and reports:
   - log loss, AUC, accuracy (the call at p >= 0.5) and ECE, each with an SE;
   - the log-loss and accuracy SEs from `evaluate.cluster_mean_se`, the larger
     of a day-cluster and a 7-day moving-block bootstrap;
   - the AUC and ECE SEs from cluster bootstraps with `--draws 500` (the
     default);
   - `n_days`, `scored_started_min` and `scored_started_max`.

   Brier score is computed inside `evaluate.score` but **not** written to the
   ledger.
7. **The result line.** It appends a `result` line. On an exception it appends
   a `status: "error"` line and re-raises, so a crashed look still counts.

### The paired mode (DECISION 1, option (a), as implemented)

Single-bundle mode scores one bundle per invocation and keeps no per-match
predictions, so on its own it cannot give a paired difference or its SE. The
paired mode does, in **one invocation that is one ledgered look**:

```
python tools/score_holdout.py --set confirmation \
    --incumbent D:/valwr/models-epoch1-stamped/incumbent/model.joblib \
    --incumbent-sha256 97a72143e519cce5aa625b65542224d21f08d85afb46b97f94a4ef313321d5b7 \
    --candidate D:/valwr/models-epoch1-stamped/cand-rank/model.joblib \
    --candidate-sha256 ba56a874061f6f0de48b627c1434f3573a73d9f77e37ff57bae5ce3659ca45fc \
    --confirm-rule gain-over-2se \
    --note "reports/holdout_preregistration.md at <commit>"
```

`--min-coverage` (default 5) and `--draws` (default 500, the AUC and ECE
bootstraps) keep their single-mode defaults and are not passed.
`--repeat-look` is **not** passed: this is the first paired look at the
confirmation set in epoch 1, and a second would be refused without it.

1. **Refusals, before the look line, recording nothing.** The scorer refuses
   in any of these cases:
   - only one of `--incumbent` / `--candidate` is given;
   - `--bundle` is given alongside them;
   - the set is `--set live`;
   - `--confirm-rule` is missing;
   - `--incumbent-sha256` or `--candidate-sha256` is missing.
   - Conversely, `--confirm-rule`, either sha256 flag or `--repeat-look`
     without a pair is refused too.
   - The ledger already holds a paired look at this set in this epoch, and
     `--repeat-look` is not passed.
   - Each file is read once. Its bytes must hash to the sha256 given for its
     role, so the incumbent and candidate cannot be swapped. The bundle is
     then loaded from those same bytes, so the sha256 recorded is that of the
     object scored.
   - Each bundle gets the single-mode check: it must record `norms_as_of`,
     `boundaries.train_end` and `boundaries.val_end`, none of them past the
     development end.
   - Each bundle's columns must all be columns `build_match` computes (the v1
     features plus every candidate family). Otherwise `serving.probabilities`
     would silently score a missing column as 0.0.
   - Each bundle must hold the estimators its `best` model needs
     (`serving.servable`).
   - `tools/gate.py` must load. It is loaded now, not after the look line,
     because a failure there would spend the look having scored nothing.

   Then come the same frozen-list hash check, configured-database check and
   real-data-size check as single mode. Two more paired-only checks follow:
   - **One snapshot.** The scorer's connection runs `BEGIN` before its first
     read, and the look is refused unless the connection is in a transaction.
     Under WAL, every later read on it (the candidates, eligibility and both
     builds) sees the database as of that first read, whatever the crawler
     commits meanwhile. This holds for the prospective set too, which has no
     frozen list.
   - **The rehearsal.** The whole paired pipeline is run on the latest 50
     development matches (`REHEARSAL_N`), through `holdout.open_development`,
     which cannot return a holdout row. Each bundle builds its rows with its
     own norms, prior and roles; then come `serving.probabilities` (with
     finiteness and shape checks), the join, `paired_decision`, the verdict,
     the metrics and the per-day table. Results are discarded and nothing is
     printed. Any failure is a refusal. This catches a bundle with no
     `roles` or `prior_rate`, norms of the wrong type, one column more than
     its estimator was fitted on, or an unfitted estimator. All of these pass
     the field checks above and would otherwise crash after the look line.
     The rehearsal reads development outcomes, never a holdout one.
2. **One look line**, written before any outcome is read, under the same lock
   and numbering. It holds everything a single-mode look line holds, with
   `model`, `model_sha256` and `norms_as_of` left null, plus:
   - `mode: "paired"`;
   - for `incumbent` and for `candidate`: the resolved path, sha256, model
     name, feature set (`v1` when the bundle records none, as
     `features.build.expect_for_bundle` reads it), `norms_as_of`, number of
     columns, and a sha256 of the column list;
   - `confirm_rule`, `confirm_se_multiple` (2.0), `paired_boot` (2000),
     `paired_seed` (0), `min_coverage` and `repeat_look`;
   - `code_sha256`: the sha256 of `tools/score_holdout.py`, `tools/gate.py`
     and `valwr/model/evaluate.py`, the code that decides the look.

   Because `model_sha256` is null, a paired look can never be the
   shipped-model look that `holdout.validate_epoch` needs to roll the epoch.
3. **Eligibility and drop reasons**, exactly as in single mode (step 4 above).
4. **Two builds, one set of matches.** Both bundles get the same eligible
   matches. Each builds features with `fb.build_rows` using its **own**
   `norms`, `prior_rate` and `roles`, with a separate candidate-family cache.
   Each then keeps the matches with coverage >= `--min-coverage`; that is the
   same filter as single mode. The result line records, per model:
   - how many it kept;
   - the rest by reason: "no winner, or a side with no roster", and "fewer
     than N players with history".

   Features are built twice, so a paired look takes about twice as long as a
   single one. Each build prints its progress as counts only, every 2,000
   matches (for example `incumbent: 12,000/29,000 built`), so a long run is
   not mistaken for a hang.
5. **The intersection.** Both models are scored only on the matches **both**
   kept, joined on `match_id`. The result line records how many were "scored
   by the incumbent only" and "scored by the candidate only". The two builds
   must agree on every shared match's start time and target. If they do not,
   the look errors, with counts only in the message.
6. **Metrics on the shared matches.** For each model, as single mode computes
   them, on the shared matches only:
   - log loss, AUC, accuracy and ECE, each with its SE.

   Also recorded: `n` (the shared count), `n_days`, and the first and last
   scored start time.
7. **The paired gain.** The per-match gain is `ll(incumbent) - ll(candidate)`,
   so positive means the candidate is better. It is passed to
   `tools/gate.py`'s own `paired_decision`, loaded by path rather than copied,
   with 2,000 draws and seed 0. From it the result line records:
   - the mean gain;
   - the day-cluster SE and the 7-day moving-block SE (from
     `evaluate.cluster_mean_se`), and the larger of the two;
   - the number of days, and the calendar span;
   - a naive iid SE, for reference only.

   The gate's own PASS/FAIL is **not** used: it needs 21 days and 3 of 4
   positive quarters. The tool prints a note when the window has fewer than
   the gate's 21 days. If the scored matches span fewer than 8 calendar days,
   the block SE cannot be computed. It is then recorded as null, and the tool
   prints that only the day-cluster SE is computable. The combined `se` field
   is then null too. `cluster_mean_se` would fall back to the day SE alone,
   and the rule does not accept that.
8. **Gain per day.** For each UTC day the result line gives the number of
   matches. It gives each day's mean gain only if **every** day has at least
   30 matches (`MIN_REPORT_CELL`). If any day has fewer, every day's gain is
   withheld. Withholding only the short day would not hide it: its gain
   follows by subtraction from the overall mean and the other days.
9. **The verdict**, decided by the tool from the rule named on the command
   line. The look line records the rule before any outcome is read. The
   verdict and its reason go on the result line and are printed last. See
   "what counts as confirmed" below. The verdict and gain are decided
   *before* the per-model metrics, naive SE and per-day table. If those
   fail, the result keeps its status `scored` and its verdict, with an
   `extras_error` note.
10. **Exit code and crashes.**
    - The exit code is 0 when the look scored, whichever the verdict.
    - It is 1 when no match was scored by both models; that case is recorded
      as `no scorable matches` and NOT CONFIRMED.
    - A crash after the look line appends a `status: "error"` result, prints
      that the look counts and the comparison is NOT CONFIRMED, and re-raises.
      A Ctrl-C or other interrupt also appends an error result before it
      propagates.
    - If the result line cannot be written (a lock timeout or filesystem
      error), it is tried 3 times. If all fail, the tool prints the verdict,
      says plainly that the result line is missing, and exits 2. The look
      still counts, and the verdict is recorded by hand.
11. **Nothing per match leaves memory.** Neither model's predictions, nor the
    outcomes, nor the per-match gains are written to disk or printed. The
    ledger and the output hold aggregates only (counts, means, SEs, and
    per-day means only when every day has at least 30 matches).
    `test/test_holdout.py::test_a_paired_look_writes_and_prints_nothing_per_match`
    checks this: it intercepts every Python file write, compares file listings
    before and after, and searches the ledger and output for each per-match
    value.

**DECISION 1, how the comparison is run.** The owner either adopts the paired
mode above, or rejects it:

- **(a), recommended.** Adopt it. It must be reviewed and committed *before*
  the look. The single look is then the one invocation above.
- **(b)** Run single-bundle mode twice, incumbent then candidate: two looks
  (#2 and #3). Under (b) the paired criterion below **cannot be evaluated**.
  The most (b) can support is "the candidate's log loss was lower / not
  lower", with no significance claim. The two invocations can also see
  different history if the crawler writes between them.

**DECISION 3, does the gate PASS transfer?** The gate passed bundle
`93bbf320…`. The stamped bundle `ba56a874…` is different bytes, trained on 146
more matches with slightly different norms. train.py's own reported figures
for the stamped bundles give an unpaired validation log-loss gap of 0.00106
(0.69014 vs 0.68908), against 0.00104 for the gated pair. That is not a gate
run and has no SE. The owner decides whether that is enough, or whether the
stamped pair must go through `tools/gate.py` before the look. The gate is the
reserve run 6 under the old pre-registration only if this counts as a
"mechanical" re-run.

The rest of this document assumes (a). Under (b), read "confirmed" as
undefined, and the result as descriptive only.

## The primary comparison and what counts as "confirmed"

- **Primary metric:** the paired per-match log-loss gain,
  `ll(incumbent) - ll(rank)`. It is computed on the confirmation matches both
  bundles scored: the eligible frozen ids with coverage >= 5 under each
  bundle's own build, intersected. Positive means the rank model is better.
- **SEs:** from `tools/gate.py::paired_decision` on the per-match gains (2,000
  draws, seed 0). These are the day-cluster bootstrap SE and the 7-day
  moving-block bootstrap SE (`evaluate.cluster_mean_se`).
- **The rule, `--confirm-rule gain-over-2se`**, evaluated by the tool
  (`score_holdout.judge`):
  - **CONFIRMED** if and only if both SEs are computable and
    gain > 2 x max(day SE, block SE). The day SE needs at least 2 days. The
    block SE needs the scored matches to span at least 8 calendar days.
  - **NOT CONFIRMED** otherwise, with one of these reasons:
    - an SE is not computable. The rule is never judged on the day SE alone,
      which is the narrower one when day effects persist.
    - **directionally consistent:** 0 < gain <= 2 x SE.
    - **contradicted:** gain <= 0.
    - no match scored by both models, or a crash after the look line.
  - Unlike the gate, the rule has no minimum number of days beyond that, and
    no quarters requirement.
- **Also reported, never deciding:** each model's log loss, AUC, accuracy and
  ECE with their SEs on the shared matches; n_eligible, the drop reasons, each
  model's kept count and reasons, the each-only drops, the shared n, the naive
  SE and the gain per day.

**DECISION 2, accept the low power or not.** The confirmation window runs from
2026-12-07 11:39 to 2026-12-17 04:00 UTC. That is about 9.7 days, touching 11
UTC dates:

- The block SE should be computable: if every date holds a scored match, the
  span is 11 calendar days, at least the 8 it needs. If the scored matches
  span fewer than 8, the rule returns NOT CONFIRMED.
- The gate's own rule would refuse a paired comparison here: it requires 21 or
  more days (`MIN_DAYS`). With about 10 days, the 7-day block bootstrap sees
  about two blocks, and the day-cluster SE rests on about 11 clusters. Both SEs are
  unreliable at this size, so the threshold above is a convention rather than
  a calibrated test.
- Power, assuming a normal estimate and that the true gain equals the
  validation estimate (+0.00104), which is optimistic given the selection:
  - with validation's SE (0.0004), the chance of clearing 2 x SE is about 0.73;
  - with that SE scaled for 10 days instead of 24 (about 0.0006), it is about
    0.4.

  A "not confirmed" is therefore weak evidence against the candidate.

The owner should accept this as written, or pre-register a different
threshold now. It may not be changed after the look.

## One look

- The confirmation set is looked at **once** for this comparison. That is a
  single invocation under (a), or the pair of invocations under (b).
- No re-run after seeing a number: not with a fixed bug, another
  `--min-coverage`, another bundle, another rule, or another note.
  - A look that crashes is still a look, because the ledger records it.
  - A refusal before the look line writes nothing and is not a look. The
    refusals are the flag checks, the sha256 pins, the repeat-look check, the
    bundle checks, the frozen-list hash, the configured-database ledger
    check, the real-data size check, the snapshot check and the rehearsal.
- **Before running:**
  - Commit this file and any scorer change, so `git_dirty` is `false` on the
    look line. An untracked file, this draft included, makes
    `git status --porcelain` non-empty, and the look records `git_dirty: true`.
  - The scorer itself checks each bundle's sha256 against the flags. Check
    that the flags match the table above.
  - Check the bench lock and the 01:30-08:30 quiet window.
- `--note` names this file and its commit.

## What happens on each outcome

*Proposed for owner decision.* No existing code or document fixes these
consequences. They are this draft's proposal.

- **Confirmed:** the rank model becomes eligible to replace the shipped model
  through the normal path. That means a production retrain at `v1+rank`, and
  that retrain's bundle is gated again. The confirmation figure is reported as
  confirmation, never as the headline. The headline remains the prospective
  set, scored once it holds 5,000 matches (`holdout.MIN_PROSPECTIVE`).
- **Not confirmed (either kind):**
  - The rank model is not promoted, and the incumbent stays as it is.
  - The confirmation set is spent for this epoch's candidates. No variant of
    `rank` or any other family is scored on it.
  - The result is recorded in this file and in `docs/FAILURES.md` or the
    experiments log as a failed confirmation, with both numbers, and not
    softened.
  - Any further candidate waits for the next epoch's confirmation window,
    after the roll in `docs/MODELING.md`.
- **Error or refusal:** a refusal before the look line can be fixed and re-run.
  A look-line-then-error is a spent look. It is reported as such, and the
  comparison is treated as **not confirmed**.

## Train/serve skew (context, not part of the decision)

The confirmation look scores the training-path features. The live path differs
in the following columns (`docs/FAILURES.md` P7):

- the tier columns (`d_tier_*`): the target row's tier in training, the
  last-seen tier live, or for a never-seen player the lobby fallback's value
  from the same roster;
- `d_account_level_mean`: the target row's value in training, the last-seen
  value live, with the same fallback;
- the party columns (`d_max_party`, `d_n_parties`, `d_n_grouped`): stored party
  ids in training, `None` live.

The three rank-family columns read only prior matches. They do not differ
between the paths.

**Measured on development validation only; figures from `docs/LIVE-SKEW.md`.**
That document is the other analysis's working file and, like its code, is not
yet committed. It supersedes the figures an earlier draft of this section gave
from a seed-42 sample of 2,000 matches. That sample put the live path at
0.6958 / 0.6941, "worse than a coin flip", and claimed about +0.0035 of skew
even where all ten players are known. Neither holds up:

- The 2,000-match figure (+0.0054 for the incumbent) has a 7-day block SE of
  0.0053, about one SE from zero. The sample also includes 223 matches with
  coverage below 5, which the gate's population (and this look) excludes.
- The +0.0035 "all ten known" figure came from 406 matches with no SE. On all
  7,647 such validation matches the live path costs **+0.0002 ± 0.0003**.

**The live path as it now stands** has a never-seen-player lobby fallback
(`valwr/live/predict.py`, `LOBBY_FALLBACK = True`, uncommitted at the time of
writing). A player with no stored tier or account level gets the known
players' value from the same roster instead of 0. On all 32,649 coverage-≥5
validation matches in the stamped matrix, live minus training log loss,
paired, ± the larger of the day and 7-day block bootstrap SEs
(`docs/LIVE-SKEW.md`, "What was changed"):

| replay mode | fallback | incumbent | rank candidate |
|---|---|---|---|
| training path (log loss) | | 0.6901 | 0.6891 |
| no fetch lands | **on (live default)** | **−0.0001 ± 0.0003** | **−0.0003 ± 0.0003** |
| no fetch lands | off (before the fix) | +0.0020 ± 0.0010 | +0.0016 ± 0.0009 |
| enemy-side fetches miss, own side fetched | **on** | +0.0000 ± 0.0002 | −0.0001 ± 0.0002 |
| enemy-side fetches miss, own side fetched | off | +0.0016 ± 0.0005 | +0.0013 ± 0.0005 |
| every fetch lands (an **imputation**, not a measurement) | on or off | +0.0002 ± 0.0001 | +0.0002 ± 0.0001 |

- With the fallback on, the no-fetch and enemy-miss paths are back at the
  training path within one SE. The slightly negative cells are not a model
  gain.
- The cost the fallback removes was never-seen players sent tier 0 and
  account level 0. It sat in matches with only 5-6 known players
  (+0.0092 ± 0.0018 there with the fallback off, +0.0000 ± 0.0007 on). Party
  `None` costs about nothing on aggregate; telling the model only one's own
  party costs +0.0004 ± 0.0002.
- **The rank edge survives every path.** The paired difference, rank minus
  incumbent, is −0.0011 on the training path, −0.0013 (no fetch) and
  −0.0012 (enemy-miss) with the fallback on, and −0.0011 all-fetched, each
  with an SE of 0.0004 by day and 0.0003 by block. Negative is a lower log
  loss for rank: the opposite sign to the gain above.
- To reproduce, `tools/backtest_live.py` now requires `--model PATH`; the
  replay is `--replay` and the fallback is `--fallback on|off`. The figures
  above come from (about 8 minutes per model, under the bench lock):

  ```
  python tools/backtest_live.py \
      --model D:/valwr/models-epoch1-stamped/incumbent/model.joblib --replay \
      --matrix D:/valwr/data/epoch1-stamped/features-v1.parquet --check 300 \
      --out D:/valwr/models-epoch1-stamped/liveskew/fallback/incumbent
  ```

  For the rank candidate, use the `cand-rank` bundle with
  `features-v1+rank.parquet`. The older seed-42 invocation
  (`--period val --matches 2000 --seed 42`, no `--model`) no longer runs.

A confirmation on the training path is therefore a statement about the model
on training-path inputs. On validation, the measured live cost of the current
live path is within one SE of zero, and is not part of the decision.

## Reproduction note (stamped vs gated bundles)

- **Rows.** The stamped matrices (`D:/valwr/data/epoch1-stamped/`, built
  2026-12-18 in 32.5 min) hold 137,988 rows. The old ones
  (`D:/valwr/data/epoch1/all/`) hold 137,842.
  - Every old id is present.
  - 146 ids are new: 8 train, 62 validation, 76 development test. These are
    backfilled matches, with targets going from 161,389 to 161,545.
  - The columns are identical, in the same order.
  - target, margin, started_at and context agree on every shared id.
- **Columns that do not differ.** On the 137,842 shared ids there is zero
  difference in:
  - every tier, account-level, party and composition column;
  - `d_role_balance`.
- **Columns that do differ.** The performance and history columns:
  - On rows whose player history did not visibly change, the differences are
    at the 1e-4 level. Examples: median `d_acs_mean` diff 9e-5, median
    `d_rating_mean` diff 3e-6. This is consistent with the norms moving from
    855,976 to 856,096 player rows before `TRAIN_END`, because shrinkage priors
    and rating z-scores come from the norms.
  - About 5,000 rows had backfilled history: games played, coverage or
    days-since-last changed. Those differ materially, with max `d_acs_max`
    diff 60.8 and max `d_rating_max` diff 0.17.
  - The rank columns differ on 1,531 rows in total (up to 1,054 per column),
    all of them inside the history-changed rows.
- **Attribution check.** I flagged a row as "history changed" if any
  norm-independent column differs (`wr_*`, `games_*`, `days_since_last`,
  `rating_n`, `n_off_role`, `n_with_history`, coverage). That flags 5,133 rows.
  - All 1,531 rows where a rank column differs fall inside that set.
  - On the other 132,709 rows, the norm-dependent columns differ by at most
    0.0025 (`d_rating_min`, about 4% of its sd). Only 549 rows exceed 1e-3.
  - The DB fingerprint read after the build equals the one stamped before it
    (164,080 matches), so no crawl write landed mid-build.
- **Code.** The differences are consistent with data drift. **Code identity
  cannot be verified.** The old build ran 2026-12-17 ~11:37 from an
  uncommitted tree (digest `9f438102…`, checkpoint without `fit`/`db` keys),
  before `candidates.py`, `build.py` and `temporal.py` were committed at
  18:10. Git cannot show exactly what that code was.

## Result (2026-12-18, look #2, run at commit 24e80b1)

Recorded after the look; nothing above this line was changed afterwards.

**CONFIRMED under `gain-over-2se`.** Paired log-loss gain (incumbent minus
candidate) **+0.00104**, day-cluster SE 0.00028 over 11 days, 7-day block SE
0.00011; the gain exceeds 2 x 0.00028 = 0.00055. 28,670 of the 29,952
confirmation matches were scored by both models (1,282 had fewer than five
players with history).

| | incumbent (`v1`) | rank (`v1+rank`) |
|---|---|---|
| log loss | 0.6902 ± 0.0010 | 0.6892 ± 0.0010 |
| AUC | 0.5459 ± 0.0048 | 0.5534 ± 0.0044 |
| accuracy | 52.97% ± 0.44 | 53.82% ± 0.33 |
| ECE | 0.0167 ± 0.0041 | 0.0127 ± 0.0029 |

The gain was positive on 8 of 11 days. Limits, as pre-registered: 11 days is
fewer than the 21 the gate requires, so both SEs are rough; these are
training-path features; and this is confirmation, not the headline, which
remains the prospective set. The confirmation set is now spent for this epoch.
Full output: `D:/valwr/models-epoch1/holdout-look/paired_confirmation.out`.

## Deviation: no production retrain (noted 2026-12-27)

This document said a CONFIRMED model would replace the shipped one through a
production retrain that is gated again. That did not happen. The confirmed
bundle itself was installed, byte for byte, by `tools/promote_model.py`, so the
model that ships is exactly the one that was gated and scored, trained through
`TRAIN_END`. The model it replaced (`5180dc10`) was also not the incumbent the
gate and this look compared against (`480cfb53`): the incumbent was the same
feature set retrained through the same date, to make the comparison fair.
