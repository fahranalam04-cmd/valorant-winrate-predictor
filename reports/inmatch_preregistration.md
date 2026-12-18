# In-match gate: pre-registration of real attempts

Written 2026-12-18, before any real (non-smoke) gate attempt on either model
kind. Every line of `reports/inmatch_gate_ledger.jsonl` up to this point is
kind `smoke`: known-answer candidates and baseline-only runs.

## What will be judged

| kind | candidate | file | baseline it must beat |
|---|---|---|---|
| match | MA-2 | `valwr/inmatch/candidates/match_ma2.py` | B1 + declared prior, fitted by the gate |
| round | MB-2 | `valwr/inmatch/candidates/round_mb2.py` | the gate's round baseline |

Both were chosen on an inner validation window carved out of training data
(see "The models" in `docs/INMATCH.md`). Neither has been scored on the gate's
validation split.

## Budget

- At most **3 real attempts per model kind**, ever, for this epoch. A crashed or
  unfinished run counts as an attempt.
- Attempt 1 of each kind is the candidate named above, unchanged.
- A later attempt is allowed only for a candidate whose change was decided
  without looking at any gate validation figure other than the verdict lines
  the gate prints. Each later attempt gets an addendum to this file, written
  before it runs.
- The orchestrating session runs the attempts. Builders do not.

## What counts as success

The gate's verdict, nothing else: PASS on every rule of kind A as documented in
`docs/INMATCH.md` at the commit the attempt records. No rule is waived after
the fact, and no figure from a FAIL run is quoted as a result.

## What a PASS does and does not mean

- A PASS says the candidate beats its baseline on development validation data
  under the gate's rules. The simulated false-PASS rate is 3.8% with
  independent days and 16.0% with strongly correlated days (AR 0.7).
- It is not a claim about the sealed data. That needs the separate sealed
  scorer and its own pre-registration.
- MA-2 needs per-round economy and stats that the live game client does not
  expose mid-match; a PASS is an offline result. MB-2 is offline only.

## A rule that changed after a candidate was seen to fail it

Disclosed so the change cannot be mistaken for moving the goalposts.

- A review found that a rejected design (MA-3) read the all-zero economy of
  unplayed "phantom" rounds after a surrender as a match-over flag (average
  winner probability 0.974 at those states against 0.891 once fixed).
- The first guard overwrote the phantom round's economy and required
  predictions not to move. On a synthetic world MA-2, which is honest but reads
  round-start economy, moved in 3.6% of random overwrites, about a 58% chance
  of failing per run. No model can pass that test without reading the
  same-round `post_played` column, which it is not allowed to read.
- The rule was therefore replaced, before any real attempt, by removal: the
  gate drops every unplayed round from candidate inputs and from the judged
  states (`gate.PHANTOM_FILTER`). MA-2 was refitted on played rounds only. Its
  inner-validation gain over B1 + prior was +3.72 ± 0.46 (×10⁻³ log loss, close
  states) before the change and +3.71 ± 0.46 after.

## Addendum 1 (2026-12-18, before any real attempt)

An independent review after this file was first written found gaps in the
gate. The rules below were added or changed at commit `e103a91`. No real
attempt had been made. This addendum supersedes the table above where they
differ.

- **Two baselines for the match kind.** With a declared prior the candidate
  must beat B1 + prior at the gate-fitted weight **and** B1 + prior at weight
  1. Disclosure: MA-2's inner-validation gain over the weight-1 baseline
  (+4.61 ± 0.74 ×10⁻³, close states) was computed after the rule was added,
  not before. The rule was added because a review showed a no-skill candidate
  being credited with part of the prior's gain, not because of MA-2.
- **Half-refit rule (both kinds).** The gate refits on a seeded random half of
  the declared training matches; at least 1% of checked validation states must
  move. Added because a `fit` that ignored its inputs and returned a model
  fitted on validation passed every deciding rule. This rule does not catch an
  otherwise honest `fit` that loads one frozen piece from disk; for MA-2 and
  MB-2 that is covered by tests that block file reads during `fit`.
- **Unplayed rounds are removed for the round kind too**, from every input a
  round candidate receives. MB-2's predictions did not change (max difference
  0 over 9,509,152 rows).
- **Round kind: the opening AUC ceiling is reported, not judged.** The label
  at the start of round 0 is the pistol round's winner, not a pre-match
  quantity. It still decides for the match kind.
- **Memory accepted:** match runs peak near 2 GB. Round runs peaked at
  4.5–4.8 GB with trivial candidates and will be higher with MB-2; they run
  alone, after checking free memory.
- **On a FAIL:** the verdict is reported and work stops. The per-state tables
  of a failed run are not used to design a later attempt.

## Addendum 2 (2026-12-18, before any real attempt)

A second, narrow independent review of the addendum-1 rules demonstrated one
wrong PASS and one wrong FAIL on synthetic data. Both were fixed before any
real attempt.

- **Three baselines for the match kind.** A no-skill candidate with a hand-set
  prior weight between the fitted weight and 1 passed the two-baseline rule
  when the prior's calibration drifted between eras. The candidate must now
  also beat B1 + prior at a weight fitted on the judged validation rows
  themselves. That gives the baseline one parameter tuned on the data it is
  judged on, on purpose; the accepted cost is that a small honest gain under
  drift could be failed. Disclosure: MA-2's inner-validation gain over this
  baseline (+3.70 ± 0.47 ×10⁻³, close states; weight 0.520) was computed after
  the rule was added.
- **Half-refit rule.** A state counts as moved if it moves under the half
  refit or under any shuffled-label refit. An honest learner with heavily
  rounded coefficients was wrongly failed before.
- **Known limit, not closed by the gate:** an otherwise honest `fit` that
  loads one piece fitted on validation passes every rule. For MA-2 and MB-2
  this is covered only by tests that block file reads during `fit`.
- **Prior path exercised on real data.** A planted candidate that predicts
  B1 + prior at weight 1 (`known_answer_prior_only_match`) was run as a smoke
  run after this addendum was first written and before any real attempt. Its
  verdict matched the one written in its docstring beforehand: FAIL on
  `primary` with a gain of exactly 0 against the weight-1 baseline, and FAIL
  on `declared` at the opening state. Weights on real data: 0.467 fitted on
  train, 0.532 fitted on the judged validation states.
- **Round memory:** trivial round candidates now peak at 4.5–4.8 GB.

## Conditions for running an attempt

1. Working tree clean; the ledger line records the true commit.
2. Full test suite green at that commit: 0 failed, 0 unexplained skips.
3. The prior manifest regenerated at that commit and not `dirty`.
4. Refit-and-reproduce rehearsal for the candidate passes against the gate's
   current `training_inputs` and `disguise`.
5. Outside 02:00–08:30; round-kind attempts with nothing else heavy running.
